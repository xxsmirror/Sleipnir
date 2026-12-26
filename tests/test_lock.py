"""core/lock.py 单元测试：通过注入 pid_checker 精确复现 docs/spec.md 第 4 节用例 C。"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pytest

from core.lock import DesktopLock, DesktopLockError


def _read_lock(lock_file: Path) -> dict[str, Any]:
    return json.loads(lock_file.read_text(encoding="utf-8"))


def test_exclusive_lock_writes_current_pid_and_release_removes_file(tmp_path: Path) -> None:
    lock_file = tmp_path / "desktop.lock"
    lock = DesktopLock(
        lock_file,
        target_name="torchlight2",
        exclusive_desktop=True,
        pid_checker=lambda pid: True,
    )

    lock.acquire()
    assert lock_file.is_file()
    assert _read_lock(lock_file) == {"pid": os.getpid(), "target": "torchlight2"}

    lock.release()
    assert not lock_file.exists()


def test_case_c_process_2_exclusive_raises_while_process_1_alive(tmp_path: Path) -> None:
    lock_file = tmp_path / "desktop.lock"
    alive_checker = lambda pid: pid == os.getpid()  # noqa: E731

    process_1 = DesktopLock(lock_file, "torchlight2", True, pid_checker=alive_checker)
    process_1.acquire()
    assert _read_lock(lock_file) == {"pid": os.getpid(), "target": "torchlight2"}

    process_2 = DesktopLock(lock_file, "other_task", True, pid_checker=alive_checker)
    with pytest.raises(DesktopLockError, match="torchlight2"):
        process_2.acquire()

    # 失败方不得破坏/覆盖原锁
    assert _read_lock(lock_file) == {"pid": os.getpid(), "target": "torchlight2"}
    process_1.release()
    assert not lock_file.exists()


def test_existing_alive_lock_from_other_pid_raises(tmp_path: Path) -> None:
    lock_file = tmp_path / "desktop.lock"
    lock_file.write_text(
        json.dumps({"pid": 424242, "target": "torchlight2"}), encoding="utf-8"
    )
    lock = DesktopLock(
        lock_file, "demo", True, pid_checker=lambda pid: pid == 424242
    )
    with pytest.raises(DesktopLockError, match="424242"):
        lock.acquire()
    assert _read_lock(lock_file)["pid"] == 424242


def test_case_c_non_exclusive_process_passes_without_touching_lock(tmp_path: Path) -> None:
    lock_file = tmp_path / "desktop.lock"
    lock_file.write_text(
        json.dumps({"pid": 424242, "target": "torchlight2"}), encoding="utf-8"
    )
    original = lock_file.read_bytes()

    def forbidden_checker(pid: int) -> bool:
        raise AssertionError("exclusive_desktop=False 不允许读取锁文件或检查 pid")

    process_3 = DesktopLock(
        lock_file, "offline_viewer", exclusive_desktop=False, pid_checker=forbidden_checker
    )
    with process_3:
        assert lock_file.read_bytes() == original
    assert lock_file.read_bytes() == original


def test_non_exclusive_never_creates_lock_file_or_directory(tmp_path: Path) -> None:
    lock_file = tmp_path / "not_created" / "desktop.lock"
    with DesktopLock(lock_file, "reader", exclusive_desktop=False):
        pass
    assert not lock_file.exists()
    assert not lock_file.parent.exists()


def test_case_c_zombie_lock_cleaned_and_replaced(tmp_path: Path) -> None:
    lock_file = tmp_path / "desktop.lock"
    lock_file.write_text(
        json.dumps({"pid": 999999, "target": "dead_task"}), encoding="utf-8"
    )
    lock = DesktopLock(
        lock_file, "torchlight2", True, pid_checker=lambda pid: False
    )

    with lock:
        assert _read_lock(lock_file) == {"pid": os.getpid(), "target": "torchlight2"}

    assert not lock_file.exists()


def test_corrupted_lock_file_is_cleaned(tmp_path: Path) -> None:
    lock_file = tmp_path / "desktop.lock"
    lock_file.write_text("{not-json", encoding="utf-8")
    lock = DesktopLock(lock_file, "torchlight2", True, pid_checker=lambda pid: False)

    with lock:
        assert _read_lock(lock_file) == {"pid": os.getpid(), "target": "torchlight2"}


def test_lock_file_without_valid_pid_is_treated_as_corrupt(tmp_path: Path) -> None:
    lock_file = tmp_path / "desktop.lock"
    lock_file.write_text(json.dumps({"target": "old"}), encoding="utf-8")
    lock = DesktopLock(lock_file, "torchlight2", True, pid_checker=lambda pid: True)

    with lock:
        assert _read_lock(lock_file)["pid"] == os.getpid()


def test_context_manager_releases_lock_on_exception(tmp_path: Path) -> None:
    lock_file = tmp_path / "desktop.lock"
    lock = DesktopLock(lock_file, "torchlight2", True, pid_checker=lambda pid: True)

    with pytest.raises(RuntimeError, match="业务异常"):
        with lock:
            assert lock_file.exists()
            raise RuntimeError("业务异常")

    assert not lock_file.exists()


def test_default_pid_checker_sees_current_process_alive(tmp_path: Path) -> None:
    lock_file = tmp_path / "desktop.lock"
    first = DesktopLock(lock_file, "torchlight2", True)

    with first:
        second = DesktopLock(lock_file, "other_task", True)
        with pytest.raises(DesktopLockError):
            second.acquire()