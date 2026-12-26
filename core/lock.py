"""桌面独占锁：exclusive_desktop=True 时防止多个进程互抢前台鼠键。"""

from __future__ import annotations

import ctypes
import json
import logging
import os
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


class DesktopLockError(RuntimeError):
    """桌面正被其他存活进程独占，无法获取独占锁。"""


def default_pid_checker(pid: int) -> bool:
    """判断 pid 对应进程是否存活（Windows 用 kernel32，其他平台用 os.kill）。"""
    if type(pid) is not int or pid <= 0:
        return False
    if sys.platform == "win32":
        process_query_limited_information = 0x1000
        still_active = 259
        error_access_denied = 5
        try:
            kernel32 = ctypes.windll.kernel32
            kernel32.OpenProcess.restype = ctypes.c_void_p
            kernel32.OpenProcess.argtypes = [
                ctypes.c_ulong,
                ctypes.c_int,
                ctypes.c_ulong,
            ]
            kernel32.GetExitCodeProcess.restype = ctypes.c_int
            kernel32.GetExitCodeProcess.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_ulong),
            ]
            kernel32.CloseHandle.restype = ctypes.c_int
            kernel32.CloseHandle.argtypes = [ctypes.c_void_p]
            handle = kernel32.OpenProcess(
                process_query_limited_information, 0, pid
            )
            if not handle:
                error_code = kernel32.GetLastError()
                # ERROR_ACCESS_DENIED 说明进程存在但无权查询，保守视为存活
                return error_code == error_access_denied
            try:
                exit_code = ctypes.c_ulong(0)
                if not kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code)):
                    return False
                return exit_code.value == still_active
            finally:
                kernel32.CloseHandle(handle)
        except (AttributeError, OSError, ctypes.ArgumentError):
            return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    return True


class DesktopLock:
    """桌面独占锁；exclusive_desktop=False 时完全不做任何文件读写。"""

    def __init__(
        self,
        lock_file: Path,
        target_name: str,
        exclusive_desktop: bool,
        pid_checker: Callable[[int], bool] | None = None,
    ) -> None:
        self.lock_file = Path(lock_file)
        self.target_name = target_name
        self.exclusive_desktop = bool(exclusive_desktop)
        self._pid_checker = pid_checker or default_pid_checker
        self._held = False

    def acquire(self) -> None:
        """获取独占锁；冲突时抛出 DesktopLockError，僵尸锁或损坏锁会自动清理。"""
        if not self.exclusive_desktop or self._held:
            return
        self.lock_file.parent.mkdir(parents=True, exist_ok=True)
        if self.lock_file.exists():
            self._handle_existing_lock()
        payload = json.dumps(
            {"pid": os.getpid(), "target": self.target_name}, ensure_ascii=False
        )
        try:
            fd = os.open(self.lock_file, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError as exc:
            raise DesktopLockError(
                f"桌面锁竞争失败：{self.lock_file} 刚被其他进程创建"
            ) from exc
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(payload)
        except OSError as exc:
            self.lock_file.unlink(missing_ok=True)
            raise DesktopLockError(
                f"写入桌面锁失败：{self.lock_file}（{exc}）"
            ) from exc
        self._held = True
        logger.info(
            "已获取桌面独占锁：%s（target=%s，pid=%d）",
            self.lock_file,
            self.target_name,
            os.getpid(),
        )

    def _handle_existing_lock(self) -> None:
        try:
            data: Any = json.loads(self.lock_file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            logger.warning("桌面锁文件损坏，自动清理旧锁：%s", self.lock_file)
            self.lock_file.unlink(missing_ok=True)
            return
        pid = data.get("pid") if isinstance(data, dict) else None
        target = data.get("target", "?") if isinstance(data, dict) else "?"
        if type(pid) is not int or pid <= 0:
            logger.warning("桌面锁文件缺少合法 pid，自动清理旧锁：%s", self.lock_file)
            self.lock_file.unlink(missing_ok=True)
            return
        if self._pid_checker(pid):
            raise DesktopLockError(
                f"桌面已被活跃任务独占：target={target!r} pid={pid}；"
                f"当前任务 {self.target_name!r} 拒绝启动，避免互抢鼠键"
            )
        logger.warning(
            "检测到僵尸锁（pid=%s 已不存在），自动清理后重新获取：%s",
            pid,
            self.lock_file,
        )
        self.lock_file.unlink(missing_ok=True)

    def release(self) -> None:
        """释放本进程持有的独占锁（只删除属于当前进程 pid 的锁文件）。"""
        if not self.exclusive_desktop or not self._held:
            return
        self._held = False
        try:
            data: Any = json.loads(self.lock_file.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return
        except (OSError, ValueError) as exc:
            logger.warning(
                "释放桌面锁时读取失败，跳过删除：%s（%s）", self.lock_file, exc
            )
            return
        if isinstance(data, dict) and data.get("pid") == os.getpid():
            self.lock_file.unlink(missing_ok=True)
            logger.info("已释放桌面独占锁：%s", self.lock_file)
        else:
            logger.warning("锁文件不属于当前进程，跳过删除：%s", self.lock_file)

    def __enter__(self) -> DesktopLock:
        self.acquire()
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> bool:
        self.release()
        return False