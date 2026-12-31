"""根目录 cli.py（Heimdall 非交互外壳）离线单元测试。"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import cli
from core.safety import SafetyStopError


def test_run_demo_replay_dry_run_outputs_compact_summary(capsys: pytest.CaptureFixture[str]) -> None:
    rc = cli.main(["run", "--task", "demo_replay", "--dry-run"])
    captured = capsys.readouterr()
    out_bytes = captured.out.encode("utf-8")

    assert rc == 0
    assert 0 < len(out_bytes) <= 2048
    lines = captured.out.strip().splitlines()
    assert len(lines) == 1
    for key in ("task=demo_replay", "status=", "exit_code=0", "elapsed_ms=", "detail="):
        assert key in lines[0]


def test_run_json_summary_keys(capsys: pytest.CaptureFixture[str]) -> None:
    rc = cli.main(["run", "--task", "demo_replay", "--dry-run", "--json"])
    captured = capsys.readouterr()

    assert rc == 0
    assert len(captured.out.encode("utf-8")) <= 2048
    data = json.loads(captured.out.strip())
    assert set(data.keys()) == {"task", "status", "exit_code", "elapsed_ms", "detail"}
    assert data["task"] == "demo_replay" and data["exit_code"] == 0


def test_unknown_task_returns_1(capsys: pytest.CaptureFixture[str]) -> None:
    rc = cli.main(["run", "--task", "not_exist_task"])
    captured = capsys.readouterr()

    assert rc == 1
    assert len(captured.out.encode("utf-8")) <= 2048
    assert "not_exist_task" in captured.out
    assert "Traceback" not in captured.out


def test_safety_stop_error_returns_2_and_mentions_f9(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def _raise_safety(args: object) -> str:
        raise SafetyStopError("急停热键 F9 被按下")

    monkeypatch.setitem(cli.TASK_REGISTRY, "boom_safety", _raise_safety)
    rc = cli.main(["run", "--task", "boom_safety"])
    captured = capsys.readouterr()

    assert rc == 2
    assert len(captured.out.encode("utf-8")) <= 2048
    assert "F9" in captured.out
    assert "急停" in captured.out
    assert "exit_code=2" in captured.out


def test_task_runtime_exception_returns_1_without_traceback(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def _boom(args: object) -> str:
        raise RuntimeError("模拟运行异常")

    monkeypatch.setitem(cli.TASK_REGISTRY, "boom_error", _boom)
    rc = cli.main(["run", "--task", "boom_error", "--json"])
    captured = capsys.readouterr()

    assert rc == 1
    assert "Traceback" not in captured.out
    data = json.loads(captured.out.strip())
    assert data["exit_code"] == 1 and data["status"] == "error"


def test_flush_pending_empty_queue_returns_0(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    queue_dir = tmp_path / "empty_queue"
    queue_dir.mkdir()
    rc = cli.main(
        [
            "flush-pending",
            "--odin-url",
            "http://127.0.0.1:8700",
            "--queue-dir",
            str(queue_dir),
        ]
    )
    captured = capsys.readouterr()

    assert rc == 0
    assert len(captured.out.encode("utf-8")) < 1024
    data = json.loads(captured.out.strip())
    assert data["total"] == 0 and data["remaining"] == 0


def test_list_tasks_contains_demo_replay(capsys: pytest.CaptureFixture[str]) -> None:
    rc = cli.main(["list-tasks"])
    captured = capsys.readouterr()
    assert rc == 0
    assert "demo_replay" in captured.out
    assert len(captured.out.encode("utf-8")) < 1024
