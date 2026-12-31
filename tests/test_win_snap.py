"""win_snap 离线单元测试：合成图 + httpx.MockTransport，零真实截屏、零真实联网。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import httpx
import numpy as np
import pytest

import cli
from capabilities.odin_bridge import OdinClient, OdinOfflineError
from capabilities.sense_cv import WindowNotFoundError
from core.safety import SafetyGuard, SafetyStopError
from targets.win_snap import app as win_app
from targets.win_snap.app import run_win_snap
from targets.win_snap.parser import (
    build_vision_prompt,
    parse_vision_output,
    resize_for_vision,
)


def _write_png(path: Path, width: int = 640, height: int = 360) -> Path:
    image = np.full((height, width, 3), (30, 90, 160), dtype=np.uint8)
    ok, buf = cv2.imencode(".png", image)
    assert ok
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(buf.tobytes())
    return path


def _openai_reply(content: str) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "id": "chatcmpl-mock",
            "object": "chat.completion",
            "model": "qwen-vl-local",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": content}}],
        },
    )


def test_parse_vision_output_standard_and_code_fence() -> None:
    raw_obj = {
        "title": "报错弹窗：CUDA OOM",
        "summary": "显存不足导致推理中断",
        "content_text": "# 报错\nRuntimeError: CUDA out of memory",
        "tags": ["报错", "CUDA", "报错", "  "],
        "extra_meta": {
            "doc_type": "error",
            "app_hint": "终端",
            "retry": 1,
            "ratio": 0.5,
            "ok": False,
            "nested": {"should": "drop"},
            "list_field": [1, 2],
            "none_field": None,
        },
    }
    parsed = parse_vision_output(json.dumps(raw_obj, ensure_ascii=False), "Windows Terminal")
    assert parsed["title"] == "报错弹窗：CUDA OOM"
    assert parsed["tags"] == ["报错", "CUDA"]
    assert parsed["extra_meta"] == {
        "doc_type": "error", "app_hint": "终端", "retry": 1, "ratio": 0.5, "ok": False
    }

    wrapped = (
        "好的，以下是结果：\n```json\n"
        + json.dumps(raw_obj, ensure_ascii=False)
        + "\n```\n希望对你有帮助"
    )
    parsed2 = parse_vision_output(wrapped, "Windows Terminal")
    assert parsed2["content_text"] == raw_obj["content_text"]
    assert parsed2["extra_meta"]["doc_type"] == "error"


def test_parse_vision_output_fallback_and_prompt() -> None:
    parsed = parse_vision_output("  这不是 JSON，只是纯文本转写  ", "记事本")
    assert parsed == {
        "title": "桌面捕获：记事本",
        "summary": None,
        "content_text": "这不是 JSON，只是纯文本转写",
        "tags": [],
        "extra_meta": {"parse_fallback": True},
    }
    empty_title = parse_vision_output("非 JSON", "")
    assert empty_title["title"] == "桌面捕获：屏幕快照"
    system_prompt, user_prompt = build_vision_prompt("记事本")
    assert "JSON" in system_prompt and "记事本" in user_prompt


def test_resize_for_vision_keeps_aspect_ratio() -> None:
    big = np.zeros((1600, 2560, 3), dtype=np.uint8)
    small = np.zeros((720, 1280, 3), dtype=np.uint8)
    assert resize_for_vision(big, 1600).shape == (1000, 1600, 3)
    resized_small = resize_for_vision(small, 1600)
    assert resized_small.shape == (720, 1280, 3)
    assert np.array_equal(resized_small, small)


def _vision_json_text() -> str:
    return json.dumps(
        {
            "title": "技术文章摘要",
            "summary": "介绍桌面自动化",
            "content_text": "## 正文\nSleipnir 微内核架构",
            "tags": ["技术", "win_snap"],
            "extra_meta": {"doc_type": "article", "app_hint": "浏览器", "nested": {"x": 1}},
        },
        ensure_ascii=False,
    )


def test_run_win_snap_full_live_chain(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    img_path = _write_png(tmp_path / "截图_中文目录测试.png", width=2560, height=1600)
    ingest_bodies: list[dict[str, Any]] = []
    vision_calls: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/chat/completions":
            vision_calls.append(request)
            assert request.headers["Authorization"] == "Bearer sleipnir"
            body = json.loads(request.content.decode("utf-8"))
            assert body["model"] == "vision"
            return _openai_reply(_vision_json_text())
        if request.url.path == "/api/muninn/ingest":
            body = json.loads(request.content.decode("utf-8"))
            ingest_bodies.append(body)
            return httpx.Response(
                200, json={"ok": True, "data": {"status": "created", "item_id": "item-001"}}
            )
        raise AssertionError(f"意外的 HTTP 请求：{request.url.path}")

    transport = httpx.MockTransport(handler)
    with OdinClient(transport=transport) as client:
        summary = run_win_snap(
            image_path=img_path, delay_sec=0, client=client, sleeper=lambda _: None
        )

    assert summary.status == "ok"
    assert summary.item_id == "item-001"
    assert summary.ingest_status == "created"
    assert summary.screenshot_path.is_file()
    saved_img = cv2.imdecode(
        np.frombuffer(summary.screenshot_path.read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR
    )
    assert saved_img.shape[:2] == (1000, 1600)  # 本地落盘同样等比缩到长边 1600
    assert len(vision_calls) == 1 and len(ingest_bodies) == 1

    payload = ingest_bodies[0]
    assert payload["source_app"] == "sleipnir"
    assert payload["source_uri"].startswith("sleipnir://win_snap/")
    assert not payload.get("attachments")
    assert "attachments" not in payload
    assert payload["tags"] == ["win_snap", "desktop", "技术"]
    meta = payload["extra_meta"]
    assert "nested" not in meta
    assert all(type(v) in (str, int, float, bool) for v in meta.values())
    assert meta["task"] == "win_snap" and meta["doc_type"] == "article"
    assert meta["vision_model"] == "qwen-vl-local"
    result_file = json.loads(
        (summary.screenshot_path.parent / "result.json").read_text(encoding="utf-8")
    )
    assert result_file["item_id"] == "item-001"

    # 验证内置 queue_dir 配置在未传 client 时生效（离线路径在下方单独覆盖）


def test_run_win_snap_duplicate_status_ok(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    img_path = _write_png(tmp_path / "dup.png")

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/chat/completions":
            return _openai_reply(_vision_json_text())
        return httpx.Response(
            200, json={"ok": True, "data": {"status": "duplicate", "item_id": "item-dup"}}
        )

    with OdinClient(transport=httpx.MockTransport(handler)) as client:
        summary = run_win_snap(image_path=img_path, client=client)
    assert summary.status == "ok" and summary.ingest_status == "duplicate"
    assert summary.item_id == "item-dup"


def test_run_win_snap_muninn_offline_queues_to_pending_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    img_path = _write_png(tmp_path / "offline.png")
    pending_dir = tmp_path / "pending_queue"

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/chat/completions":
            return _openai_reply(_vision_json_text())
        if request.url.path == "/api/muninn/ingest":
            raise httpx.ConnectError("connection refused")
        raise AssertionError(request.url.path)

    with OdinClient(queue_dir=pending_dir, transport=httpx.MockTransport(handler)) as client:
        summary = run_win_snap(image_path=img_path, client=client)

    assert summary.status == "queued"
    assert summary.ingest_status == "queued"
    assert summary.queued_path is not None and summary.queued_path.is_file()
    assert summary.queued_path.parent == pending_dir
    assert summary.screenshot_path.is_file()  # 断网图片已先落盘，不丢图
    queued_data = json.loads(summary.queued_path.read_text(encoding="utf-8"))
    assert queued_data["payload"]["source_app"] == "sleipnir"
    assert "attachments" not in queued_data["payload"]


def test_run_win_snap_dry_run_zero_http_and_capturer_sleep_slices(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    http_hits: list[str] = []

    def forbidden_handler(request: httpx.Request) -> httpx.Response:
        http_hits.append(str(request.url))
        raise AssertionError("dry_run 严禁发起 HTTP 请求")

    img_path = _write_png(tmp_path / "dry.png")
    with OdinClient(transport=httpx.MockTransport(forbidden_handler)) as client:
        dry = run_win_snap(dry_run=True, image_path=img_path, client=client)
    assert dry.status == "dry_run"
    assert dry.screenshot_path.is_file()
    assert (dry.screenshot_path.parent / "preview_meta.json").is_file()
    assert http_hits == []

    # capturer 注入 + 延时切片（零真实截屏）
    synthetic = np.full((100, 200, 3), 120, dtype=np.uint8)
    slept: list[float] = []
    guard = SafetyGuard(kill_switch_checker=lambda: False)

    def ok_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/chat/completions":
            return _openai_reply("纯文本非JSON回复")
        return httpx.Response(200, json={"ok": True, "data": {"status": "created"}})

    with OdinClient(transport=httpx.MockTransport(ok_handler)) as client:
        live = run_win_snap(
            dry_run=False, title="测试窗口", delay_sec=0.35, capturer=lambda: synthetic,
            sleeper=slept.append, safety=guard, client=client,
        )
    assert live.status == "ok" and live.ingest_status == "created"
    assert abs(sum(slept) - 0.35) < 1e-6
    assert all(0 < s <= 0.1 + 1e-9 for s in slept)

    # F9 急停必须在截屏前立即抛 SafetyStopError
    def _kill_guard() -> bool:
        return True

    with pytest.raises(SafetyStopError):
        run_win_snap(
            dry_run=False, delay_sec=3.0, capturer=lambda: synthetic,
            sleeper=lambda _: None, safety=SafetyGuard(kill_switch_checker=_kill_guard),
        )


def test_cli_win_snap_dry_run_and_list_tasks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    img_path = _write_png(tmp_path / "cli_img.png")
    rc = cli.main(["run", "--task", "win_snap", "--dry-run", "--image", str(img_path)])
    out = capsys.readouterr().out.strip()
    assert rc == 0
    assert len(out.splitlines()) == 1
    assert "task=win_snap" in out and "screenshot_path=" in out
    rc_list = cli.main(["list-tasks"])
    list_out = capsys.readouterr().out
    assert rc_list == 0 and "demo_replay" in list_out and "win_snap" in list_out


def test_cli_win_snap_exit_codes_and_queued_summary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    img_path = _write_png(tmp_path / "cli_live.png")
    pending_dir = tmp_path / "cli_pending"

    def offline_muninn(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/chat/completions":
            return _openai_reply(_vision_json_text())
        raise httpx.ConnectError("down")

    real_client_cls = OdinClient

    def make_client(*args: Any, **kwargs: Any) -> OdinClient:
        kwargs["transport"] = httpx.MockTransport(offline_muninn)
        kwargs["queue_dir"] = pending_dir
        return real_client_cls(*args, **kwargs)

    monkeypatch.setattr(win_app, "OdinClient", make_client)
    rc_q = cli.main(["run", "--task", "win_snap", "--image", str(img_path)])
    out_q = capsys.readouterr().out.strip()
    assert rc_q == 0 and len(out_q.splitlines()) == 1
    for token in ("status=queued", "ingest_status=queued", "item_id=", "screenshot_path="):
        assert token in out_q

    # 异常场景：vision 离线 / 窗口未找到 -> 退出码 1；F9 急停 -> 退出码 2
    def raise_offline(**kwargs: Any) -> Any:
        raise OdinOfflineError("vision 服务不可达")

    monkeypatch.setattr(win_app, "run_win_snap", raise_offline)
    assert cli.main(["run", "--task", "win_snap", "--image", str(img_path)]) == 1
    assert "exit_code=1" in capsys.readouterr().out

    def raise_window(**kwargs: Any) -> Any:
        raise WindowNotFoundError("未找到窗口")

    monkeypatch.setattr(win_app, "run_win_snap", raise_window)
    assert cli.main(["run", "--task", "win_snap", "--title", "不存在"]) == 1
    capsys.readouterr()

    def raise_safety(**kwargs: Any) -> Any:
        raise SafetyStopError("急停热键 F9 被按下")

    monkeypatch.setattr(win_app, "run_win_snap", raise_safety)
    assert cli.main(["run", "--task", "win_snap"]) == 2
    out_f9 = capsys.readouterr().out.strip()
    assert "exit_code=2" in out_f9 and "F9" in out_f9 and "Traceback" not in out_f9
