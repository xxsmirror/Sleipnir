"""odin_bridge 离线单元测试：全部使用 httpx.MockTransport，零真实网络请求。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from capabilities.odin_bridge import (
    IngestRecord,
    OdinApiError,
    OdinClient,
    OdinOfflineError,
    PendingIngestQueue,
    encode_image_bytes_to_data_uri,
)


def _record(uri: str = "file:///notes/a.md") -> IngestRecord:
    return IngestRecord(
        title="测试标题",
        content_text="正文内容",
        occurred_at="2026-12-31T12:00:00+08:00",
        source_uri=uri,
        tags=("test",),
    )


def _ok(data: Any) -> httpx.Response:
    return httpx.Response(200, json={"ok": True, "data": data, "error": None})


def test_client_trust_env_false_and_timeouts() -> None:
    transport = httpx.MockTransport(lambda req: httpx.Response(200))
    with OdinClient(transport=transport) as client:
        assert isinstance(client.http_client, httpx.Client)
        assert client.http_client.trust_env is False
        assert client.http_client._trust_env is False
        timeout = client.http_client.timeout
        assert timeout.connect is not None and timeout.connect > 0
        assert client.vision_timeout_sec == 90.0


def test_ingest_source_app_no_attachments_and_statuses() -> None:
    seen_bodies: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/muninn/ingest"
        seen_bodies.append(json.loads(request.content.decode("utf-8")))
        if len(seen_bodies) == 1:
            return _ok({"status": "created", "item_id": "item-1"})
        return _ok({"status": "duplicate", "item_id": "item-1"})

    record = _record()
    rec_payload = record.to_payload()
    assert rec_payload["source_app"] == "sleipnir"
    assert "attachments" not in rec_payload

    dirty_dict = {
        "title": "外部传入",
        "content_text": "带附件防呆验证",
        "occurred_at": "2026-12-31T12:00:00+08:00",
        "source_app": "wrong_caller",
        "attachments": ["/etc/passwd"],
    }
    with OdinClient(transport=httpx.MockTransport(handler)) as client:
        r1 = client.ingest(record)
        r2 = client.ingest(dirty_dict)

    assert r1.ok is True and r1.status == "created" and r1.item_id == "item-1"
    assert r2.ok is True and r2.status == "duplicate" and r2.item_id == "item-1"
    assert seen_bodies[0]["source_app"] == "sleipnir"
    assert "attachments" not in seen_bodies[0]
    assert seen_bodies[1]["source_app"] == "sleipnir"
    assert "attachments" not in seen_bodies[1]


def test_ingest_offline_queues_then_flush_succeeds(tmp_path: Path) -> None:
    online = {"value": False}
    received: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if not online["value"]:
            raise httpx.ConnectError("connection refused")
        body = json.loads(request.content.decode("utf-8"))
        received.append(body)
        return _ok({"status": "created", "item_id": f"id-{len(received)}"})

    queue_dir = tmp_path / "pending"
    with OdinClient(queue_dir=queue_dir, transport=httpx.MockTransport(handler)) as client:
        first = client.ingest(_record("u1"))
        second = client.ingest(_record("u2"))
        assert first.status == "queued" and first.ok is False
        assert first.queued_path is not None and first.queued_path.is_file()
        assert second.status == "queued"
        assert len(list(queue_dir.glob("*.json"))) == 2
        assert received == []

        saved = json.loads(first.queued_path.read_text(encoding="utf-8"))
        assert saved["payload"]["source_app"] == "sleipnir"
        assert "queued_at" in saved and "reason" in saved

        # 未恢复前 fallback_to_queue=False 必须抛 OdinOfflineError 且不入队
        with pytest.raises(OdinOfflineError):
            client.ingest(_record("u3"), fallback_to_queue=False)
        assert len(list(queue_dir.glob("*.json"))) == 2

        online["value"] = True
        stats = client.flush_pending()

    assert stats == {
        "total": 2,
        "pushed": 2,
        "duplicate": 0,
        "failed": 0,
        "remaining": 0,
    }
    assert len(received) == 2
    assert list(queue_dir.glob("*.json")) == []


def test_pending_queue_flush_duplicate_and_offline_break(tmp_path: Path) -> None:
    queue = PendingIngestQueue(tmp_path / "q")
    for i in range(3):
        queue.enqueue({"i": i}, reason="test")

    calls: list[int] = []

    def ingest_fn(payload: dict[str, Any]) -> dict[str, Any]:
        calls.append(payload["i"])
        if payload["i"] == 0:
            return {"status": "duplicate", "ok": True}
        raise OdinOfflineError("still offline")

    stats = queue.flush(ingest_fn)
    assert len(calls) == 2
    assert stats == {
        "total": 3,
        "pushed": 0,
        "duplicate": 1,
        "failed": 0,
        "remaining": 2,
    }


def test_ingest_5xx_also_queues(tmp_path: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, json={"ok": False, "error": "busy"})

    with OdinClient(queue_dir=tmp_path / "q", transport=httpx.MockTransport(handler)) as client:
        result = client.ingest(_record())
        assert result.status == "queued" and result.queued_path is not None


def test_ingest_400_raises_api_error_without_enqueue(tmp_path: Path) -> None:
    def mock_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            400,
            json={
                "ok": False,
                "data": None,
                "error": {"code": "PATH_TRAVERSAL", "message": "source_uri 非法"},
            },
        )

    queue_dir = tmp_path / "should_not_exist"
    with OdinClient(queue_dir=queue_dir, transport=httpx.MockTransport(mock_handler)) as client:
        with pytest.raises(OdinApiError) as exc_info:
            client.ingest(_record("../escape"))
        assert exc_info.value.status_code == 400
        assert exc_info.value.code == "PATH_TRAVERSAL"
        assert "source_uri" in exc_info.value.message
    assert not queue_dir.exists() or not list(queue_dir.glob("*.json"))


def test_chat_vision_openai_protocol_and_error_parsing() -> None:
    def ok_handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/chat/completions"
        assert request.headers["Authorization"] == "Bearer sleipnir"
        body = json.loads(request.content.decode("utf-8"))
        assert body["model"] == "vision"
        assert "tools" not in body
        assert "response_format" not in body
        assert body["messages"][0] == {"role": "system", "content": "你是助手"}
        user_blocks = body["messages"][1]["content"]
        assert user_blocks[0] == {"type": "text", "text": "图里有什么"}
        assert user_blocks[1]["type"] == "image_url"
        assert user_blocks[1]["image_url"]["url"].startswith("data:image/png;base64,")
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-1",
                "object": "chat.completion",
                "model": "qwen-vl-local",
                "choices": [
                    {"index": 0, "message": {"role": "assistant", "content": "一只猫"}}
                ],
                "usage": {"prompt_tokens": 12, "completion_tokens": 4, "total_tokens": 16},
            },
        )

    png_bytes = b"\x89PNG\r\n\x1a\nfake-bytes"
    uri = encode_image_bytes_to_data_uri(png_bytes)
    assert uri.startswith("data:image/png;base64,")

    with OdinClient(transport=httpx.MockTransport(ok_handler)) as client:
        result = client.chat_vision(
            "图里有什么",
            [(png_bytes, "image/png")],
            system_prompt="你是助手",
        )
    assert result.text == "一只猫"
    assert result.model == "qwen-vl-local"
    assert result.usage["total_tokens"] == 16


@pytest.mark.parametrize("status_code", [400, 500])
def test_chat_vision_openai_error_format(status_code: int) -> None:
    def err_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            status_code,
            json={
                "error": {
                    "message": "bad request payload",
                    "type": "invalid_request_error",
                    "code": "bad_img",
                }
            },
        )

    with OdinClient(transport=httpx.MockTransport(err_handler)) as client:
        with pytest.raises(OdinApiError) as exc_info:
            client.chat_vision("bad", [])
        assert exc_info.value.status_code == status_code
        assert exc_info.value.code == "bad_img"
        assert exc_info.value.message == "bad request payload"


def test_chat_text_and_mimir_exists_and_health() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        if request.url.path == "/api/huginn/chat":
            body = json.loads(request.content.decode("utf-8"))
            assert body["profile"] == "cheap"
            return _ok({"reply": "收到回复"})
        if request.url.path == "/api/mimir/exists":
            body = json.loads(request.content.decode("utf-8"))
            return _ok({"existing": body["source_uris"][:1]})
        return httpx.Response(404)

    with OdinClient(transport=httpx.MockTransport(handler)) as client:
        assert client.chat_text([{"role": "user", "content": "你好"}]) == "收到回复"
        assert client.mimir_exists(["u1", "u2"]) == {"u1"}
        assert client.health() is True
        with pytest.raises(ValueError):
            client.chat_text([{"role": "user", "content": 123}])  # type: ignore[dict-item]

    # mimir_exists 兼容列表与 {"exists": [...]} 结构，health 异常不抛错
    def alt_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/health":
            raise httpx.ConnectError("down")
        return _ok({"exists": ["u2"]})

    with OdinClient(transport=httpx.MockTransport(alt_handler)) as client:
        assert client.health() is False
        assert client.mimir_exists(["u1", "u2"]) == {"u2"}
