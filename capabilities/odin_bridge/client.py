"""Odin HTTP 客户端：强制 trust_env=False 绕过本地代理，严格对齐 Odin 契约。"""

from __future__ import annotations

import base64
import logging
from pathlib import Path
from typing import Any

import httpx

from .models import (
    IngestRecord,
    IngestResult,
    OdinApiError,
    OdinBridgeError,
    OdinOfflineError,
    VisionResult,
)
from .queue import PendingIngestQueue

logger = logging.getLogger(__name__)


def encode_image_bytes_to_data_uri(
    image_bytes: bytes,
    mime_type: str = "image/png",
) -> str:
    """把图片字节编码为 data URI。"""
    encoded = base64.b64encode(image_bytes).decode("ascii")
    return f"data:{mime_type};base64,{encoded}"


def _extract_error_fields(payload: Any, fallback_text: str = "") -> tuple[str | None, str]:
    """从 Odin 或 OpenAI 错误体中提取 (code, message)。"""
    if isinstance(payload, dict):
        err = payload.get("error")
        if isinstance(err, dict):
            code = err.get("code") or err.get("type")
            msg = str(err.get("message") or payload.get("message") or fallback_text)
            return (str(code) if code is not None else None), msg
        if isinstance(err, str) and err:
            code = payload.get("code")
            return (str(code) if code is not None else None), err
        msg = payload.get("message") or payload.get("detail")
        if msg is not None:
            code = payload.get("code")
            return (str(code) if code is not None else None), str(msg)
    return None, fallback_text[:200]


class OdinClient:
    """请求 127.0.0.1:8700 Odin 服务的同步客户端，支持 context manager。"""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8700",
        caller: str = "sleipnir",
        timeout_sec: float = 30.0,
        vision_timeout_sec: float = 90.0,
        queue_dir: Path | None = Path("runs/odin_pending"),
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.caller = caller
        self.timeout_sec = float(timeout_sec)
        self.vision_timeout_sec = float(vision_timeout_sec)
        self.queue_dir = Path(queue_dir) if queue_dir is not None else None
        self._client = httpx.Client(
            base_url=base_url.rstrip("/"),
            trust_env=False,
            timeout=self.timeout_sec,
            transport=transport,
        )

    @property
    def http_client(self) -> httpx.Client:
        """暴露底层 httpx.Client 便于检查 trust_env 等配置。"""
        return self._client

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> OdinClient:
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def _send(self, method: str, path: str, **kwargs: Any) -> httpx.Response:
        try:
            return self._client.request(method, path, **kwargs)
        except httpx.HTTPError as exc:
            raise OdinOfflineError(f"Odin 网络不可达或超时：{exc}") from exc

    def _post_envelope(self, path: str, body: dict[str, Any]) -> Any:
        """POST 三段式信封接口；网络/5xx 抛 OdinOfflineError，4xx/ok=False 抛 OdinApiError。"""
        resp = self._send("POST", path, json=body, timeout=self.timeout_sec)
        payload: Any = None
        try:
            payload = resp.json()
        except ValueError:
            if resp.status_code < 400:
                raise OdinBridgeError(f"{path} 返回非 JSON 内容") from None
        if resp.status_code >= 500:
            _, msg = _extract_error_fields(payload, resp.text)
            raise OdinOfflineError(f"Odin 服务端暂不可用 HTTP {resp.status_code}: {msg}")
        if resp.status_code >= 400:
            code, msg = _extract_error_fields(payload, resp.text)
            raise OdinApiError(resp.status_code, code, msg)
        if isinstance(payload, dict) and "ok" in payload:
            if not payload.get("ok"):
                code, msg = _extract_error_fields(payload, resp.text)
                raise OdinApiError(resp.status_code, code, msg)
            return payload.get("data")
        return payload

    def health(self) -> bool:
        """GET /health（3 秒短超时）；任何连接异常或异常状态码均返回 False。"""
        try:
            resp = self._client.get("/health", timeout=3.0)
            return resp.is_success
        except Exception as exc:
            logger.debug("Odin health 检查失败：%s", exc)
            return False

    def mimir_exists(self, source_uris: list[str]) -> set[str]:
        """查询 Mimir 已存在的 source_uri 集合。"""
        data = self._post_envelope("/api/mimir/exists", {"source_uris": source_uris})
        items: Any = data
        if isinstance(data, dict):
            for key in ("existing", "exists"):
                if isinstance(data.get(key), list):
                    items = data[key]
                    break
            else:
                return {str(k) for k, v in data.items() if v}
        if not isinstance(items, list):
            return set()
        return {str(item) for item in items if isinstance(item, str)}

    def ingest(
        self,
        record: IngestRecord | dict[str, Any],
        fallback_to_queue: bool = True,
    ) -> IngestResult:
        """推送一条记录到 Muninn；离线/超时/5xx 时按配置落本地队列，4xx 直接抛错。"""
        payload = record.to_payload() if isinstance(record, IngestRecord) else dict(record)
        payload["source_app"] = "sleipnir"
        # 二次防呆：绝不向 /api/muninn/ingest 发送非空（或任何）attachments 字段
        payload.pop("attachments", None)
        try:
            data = self._post_envelope("/api/muninn/ingest", payload)
        except OdinOfflineError as exc:
            if not fallback_to_queue or self.queue_dir is None:
                raise
            queued_path = PendingIngestQueue(self.queue_dir).enqueue(payload, reason=str(exc))
            return IngestResult(ok=False, status="queued", queued_path=queued_path, error=str(exc))

        if not isinstance(data, dict):
            return IngestResult(ok=True, status="created")
        raw_status = str(data.get("status") or "created")
        status = "duplicate" if (data.get("duplicate") is True or raw_status == "duplicate") else "created"
        item_id = data.get("item_id") or data.get("id")
        return IngestResult(
            ok=bool(data.get("ok", True)),
            status=status,
            item_id=str(item_id) if item_id is not None else None,
        )

    def flush_pending(self) -> dict[str, int]:
        """补推本地离线积压记录并返回统计摘要。"""
        if self.queue_dir is None:
            return {"total": 0, "pushed": 0, "duplicate": 0, "failed": 0, "remaining": 0}

        def _ingest_fn(payload: dict[str, Any]) -> dict[str, Any]:
            result = self.ingest(payload, fallback_to_queue=False)
            return {"ok": result.ok, "status": result.status}

        return PendingIngestQueue(self.queue_dir).flush(_ingest_fn)

    def chat_text(
        self,
        messages: list[dict[str, str]],
        profile: str = "cheap",
        json_mode: bool = False,
        temperature: float | None = None,
    ) -> str:
        """纯文本对话，走 /api/huginn/chat 三段式信封。"""
        for msg in messages:
            if not isinstance(msg, dict) or not isinstance(msg.get("content"), str):
                raise ValueError("chat_text 要求所有 message 的 content 必须为 str")
        body: dict[str, Any] = {
            "messages": messages,
            "profile": profile,
            "caller": self.caller,
            "json_mode": json_mode,
        }
        if temperature is not None:
            body["temperature"] = temperature
        data = self._post_envelope("/api/huginn/chat", body)
        if isinstance(data, str):
            return data
        if isinstance(data, dict):
            for key in ("reply", "content", "text", "response", "answer", "message"):
                if isinstance(data.get(key), str):
                    return data[key]
        raise OdinBridgeError("无法从 /api/huginn/chat 信封 data 中提取回复文本")

    def chat_vision(
        self,
        prompt: str,
        images: list[tuple[bytes, str]],
        system_prompt: str | None = None,
        max_tokens: int = 1024,
        temperature: float | None = 0.2,
    ) -> VisionResult:
        """多模态视觉对话：严格走 /v1/chat/completions 原生 OpenAI 协议。"""
        content: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
        for image_bytes, mime_type in images:
            uri = encode_image_bytes_to_data_uri(image_bytes, mime_type)
            content.append({"type": "image_url", "image_url": {"url": uri}})
        messages: list[dict[str, Any]] = []
        if system_prompt is not None:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": content})
        body: dict[str, Any] = {"model": "vision", "messages": messages, "max_tokens": max_tokens}
        if temperature is not None:
            body["temperature"] = temperature
        resp = self._send(
            "POST",
            "/v1/chat/completions",
            json=body,
            headers={"Authorization": f"Bearer {self.caller}"},
            timeout=self.vision_timeout_sec,
        )
        if resp.status_code >= 400:
            try:
                err_body: Any = resp.json()
            except ValueError:
                err_body = None
            code, msg = _extract_error_fields(err_body, resp.text)
            raise OdinApiError(resp.status_code, code, msg)
        try:
            data = resp.json()
            choice = data["choices"][0]
            text = choice["message"]["content"]
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise OdinBridgeError(f"/v1/chat/completions 原生响应解析失败：{exc}") from exc
        if not isinstance(text, str):
            raise OdinBridgeError("/v1/chat/completions 返回的 content 不是字符串")
        usage = data.get("usage")
        model = data.get("model")
        return VisionResult(
            text=text,
            model=str(model) if model is not None else None,
            usage=usage if isinstance(usage, dict) else {},
        )
