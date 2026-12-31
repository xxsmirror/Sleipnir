"""Odin 通信能力包的数据模型与异常定义。"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


class OdinBridgeError(RuntimeError):
    """odin_bridge 基础异常。"""


class OdinOfflineError(OdinBridgeError):
    """Odin 网络不可达、超时或服务端 5xx 暂不可用（可离线入队稍后补推）。"""


class OdinApiError(OdinBridgeError):
    """Odin 返回 4xx 或契约业务错误（重推无意义，需调用方修正数据）。"""

    def __init__(
        self,
        status_code: int,
        code: str | None = None,
        message: str = "",
    ) -> None:
        self.status_code = int(status_code)
        self.code = code
        self.message = message
        super().__init__(f"Odin API 错误 HTTP {self.status_code} [{code}]: {message}")


@dataclass(frozen=True)
class IngestRecord:
    """写入 Muninn 知识库的原始/整理记录；严禁携带非空 attachments。"""

    title: str
    content_text: str
    occurred_at: str
    source_uri: str | None = None
    summary: str | None = None
    lang: str = "zh"
    record_type: str = "raw"
    status: str = "active"
    export_ready: bool = False
    tags: tuple[str, ...] = ()
    extra_meta: dict[str, Any] = field(default_factory=dict)

    def to_payload(self) -> dict[str, Any]:
        """序列化为 Muninn 请求体，强制 source_app 且绝不携带非空 attachments。"""
        payload: dict[str, Any] = {
            "title": self.title,
            "content_text": self.content_text,
            "occurred_at": self.occurred_at,
            "source_app": "sleipnir",
            "lang": self.lang,
            "record_type": self.record_type,
            "status": self.status,
            "export_ready": self.export_ready,
            "tags": list(self.tags),
            "extra_meta": dict(self.extra_meta),
        }
        if self.source_uri is not None:
            payload["source_uri"] = self.source_uri
        if self.summary is not None:
            payload["summary"] = self.summary
        payload.pop("attachments", None)
        return payload


@dataclass(frozen=True)
class IngestResult:
    """ingest 结果：created 新建、duplicate 去重命中、queued 已落本地待补推。"""

    ok: bool
    status: str
    item_id: str | None = None
    queued_path: Path | None = None
    error: str | None = None


@dataclass(frozen=True)
class VisionResult:
    """视觉模型原生 OpenAI 响应摘要。"""

    text: str
    model: str | None = None
    usage: dict[str, Any] = field(default_factory=dict)
