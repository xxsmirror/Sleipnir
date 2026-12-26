"""轻量 Webhook 异常通知（标准库 urllib），任何异常只降级不抛出。"""

from __future__ import annotations

import json
import logging
import urllib.request
from collections.abc import Callable
from typing import Any

logger = logging.getLogger(__name__)


class WebhookNotifier:
    """轻量 Webhook 通知器：发送失败绝不影响安全停机主流程。"""

    def __init__(
        self,
        webhook_url: str | None = None,
        timeout_sec: float = 5.0,
        sender: Callable[[str, dict[str, Any], float], None] | None = None,
    ) -> None:
        self.webhook_url = webhook_url
        self.timeout_sec = float(timeout_sec)
        self._sender = sender or self._post_json

    def notify(
        self,
        title: str,
        message: str,
        extra: dict[str, Any] | None = None,
    ) -> bool:
        """发送告警：成功返回 True；未配置地址或发送失败返回 False，绝不抛异常。"""
        if not self.webhook_url or not self.webhook_url.strip():
            return False
        payload: dict[str, Any] = {"title": title, "message": message}
        if extra is not None:
            payload["extra"] = dict(extra)
        try:
            self._sender(self.webhook_url, payload, self.timeout_sec)
        except Exception as exc:  # 通知失败只记警告，绝不干扰安全停机
            logger.warning("Webhook 通知发送失败（已降级忽略）：%s", exc)
            return False
        return True

    def _post_json(
        self, url: str, payload: dict[str, Any], timeout_sec: float
    ) -> None:
        body = json.dumps(payload, ensure_ascii=False, default=str).encode("utf-8")
        request = urllib.request.Request(
            url,
            data=body,
            headers={"Content-Type": "application/json; charset=utf-8"},
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=timeout_sec) as response:
            status = getattr(response, "status", 200)
            if status >= 400:
                raise RuntimeError(f"Webhook 返回异常状态码 HTTP {status}")