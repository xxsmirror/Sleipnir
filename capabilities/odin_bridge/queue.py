"""Odin 离线优雅降级队列：原子落盘与幂等补推。"""

from __future__ import annotations

import json
import logging
import os
import uuid
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .models import OdinBridgeError, OdinOfflineError

logger = logging.getLogger(__name__)


class PendingIngestQueue:
    """本地待补推队列，每条记录独立保存为 UTF-8 JSON 文件。"""

    def __init__(self, queue_dir: Path = Path("runs/odin_pending")) -> None:
        self.queue_dir = Path(queue_dir)

    def enqueue(self, payload: dict[str, Any], reason: str = "") -> Path:
        """原子写入 payload、queued_at 与 reason，文件名含时间戳与随机串。"""
        self.queue_dir.mkdir(parents=True, exist_ok=True)
        now = datetime.now(timezone.utc)
        stamp = now.strftime("%Y%m%dT%H%M%S%fZ")
        short_id = uuid.uuid4().hex[:8]
        target = self.queue_dir / f"{stamp}_{short_id}.json"
        tmp_path = self.queue_dir / f"{target.name}.{os.getpid()}.tmp"
        body = {
            "payload": payload,
            "queued_at": now.isoformat(),
            "reason": reason,
        }
        try:
            tmp_path.write_text(
                json.dumps(body, ensure_ascii=False),
                encoding="utf-8",
            )
            os.replace(tmp_path, target)
        finally:
            if tmp_path.exists():
                tmp_path.unlink()
        return target

    def list_pending(self) -> list[Path]:
        """按文件名升序（即入队时间顺序）返回待补推文件。"""
        if not self.queue_dir.is_dir():
            return []
        return sorted(
            p for p in self.queue_dir.glob("*.json") if p.is_file()
        )

    def flush(
        self,
        ingest_fn: Callable[[dict[str, Any]], dict[str, Any]],
    ) -> dict[str, int]:
        """幂等补推；created/duplicate 删除文件，遇 OdinOfflineError 立即中止。"""
        files = self.list_pending()
        stats = {
            "total": len(files),
            "pushed": 0,
            "duplicate": 0,
            "failed": 0,
            "remaining": 0,
        }
        for path in files:
            try:
                record = json.loads(path.read_text(encoding="utf-8"))
                payload = (
                    record.get("payload", record)
                    if isinstance(record, dict)
                    else record
                )
                result = ingest_fn(payload)
            except OdinOfflineError as exc:
                logger.warning("Odin 仍离线，中止补推并保留剩余文件：%s", exc)
                break
            except (OSError, ValueError, OdinBridgeError) as exc:
                logger.warning("补推文件 %s 失败：%s", path.name, exc)
                stats["failed"] += 1
                continue

            status = self._extract_status(result)
            if status == "duplicate":
                stats["duplicate"] += 1
                path.unlink(missing_ok=True)
            elif status == "created" or (
                status is None and self._extract_ok(result)
            ):
                stats["pushed"] += 1
                path.unlink(missing_ok=True)
            else:
                stats["failed"] += 1

        stats["remaining"] = len(self.list_pending())
        return stats

    @staticmethod
    def _extract_status(result: Any) -> str | None:
        if isinstance(result, dict):
            raw = result.get("status")
            return str(raw) if raw is not None else None
        raw = getattr(result, "status", None)
        return str(raw) if raw is not None else None

    @staticmethod
    def _extract_ok(result: Any) -> bool:
        if isinstance(result, dict):
            return bool(result.get("ok", False))
        return bool(getattr(result, "ok", False))
