"""本地断点续传问题队列：纯 UTF-8 JSON 文件原子落盘，零数据库耦合。"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

VALID_STATUSES = ("pending", "done", "queued", "failed")


@dataclass
class QueueItem:
    """单条待提问记录：status 仅允许 pending/done/queued/failed。"""

    id: str
    question: str
    status: str = "pending"
    item_id: str | None = None
    ingest_status: str | None = None
    error: str | None = None
    updated_at: str = ""


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _normalize_question(text: str) -> str:
    """归一化问题文本用于去重：折叠所有空白并去首尾空格。"""
    return " ".join(text.split()).strip()


def _question_id(normalized: str) -> str:
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:16]


class QuestionQueueStore:
    """问题队列文件读写器：每次状态变更立即原子落盘。"""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)

    def load(self) -> list[QueueItem]:
        """读取队列；文件不存在返回空列表，损坏时抛出清晰异常。"""
        if not self.path.is_file():
            return []
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except ValueError as exc:
            raise ValueError(f"问题队列文件损坏（非合法 JSON）：{self.path}：{exc}") from exc
        raw_items = data.get("items", []) if isinstance(data, dict) else data
        if not isinstance(raw_items, list):
            raise ValueError(f"问题队列文件格式非法（items 必须是列表）：{self.path}")
        items: list[QueueItem] = []
        for raw in raw_items:
            if not isinstance(raw, dict):
                continue
            item_id = str(raw.get("id") or "")
            question = str(raw.get("question") or "")
            if not item_id or not question:
                continue
            status = str(raw.get("status") or "pending")
            if status not in VALID_STATUSES:
                status = "pending"
            items.append(
                QueueItem(
                    id=item_id,
                    question=question,
                    status=status,
                    item_id=raw.get("item_id"),
                    ingest_status=raw.get("ingest_status"),
                    error=raw.get("error"),
                    updated_at=str(raw.get("updated_at") or ""),
                )
            )
        return items

    def save(self, items: list[QueueItem]) -> None:
        """先写同目录临时文件再 os.replace 原子替换，防中断损坏。"""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"version": 1, "items": [asdict(item) for item in items]}
        text = json.dumps(payload, ensure_ascii=False, indent=2)
        fd, tmp_name = tempfile.mkstemp(
            dir=str(self.path.parent), prefix=f".{self.path.name}.", suffix=".tmp"
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
                handle.write(text)
            os.replace(tmp_name, self.path)
        except BaseException:
            try:
                Path(tmp_name).unlink(missing_ok=True)
            except OSError:
                pass
            raise

    def import_from_txt(self, txt_path: Path) -> int:
        """按行导入非空问题（跳过 # 注释），按归一化文本去重后追加为 pending。"""
        source = Path(txt_path)
        if not source.is_file():
            raise FileNotFoundError(f"问题文本文件不存在：{source}")
        items = self.load()
        seen = {_normalize_question(item.question) for item in items}
        added = 0
        now = _now_iso()
        for raw_line in source.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            normalized = _normalize_question(line)
            if not normalized or normalized in seen:
                continue
            seen.add(normalized)
            items.append(
                QueueItem(
                    id=_question_id(normalized),
                    question=normalized,
                    status="pending",
                    updated_at=now,
                )
            )
            added += 1
        if added:
            self.save(items)
        return added

    def next_pending(self) -> QueueItem | None:
        """返回队列中第一条 pending 记录，没有则返回 None。"""
        for item in self.load():
            if item.status == "pending":
                return item
        return None

    def mark_status(
        self,
        item_id_key: str,
        status: str,
        *,
        item_id: str | None = None,
        ingest_status: str | None = None,
        error: str | None = None,
    ) -> None:
        """更新指定队列项状态并立即原子落盘。"""
        if status not in VALID_STATUSES:
            raise ValueError(f"非法队列状态 {status!r}，可选：{VALID_STATUSES}")
        items = self.load()
        found = False
        for item in items:
            if item.id != item_id_key:
                continue
            item.status = status
            if item_id is not None:
                item.item_id = item_id
            if ingest_status is not None:
                item.ingest_status = ingest_status
            if error is not None:
                item.error = error
            item.updated_at = _now_iso()
            found = True
            break
        if not found:
            raise KeyError(f"队列中不存在 id={item_id_key!r} 的记录")
        self.save(items)
