"""内存循环队列黑匣子：保留最近 N 条帧、感知与动作记录，异常时落盘。"""

from __future__ import annotations

import json
import logging
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from contracts import ActionRecord, Detection, Frame

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class _Entry:
    frame: Frame
    detections: tuple[Detection, ...]
    actions: tuple[ActionRecord, ...]
    note: str


def _frame_meta(frame: Frame) -> dict[str, Any]:
    return {
        "frame_id": frame.frame_id,
        "timestamp_ms": frame.timestamp_ms,
        "width": frame.width,
        "height": frame.height,
        "source": frame.source,
        "has_image": frame.image is not None,
    }


def _detection_meta(det: Detection) -> dict[str, Any]:
    box = det.box
    return {
        "label": det.label,
        "confidence": det.confidence,
        "box": {"x": box.x, "y": box.y, "width": box.width, "height": box.height},
        "source": det.source,
    }


def _action_meta(act: ActionRecord) -> dict[str, Any]:
    return {
        "timestamp_ms": act.timestamp_ms,
        "action": act.action,
        "params": act.params,
        "dry_run": act.dry_run,
    }


def _safe_reason(reason: str) -> str:
    cleaned = "".join(
        ch if ch.isalnum() or ch in "-_" else "_" for ch in reason.strip()
    )
    return cleaned[:32] or "dump"


class Blackbox:
    """内存循环队列黑匣子：push 只占内存，dump 才把当前队列落盘。"""

    def __init__(
        self,
        capacity: int,
        dump_dir: Path,
        image_writer: Callable[[Any, Path], None] | None = None,
    ) -> None:
        if type(capacity) is not int or capacity <= 0:
            raise ValueError(f"capacity 必须是正整数，实际为 {capacity!r}")
        self.capacity = capacity
        self.dump_dir = Path(dump_dir)
        self.image_writer = image_writer
        self.total_pushed = 0
        self._entries: deque[_Entry] = deque(maxlen=capacity)

    def push(
        self,
        frame: Frame,
        detections: list[Detection] | None = None,
        actions: list[ActionRecord] | None = None,
        note: str = "",
    ) -> None:
        """写入一条记录；超过容量时由 deque 自动淘汰最旧的一条。"""
        entry = _Entry(
            frame=frame,
            detections=tuple(detections or ()),
            actions=tuple(actions or ()),
            note=note,
        )
        self._entries.append(entry)
        self.total_pushed += 1

    def dump(self, reason: str) -> Path:
        """把当前队列落盘到独立子目录，写入 summary.json 并返回该目录路径。"""
        dump_path = self._make_dump_dir(reason)
        records: list[dict[str, Any]] = []
        for index, entry in enumerate(self._entries):
            record: dict[str, Any] = {
                "index": index,
                "frame": _frame_meta(entry.frame),
                "detections": [_detection_meta(d) for d in entry.detections],
                "actions": [_action_meta(a) for a in entry.actions],
                "note": entry.note,
                "image_file": None,
            }
            image_file = self._write_image(entry.frame, index, dump_path)
            if image_file is not None:
                record["image_file"] = image_file.name
            records.append(record)
        summary = {
            "reason": reason,
            "total_pushed": self.total_pushed,
            "dumped_count": len(records),
            "dumped_at_ms": int(time.time() * 1000),
            "records": records,
        }
        summary_path = dump_path / "summary.json"
        summary_path.write_text(
            json.dumps(summary, ensure_ascii=False, indent=2, default=str),
            encoding="utf-8",
        )
        logger.info(
            "黑匣子已落盘：%s（reason=%s，count=%d）",
            dump_path,
            reason,
            len(records),
        )
        return dump_path

    def _make_dump_dir(self, reason: str) -> Path:
        stamp = time.strftime("%Y%m%d_%H%M%S")
        base_name = f"{stamp}_{_safe_reason(reason)}"
        self.dump_dir.mkdir(parents=True, exist_ok=True)
        candidate = self.dump_dir / base_name
        suffix = 1
        while candidate.exists():
            candidate = self.dump_dir / f"{base_name}_{suffix}"
            suffix += 1
        candidate.mkdir()
        return candidate

    def _write_image(self, frame: Frame, index: int, dump_path: Path) -> Path | None:
        image = frame.image
        if image is None:
            return None
        img_path = dump_path / f"{index:03d}_frame_{frame.frame_id}.png"
        if self.image_writer is not None:
            try:
                self.image_writer(image, img_path)
            except Exception as exc:  # 写出失败不应中断黑匣子落盘
                logger.warning(
                    "image_writer 写出失败（frame_id=%s）：%s", frame.frame_id, exc
                )
                return None
            return img_path if img_path.exists() else None
        if isinstance(image, (bytes, bytearray)):
            try:
                img_path.write_bytes(bytes(image))
            except OSError as exc:
                logger.warning(
                    "图像字节写出失败（frame_id=%s）：%s", frame.frame_id, exc
                )
                return None
            return img_path
        logger.debug(
            "帧不含可写出的图像数据，仅记录元数据（frame_id=%s）", frame.frame_id
        )
        return None