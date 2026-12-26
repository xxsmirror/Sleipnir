"""演练空驱动、调试标注渲染与 PNG 落盘工具（opencv-python + numpy）。"""

from __future__ import annotations

import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from contracts import ActionRecord, Detection, Frame, Point

_GREEN = (0, 255, 0)
_RED = (0, 0, 255)
_YELLOW = (0, 255, 255)
_WHITE = (255, 255, 255)
_BLACK = (0, 0, 0)
_CROSSHAIR_RADIUS = 12


class DryRunInputPort:
    """演练空驱动：绝不触碰真实鼠键，只把动作记录为 dry_run=True 的 ActionRecord。"""

    def __init__(self) -> None:
        self._records: list[ActionRecord] = []
        self._release_count = 0

    def _record(self, action: str, params: dict[str, Any]) -> None:
        self._records.append(
            ActionRecord(
                timestamp_ms=int(time.time() * 1000),
                action=action,
                params=params,
                dry_run=True,
            )
        )

    def move(self, p: Point) -> None:
        """记录移动到逻辑点 p。"""
        self._record("move", {"x": p.x, "y": p.y})

    def click(self, p: Point, button: str = "left") -> None:
        """记录在逻辑点 p 的点击。"""
        self._record("click", {"x": p.x, "y": p.y, "button": button})

    def swipe(self, start: Point, end: Point, duration_ms: int = 200) -> None:
        """记录从 start 到 end 的滑动。"""
        self._record(
            "swipe",
            {
                "start_x": start.x,
                "start_y": start.y,
                "end_x": end.x,
                "end_y": end.y,
                "duration_ms": duration_ms,
            },
        )

    def key_press(self, key: str, hold_ms: int = 50) -> None:
        """记录按键动作。"""
        self._record("key_press", {"key": key, "hold_ms": hold_ms})

    def release_all(self) -> None:
        """记录全量释放动作，并累计调用次数。"""
        self._release_count += 1
        self._record("release_all", {})

    def pop_records(self) -> list[ActionRecord]:
        """取出并清空截至目前累计的动作记录。"""
        records = list(self._records)
        self._records.clear()
        return records

    @property
    def all_records(self) -> list[ActionRecord]:
        """返回当前尚未取走的全部动作记录副本。"""
        return list(self._records)

    @property
    def release_count(self) -> int:
        """release_all() 被调用的累计次数。"""
        return self._release_count


def _is_int_value(value: Any) -> bool:
    return isinstance(value, (int, np.integer)) and not isinstance(value, bool)


def annotate_frame(
    frame: Frame,
    detections: list[Detection],
    actions: list[ActionRecord],
) -> Frame:
    """在图像副本上绘制视觉调试层并返回新 Frame，不修改原帧与原始图像。"""
    image = frame.image
    if not isinstance(image, np.ndarray) or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("annotate_frame 需要 shape=(H, W, 3) 的 BGR ndarray 图像")
    canvas = image.copy()

    for det in detections:
        box = det.box
        x1 = int(box.x)
        y1 = int(box.y)
        x2 = int(box.x + box.width - 1)
        y2 = int(box.y + box.height - 1)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), _GREEN, 2)
        label_text = f"{det.label} {det.confidence:.2f}"
        text_x = max(0, min(x1, canvas.shape[1] - 160))
        text_y = y1 - 6 if y1 >= 16 else y2 + 16
        cv2.putText(
            canvas,
            label_text,
            (text_x, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            _GREEN,
            1,
            cv2.LINE_AA,
        )

    for action in actions:
        params = action.params
        if action.action == "click":
            x_value = params.get("x")
            y_value = params.get("y")
            if _is_int_value(x_value) and _is_int_value(y_value):
                cx, cy = int(x_value), int(y_value)
                cv2.line(
                    canvas,
                    (cx - _CROSSHAIR_RADIUS, cy),
                    (cx + _CROSSHAIR_RADIUS, cy),
                    _RED,
                    2,
                )
                cv2.line(
                    canvas,
                    (cx, cy - _CROSSHAIR_RADIUS),
                    (cx, cy + _CROSSHAIR_RADIUS),
                    _RED,
                    2,
                )
        elif action.action == "swipe":
            sx = params.get("start_x")
            sy = params.get("start_y")
            ex = params.get("end_x")
            ey = params.get("end_y")
            if all(_is_int_value(v) for v in (sx, sy, ex, ey)):
                cv2.arrowedLine(
                    canvas,
                    (int(sx), int(sy)),
                    (int(ex), int(ey)),
                    _YELLOW,
                    2,
                    cv2.LINE_AA,
                    0,
                    0.25,
                )

    header = f"frame_id={frame.frame_id} actions={len(actions)}"
    cv2.putText(
        canvas, header, (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, _BLACK, 4, cv2.LINE_AA
    )
    cv2.putText(
        canvas, header, (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, _WHITE, 2, cv2.LINE_AA
    )
    return replace(frame, image=canvas)


def write_image_png(image: Any, path: Path) -> None:
    """供 Blackbox 作为 image_writer 回调：用 imencode 将 BGR ndarray 编码写入 PNG。"""
    if not isinstance(image, np.ndarray) or image.size == 0:
        raise ValueError("write_image_png 需要非空的 numpy 图像数组")
    target = Path(path)
    ok, encoded = cv2.imencode(".png", image)
    if not ok:
        raise RuntimeError(f"PNG 编码失败：{target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(encoded.tobytes())