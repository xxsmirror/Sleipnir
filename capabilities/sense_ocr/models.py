"""OCR 结果模型与异常。"""

from __future__ import annotations

from dataclasses import dataclass

from contracts import Rect


class OcrUnavailableError(RuntimeError):
    """RapidOCR 依赖缺失或初始化失败。"""


@dataclass(frozen=True)
class OcrLine:
    """单行 OCR 结果：文本、整帧坐标系外接框与置信度。"""

    text: str
    bbox: Rect
    score: float
