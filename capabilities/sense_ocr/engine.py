"""RapidOCR 懒加载引擎（支持 ROI 局部识别与可注入离线后端）。"""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any

import numpy as np

from contracts import Rect

from .models import OcrLine, OcrUnavailableError

logger = logging.getLogger(__name__)

_INSTALL_HINT = "pip install rapidocr-onnxruntime"


def _unpack_item(item: Any) -> tuple[Any, str, float] | None:
    """兼容 [quad, text, score] 列表项与 v2+ 对象属性两种返回格式。"""
    if isinstance(item, (list, tuple)) and len(item) >= 3:
        return item[0], str(item[1]), float(item[2])
    quad = getattr(item, "box", None)
    if quad is None:
        quad = getattr(item, "quad", None)
    if quad is None:
        quad = getattr(item, "bbox", None)
    text = getattr(item, "text", None)
    if text is None:
        text = getattr(item, "txt", None)
    score = getattr(item, "score", None)
    if score is None:
        score = getattr(item, "confidence", None)
    if quad is None or text is None or score is None:
        return None
    return quad, str(text), float(score)


def _quad_to_rect(quad: Any, offset_x: int, offset_y: int) -> Rect:
    """将四点多边形转为整帧坐标系下的外接矩形。"""
    if isinstance(quad, Rect):
        return Rect(
            x=quad.x + offset_x,
            y=quad.y + offset_y,
            width=quad.width,
            height=quad.height,
        )
    points = np.asarray(quad, dtype=float).reshape(-1, 2)
    x0 = int(np.floor(points[:, 0].min())) + offset_x
    y0 = int(np.floor(points[:, 1].min())) + offset_y
    x1 = int(np.ceil(points[:, 0].max())) + offset_x
    y1 = int(np.ceil(points[:, 1].max())) + offset_y
    return Rect(x=x0, y=y0, width=max(1, x1 - x0), height=max(1, y1 - y0))


class OcrEngine:
    """RapidOCR 封装：首次识别才加载模型，未安装时抛出 OcrUnavailableError。"""

    def __init__(
        self,
        min_score: float = 0.5,
        backend: Callable[[np.ndarray], Any] | None = None,
    ) -> None:
        if not (0.0 <= float(min_score) <= 1.0):
            raise ValueError(f"min_score 必须在 [0, 1] 之间，实际为 {min_score!r}")
        self.min_score = float(min_score)
        self._backend = backend
        self._engine: Any = None

    def _resolve_backend(self) -> Callable[[np.ndarray], Any]:
        if self._backend is not None:
            return self._backend
        if self._engine is None:
            try:
                from rapidocr_onnxruntime import RapidOCR
            except ImportError as exc:
                raise OcrUnavailableError(
                    "未安装 rapidocr-onnxruntime，无法执行 OCR；"
                    f"请先执行：{_INSTALL_HINT}"
                ) from exc
            try:
                self._engine = RapidOCR()
            except Exception as exc:  # 模型加载失败同样视为 OCR 不可用
                raise OcrUnavailableError(
                    f"RapidOCR 初始化失败（{exc}）；请检查安装：{_INSTALL_HINT}"
                ) from exc
            self._backend = self._engine
        return self._backend

    @staticmethod
    def _extract_items(raw: Any) -> list[Any]:
        if isinstance(raw, tuple):
            raw = raw[0] if raw else None
        if raw is None:
            return []
        boxes = getattr(raw, "boxes", None)
        txts = getattr(raw, "txts", None)
        scores = getattr(raw, "scores", None)
        if boxes is not None and txts is not None and scores is not None:
            return list(zip(boxes, txts, scores))
        if isinstance(raw, (list, tuple)):
            return list(raw)
        return []

    def recognize(
        self, image_bgr: np.ndarray, roi: Rect | None = None
    ) -> list[OcrLine]:
        """识别整图或 ROI 内文字，返回按阅读顺序（先 y 后 x）排序的结果。"""
        if image_bgr is None:
            raise ValueError("image_bgr 不能为空")
        image = np.asarray(image_bgr)
        if image.size == 0:
            raise ValueError("image_bgr 不能是空图像")
        height, width = image.shape[:2]
        offset_x, offset_y = 0, 0
        region = image
        if roi is not None:
            x0 = max(0, roi.x)
            y0 = max(0, roi.y)
            x1 = min(width, roi.x + roi.width)
            y1 = min(height, roi.y + roi.height)
            if x1 <= x0 or y1 <= y0:
                return []
            region = image[y0:y1, x0:x1]
            offset_x, offset_y = x0, y0
        backend = self._resolve_backend()
        raw = backend(region)
        lines: list[OcrLine] = []
        for item in self._extract_items(raw):
            unpacked = _unpack_item(item)
            if unpacked is None:
                continue
            quad, text, score = unpacked
            if score < self.min_score or not text.strip():
                continue
            lines.append(
                OcrLine(
                    text=text,
                    bbox=_quad_to_rect(quad, offset_x, offset_y),
                    score=score,
                )
            )
        lines.sort(key=lambda line: (line.bbox.y, line.bbox.x))
        return lines

    def extract_text(
        self, image_bgr: np.ndarray, roi: Rect | None = None, joiner: str = "\n"
    ) -> str:
        """将识别到的文本行按阅读顺序拼接返回。"""
        return joiner.join(line.text for line in self.recognize(image_bgr, roi=roi))
