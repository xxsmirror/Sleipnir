"""模板匹配检测器（opencv-python + numpy）。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np

from contracts import Detection, Frame, Rect

_MAX_CANDIDATES = 5000


def _to_bgr(image: Any, name: str) -> np.ndarray:
    """将任意灰度/四通道/BGR 图像统一转为连续的 BGR uint8 数组。"""
    if image is None:
        raise ValueError(f"{name} 不能为空")
    arr = np.asarray(image)
    if arr.size == 0:
        raise ValueError(f"{name} 不能是空图像")
    if arr.ndim == 2:
        arr = cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
    elif arr.ndim == 3 and arr.shape[2] == 4:
        arr = arr[:, :, :3]
    elif arr.ndim == 3 and arr.shape[2] == 1:
        arr = cv2.cvtColor(arr[:, :, 0], cv2.COLOR_GRAY2BGR)
    elif not (arr.ndim == 3 and arr.shape[2] == 3):
        raise ValueError(f"{name} 必须是 BGR 图像，实际形状为 {arr.shape}")
    return np.ascontiguousarray(arr, dtype=np.uint8)


def _iou(a: Rect, b: Rect) -> float:
    """计算两个矩形框的交并比（IoU）。"""
    x0 = max(a.x, b.x)
    y0 = max(a.y, b.y)
    x1 = min(a.x + a.width, b.x + b.width)
    y1 = min(a.y + a.height, b.y + b.height)
    if x1 <= x0 or y1 <= y0:
        return 0.0
    intersection = (x1 - x0) * (y1 - y0)
    union = a.width * a.height + b.width * b.height - intersection
    return intersection / union if union > 0 else 0.0


class TemplateDetector:
    """基于 cv2.matchTemplate(TM_CCOEFF_NORMED) + 贪心 NMS 的模板检测器。"""

    source_name = "template"

    def __init__(
        self,
        label: str,
        template_path: Path | None = None,
        template_image: Any = None,
        threshold: float = 0.85,
        max_results: int = 5,
        nms_iou: float = 0.3,
    ) -> None:
        if not isinstance(label, str) or not label.strip():
            raise ValueError(f"label 必须是非空字符串，实际为 {label!r}")
        if (template_path is None) == (template_image is None):
            raise ValueError("template_path 与 template_image 必须且只能提供一个")
        if not (0.0 < float(threshold) <= 1.0):
            raise ValueError(f"threshold 必须在 (0, 1] 之间，实际为 {threshold!r}")
        if type(max_results) is not int or max_results <= 0:
            raise ValueError(f"max_results 必须是正整数，实际为 {max_results!r}")
        if not (0.0 <= float(nms_iou) <= 1.0):
            raise ValueError(f"nms_iou 必须在 [0, 1] 之间，实际为 {nms_iou!r}")
        self.label = label
        self.threshold = float(threshold)
        self.max_results = max_results
        self.nms_iou = float(nms_iou)
        if template_path is not None:
            self.template_path: Path | None = Path(template_path)
            self._template = self._load_template(self.template_path)
        else:
            self.template_path = None
            self._template = _to_bgr(template_image, "template_image")

    @staticmethod
    def _load_template(path: Path) -> np.ndarray:
        """用 imdecode 读取模板图，规避 Windows 中文路径下 imread 的编码问题。"""
        if not path.is_file():
            raise FileNotFoundError(f"模板图片不存在：{path}")
        data = np.frombuffer(path.read_bytes(), dtype=np.uint8)
        image = cv2.imdecode(data, cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"无法解码模板图片（文件损坏或格式不受支持）：{path}")
        return np.ascontiguousarray(image)

    def detect(self, frame: Frame, roi: Rect | None = None) -> list[Detection]:
        """在整帧或 ROI 内做模板匹配，返回整帧逻辑坐标系下的 Detection 列表。"""
        image = _to_bgr(frame.image, "frame.image")
        frame_height, frame_width = image.shape[:2]
        offset_x, offset_y = 0, 0
        if roi is None:
            region = image
        else:
            x0 = max(0, roi.x)
            y0 = max(0, roi.y)
            x1 = min(frame_width, roi.x + roi.width)
            y1 = min(frame_height, roi.y + roi.height)
            if x1 <= x0 or y1 <= y0:
                return []
            region = image[y0:y1, x0:x1]
            offset_x, offset_y = x0, y0

        tpl_h, tpl_w = self._template.shape[:2]
        reg_h, reg_w = region.shape[:2]
        if tpl_w > reg_w or tpl_h > reg_h:
            return []
        scores = cv2.matchTemplate(region, self._template, cv2.TM_CCOEFF_NORMED)
        flat = scores.ravel()
        if flat.size > _MAX_CANDIDATES:
            indices = np.argpartition(flat, flat.size - _MAX_CANDIDATES)
            indices = indices[flat.size - _MAX_CANDIDATES :]
        else:
            indices = np.arange(flat.size)
        order = indices[np.argsort(flat[indices])[::-1]]

        score_width = scores.shape[1]
        kept: list[tuple[float, Rect]] = []
        for raw_index in order:
            score = float(flat[int(raw_index)])
            if score < self.threshold:
                break
            y, x = divmod(int(raw_index), score_width)
            box = Rect(
                x=x + offset_x,
                y=y + offset_y,
                width=tpl_w,
                height=tpl_h,
            )
            if any(_iou(box, existing) > self.nms_iou for _, existing in kept):
                continue
            kept.append((score, box))
            if len(kept) >= self.max_results:
                break

        return [
            Detection(
                label=self.label,
                confidence=score,
                box=box,
                source=self.source_name,
            )
            for score, box in kept
        ]
