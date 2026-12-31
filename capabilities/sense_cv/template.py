"""模板匹配检测器与通用模板匹配工具（opencv-python + numpy）。"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from contracts import Detection, Frame, Point, Rect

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


def _validate_params(
    threshold: float, max_results: int, nms_iou: float
) -> tuple[float, int, float]:
    if not (0.0 < float(threshold) <= 1.0):
        raise ValueError(f"threshold 必须在 (0, 1] 之间，实际为 {threshold!r}")
    if type(max_results) is not int or max_results <= 0:
        raise ValueError(f"max_results 必须是正整数，实际为 {max_results!r}")
    if not (0.0 <= float(nms_iou) <= 1.0):
        raise ValueError(f"nms_iou 必须在 [0, 1] 之间，实际为 {nms_iou!r}")
    return float(threshold), max_results, float(nms_iou)


@dataclass(frozen=True)
class TemplateMatch:
    """单次模板匹配结果（整帧坐标系下的外接框、中心点与得分）。"""

    bbox: Rect
    center: Point
    score: float


def load_template_bgr(path: Path) -> np.ndarray:
    """用 imdecode 读取模板图，规避 Windows 中文路径下 imread 的编码问题。"""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"模板图片不存在：{path}")
    data = np.frombuffer(path.read_bytes(), dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"无法解码模板图片（文件损坏或格式不受支持）：{path}")
    return np.ascontiguousarray(image)


def match_all_templates(
    image_bgr: np.ndarray,
    template_bgr: np.ndarray,
    threshold: float = 0.85,
    roi: Rect | None = None,
    nms_iou: float = 0.3,
    max_results: int = 20,
) -> list[TemplateMatch]:
    """在整图或 ROI 内匹配模板，贪心 NMS 去重后按 score 降序返回。"""
    threshold, max_results, nms_iou = _validate_params(
        threshold, max_results, nms_iou
    )
    image = _to_bgr(image_bgr, "image_bgr")
    template = _to_bgr(template_bgr, "template_bgr")
    image_h, image_w = image.shape[:2]
    offset_x, offset_y = 0, 0
    if roi is None:
        region = image
    else:
        x0 = max(0, roi.x)
        y0 = max(0, roi.y)
        x1 = min(image_w, roi.x + roi.width)
        y1 = min(image_h, roi.y + roi.height)
        if x1 <= x0 or y1 <= y0:
            return []
        region = image[y0:y1, x0:x1]
        offset_x, offset_y = x0, y0
    tpl_h, tpl_w = template.shape[:2]
    reg_h, reg_w = region.shape[:2]
    if tpl_w > reg_w or tpl_h > reg_h:
        return []
    scores = cv2.matchTemplate(region, template, cv2.TM_CCOEFF_NORMED)
    flat = scores.ravel()
    if flat.size > _MAX_CANDIDATES:
        indices = np.argpartition(flat, flat.size - _MAX_CANDIDATES)
        indices = indices[flat.size - _MAX_CANDIDATES :]
    else:
        indices = np.arange(flat.size)
    order = indices[np.argsort(flat[indices])[::-1]]
    score_width = scores.shape[1]
    kept: list[TemplateMatch] = []
    for raw_index in order:
        score = float(flat[int(raw_index)])
        if score < threshold:
            break
        y, x = divmod(int(raw_index), score_width)
        bbox = Rect(x=x + offset_x, y=y + offset_y, width=tpl_w, height=tpl_h)
        if any(_iou(bbox, existing.bbox) > nms_iou for existing in kept):
            continue
        center = Point(x=bbox.x + tpl_w // 2, y=bbox.y + tpl_h // 2)
        kept.append(TemplateMatch(bbox=bbox, center=center, score=score))
        if len(kept) >= max_results:
            break
    return kept


def match_template(
    image_bgr: np.ndarray,
    template_bgr: np.ndarray,
    threshold: float = 0.85,
    roi: Rect | None = None,
) -> TemplateMatch | None:
    """返回最高分单个匹配，未命中返回 None。"""
    matches = match_all_templates(
        image_bgr, template_bgr, threshold=threshold, roi=roi, max_results=1
    )
    return matches[0] if matches else None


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
        self.label = label
        self.threshold, self.max_results, self.nms_iou = _validate_params(
            threshold, max_results, nms_iou
        )
        if template_path is not None:
            self.template_path: Path | None = Path(template_path)
            self._template = load_template_bgr(self.template_path)
        else:
            self.template_path = None
            self._template = _to_bgr(template_image, "template_image")

    def detect(self, frame: Frame, roi: Rect | None = None) -> list[Detection]:
        """在整帧或 ROI 内做模板匹配，返回整帧逻辑坐标系下的 Detection 列表。"""
        matches = match_all_templates(
            frame.image,
            self._template,
            threshold=self.threshold,
            roi=roi,
            nms_iou=self.nms_iou,
            max_results=self.max_results,
        )
        return [
            Detection(
                label=self.label,
                confidence=match.score,
                box=match.bbox,
                source=self.source_name,
            )
            for match in matches
        ]
