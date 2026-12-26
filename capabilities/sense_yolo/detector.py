"""ONNX Runtime YOLOv8/YOLO11 推理检测器（仅 onnxruntime + opencv-python + numpy）。"""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from contracts import Detection, Frame, Rect

from .preprocess import bgr_to_nchw_float32, letterbox

logger = logging.getLogger(__name__)

SOURCE_NAME = "sense_yolo"
DEFAULT_PROVIDERS = (
    "CUDAExecutionProvider",
    "DmlExecutionProvider",
    "CPUExecutionProvider",
)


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


def _normalize_class_names(
    class_names: dict[int, str] | list[str],
) -> dict[int, str]:
    """把 dict/list 形式的类别名统一为从 0 开始连续的 {class_id: name}。"""
    if isinstance(class_names, dict):
        if not class_names:
            raise ValueError("class_names 不能为空")
        if any(type(key) is not int or key < 0 for key in class_names):
            raise ValueError(
                f"class_names 的键必须是非负整数，实际为 {list(class_names)!r}"
            )
        keys = sorted(class_names)
        if keys != list(range(len(keys))):
            raise ValueError(
                f"class_names 的键必须是从 0 开始的连续整数，实际为 {keys!r}"
            )
        mapping = {key: class_names[key] for key in keys}
    elif isinstance(class_names, (list, tuple)):
        if not class_names:
            raise ValueError("class_names 不能为空")
        mapping = {index: name for index, name in enumerate(class_names)}
    else:
        raise ValueError(
            f"class_names 必须是 dict 或 list，实际为 {type(class_names).__name__}"
        )
    for index, value in mapping.items():
        if not isinstance(value, str) or not value.strip():
            raise ValueError(
                f"class_names[{index}] 必须是非空字符串，实际为 {value!r}"
            )
    return mapping


def _map_box(
    cx: float,
    cy: float,
    width: float,
    height: float,
    scale: float,
    pad_x: int,
    pad_y: int,
    offset_x: int,
    offset_y: int,
    frame_w: int,
    frame_h: int,
) -> Rect | None:
    """把 letterbox 输入坐标系下的 (cx, cy, w, h) 还原为整帧 Rect 并裁剪在整帧内。"""
    x1 = (cx - width / 2.0 - pad_x) / scale + offset_x
    y1 = (cy - height / 2.0 - pad_y) / scale + offset_y
    x2 = (cx + width / 2.0 - pad_x) / scale + offset_x
    y2 = (cy + height / 2.0 - pad_y) / scale + offset_y
    ix1 = max(0, min(frame_w, int(round(x1))))
    iy1 = max(0, min(frame_h, int(round(y1))))
    ix2 = max(0, min(frame_w, int(round(x2))))
    iy2 = max(0, min(frame_h, int(round(y2))))
    if ix2 <= ix1 or iy2 <= iy1:
        return None
    return Rect(x=ix1, y=iy1, width=ix2 - ix1, height=iy2 - iy1)


class YoloOnnxDetector:
    """ONNX Runtime 驱动的 YOLOv8/YOLO11 检测器，实现 Detector 协议。"""

    source_name = SOURCE_NAME

    def __init__(
        self,
        model_path: Path | None,
        class_names: dict[int, str] | list[str],
        input_size: tuple[int, int] = (640, 640),
        conf_threshold: float = 0.35,
        iou_threshold: float = 0.45,
        providers: Sequence[str] | None = None,
        runner: Callable[[np.ndarray], np.ndarray] | None = None,
    ) -> None:
        self.class_names = _normalize_class_names(class_names)
        if (
            not isinstance(input_size, (tuple, list))
            or len(input_size) != 2
            or any(type(item) is not int or item <= 0 for item in input_size)
        ):
            raise ValueError(
                f"input_size 必须是两个正整数 (width, height)，实际为 {input_size!r}"
            )
        self.input_size = (int(input_size[0]), int(input_size[1]))
        if not (0.0 < float(conf_threshold) <= 1.0):
            raise ValueError(
                f"conf_threshold 必须在 (0, 1] 之间，实际为 {conf_threshold!r}"
            )
        if not (0.0 <= float(iou_threshold) <= 1.0):
            raise ValueError(
                f"iou_threshold 必须在 [0, 1] 之间，实际为 {iou_threshold!r}"
            )
        self.conf_threshold = float(conf_threshold)
        self.iou_threshold = float(iou_threshold)
        if providers is not None:
            if (
                not isinstance(providers, (list, tuple))
                or not providers
                or any(
                    not isinstance(item, str) or not item.strip()
                    for item in providers
                )
            ):
                raise ValueError(
                    f"providers 必须是非空字符串列表或 None，实际为 {providers!r}"
                )
            self.providers: tuple[str, ...] | None = tuple(providers)
        else:
            self.providers = None
        if runner is not None and not callable(runner):
            raise ValueError("runner 必须是可调用对象或 None")
        self._runner = runner
        if runner is None:
            if model_path is None:
                raise ValueError("未传入 runner 时必须提供 model_path")
            self.model_path: Path | None = Path(model_path)
            if not self.model_path.is_file():
                raise FileNotFoundError(f"ONNX 模型文件不存在：{self.model_path}")
        else:
            self.model_path = Path(model_path) if model_path is not None else None
        self._session: Any = None
        self._input_name: str | None = None

    def _ensure_session(self) -> Any:
        """延迟初始化 onnxruntime.InferenceSession，按本机可用性过滤执行提供者。"""
        if self._session is not None:
            return self._session
        import onnxruntime as ort  # 延迟导入：注入 runner 的离线测试无需推理后端

        available = set(ort.get_available_providers())
        requested = list(self.providers or DEFAULT_PROVIDERS)
        selected = [name for name in requested if name in available]
        if not selected:
            logger.warning(
                "请求的 ONNX 执行提供者均不可用：%s，回退 CPUExecutionProvider",
                requested,
            )
            selected = ["CPUExecutionProvider"]
        session = ort.InferenceSession(str(self.model_path), providers=selected)
        self._session = session
        self._input_name = session.get_inputs()[0].name
        logger.info(
            "已加载 ONNX 模型：%s（providers=%s）",
            self.model_path,
            session.get_providers(),
        )
        return session

    def _infer(self, blob: np.ndarray) -> np.ndarray:
        if self._runner is not None:
            return np.asarray(self._runner(blob), dtype=np.float32)
        session = self._ensure_session()
        input_name = self._input_name or session.get_inputs()[0].name
        outputs = session.run(None, {input_name: blob})
        return np.asarray(outputs[0], dtype=np.float32)

    def _rows_from_output(self, raw: Any) -> np.ndarray:
        """把 (1, 4+nc, anchors) 或 (1, anchors, 4+nc) 输出统一成 (anchors, 4+nc)。"""
        raw_shape = np.asarray(raw).shape
        arr = np.asarray(raw, dtype=np.float32)
        while arr.ndim > 2 and arr.shape[0] == 1:
            arr = arr[0]
        expected = 4 + len(self.class_names)
        if arr.ndim != 2:
            raise ValueError(f"不支持的 YOLO 输出形状：{raw_shape}")
        if arr.shape[1] != expected and arr.shape[0] == expected:
            arr = arr.T
        if arr.shape[1] != expected:
            raise ValueError(
                f"YOLO 输出形状 {raw_shape} 不匹配 4+num_classes={expected}"
            )
        return np.ascontiguousarray(arr, dtype=np.float32)

    def detect(self, frame: Frame, roi: Rect | None = None) -> list[Detection]:
        """在整帧或 ROI 内推理检测，返回整帧逻辑坐标系下的 Detection 列表。"""
        image = _to_bgr(frame.image, "frame.image")
        frame_h, frame_w = image.shape[:2]
        offset_x, offset_y = 0, 0
        if roi is None:
            region = image
        else:
            x0 = max(0, roi.x)
            y0 = max(0, roi.y)
            x1 = min(frame_w, roi.x + roi.width)
            y1 = min(frame_h, roi.y + roi.height)
            if x1 <= x0 or y1 <= y0:
                return []
            region = image[y0:y1, x0:x1]
            offset_x, offset_y = x0, y0

        padded, scale, (pad_x, pad_y) = letterbox(region, self.input_size)
        raw = self._infer(bgr_to_nchw_float32(padded))
        rows = self._rows_from_output(raw)
        candidates = self._collect_candidates(
            rows, scale, pad_x, pad_y, offset_x, offset_y, frame_w, frame_h
        )
        kept = self._grouped_nms(candidates)
        kept.sort(key=lambda item: (-item[1], item[0], item[2].y, item[2].x))
        return [
            Detection(
                label=self.class_names[class_id],
                confidence=confidence,
                box=box,
                source=SOURCE_NAME,
            )
            for class_id, confidence, box in kept
        ]

    def _collect_candidates(
        self,
        rows: np.ndarray,
        scale: float,
        pad_x: int,
        pad_y: int,
        offset_x: int,
        offset_y: int,
        frame_w: int,
        frame_h: int,
    ) -> list[tuple[int, float, Rect]]:
        """按置信度阈值筛选锚点并把框解码回整帧逻辑坐标。"""
        if rows.size == 0:
            return []
        scores = rows[:, 4:]
        class_ids = np.argmax(scores, axis=1)
        confidences = scores[np.arange(rows.shape[0]), class_ids]
        candidates: list[tuple[int, float, Rect]] = []
        for index in np.nonzero(confidences >= self.conf_threshold)[0]:
            cx, cy, width, height = (float(v) for v in rows[index, :4])
            box = _map_box(
                cx,
                cy,
                width,
                height,
                scale,
                pad_x,
                pad_y,
                offset_x,
                offset_y,
                frame_w,
                frame_h,
            )
            if box is None:
                continue
            candidates.append((int(class_ids[index]), float(confidences[index]), box))
        return candidates

    def _grouped_nms(
        self, candidates: list[tuple[int, float, Rect]]
    ) -> list[tuple[int, float, Rect]]:
        """按类别分组的贪心 NMS：每类按置信度降序保留与已选框 IoU 不超阈值的框。"""
        grouped: dict[int, list[tuple[float, Rect]]] = {}
        for class_id, confidence, box in candidates:
            grouped.setdefault(class_id, []).append((confidence, box))
        kept: list[tuple[int, float, Rect]] = []
        for class_id, items in grouped.items():
            items.sort(key=lambda item: item[0], reverse=True)
            selected: list[tuple[float, Rect]] = []
            for confidence, box in items:
                if all(
                    _iou(box, existing) <= self.iou_threshold
                    for _, existing in selected
                ):
                    selected.append((confidence, box))
            kept.extend((class_id, confidence, box) for confidence, box in selected)
        return kept
