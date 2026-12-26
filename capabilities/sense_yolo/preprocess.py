"""YOLO 预处理：letterbox 等比缩放灰边填充与 BGR→NCHW float32 转换。"""

from __future__ import annotations

import cv2
import numpy as np


def _validate_target_size(target_size: tuple[int, int]) -> tuple[int, int]:
    if (
        not isinstance(target_size, (tuple, list))
        or len(target_size) != 2
        or any(type(item) is not int or item <= 0 for item in target_size)
    ):
        raise ValueError(
            f"target_size 必须是两个正整数 (width, height)，实际为 {target_size!r}"
        )
    return (int(target_size[0]), int(target_size[1]))


def _validate_pad_color(pad_color: tuple[int, int, int]) -> tuple[int, int, int]:
    if not isinstance(pad_color, (tuple, list)) or len(pad_color) != 3:
        raise ValueError(f"pad_color 必须是长度为 3 的 BGR 整数序列，实际为 {pad_color!r}")
    channels = tuple(int(item) for item in pad_color)
    if any(channel < 0 or channel > 255 for channel in channels):
        raise ValueError(f"pad_color 的每个通道必须在 0~255 之间，实际为 {pad_color!r}")
    return (channels[0], channels[1], channels[2])


def _require_bgr(image: np.ndarray, name: str) -> np.ndarray:
    if (
        not isinstance(image, np.ndarray)
        or image.ndim != 3
        or image.shape[2] != 3
        or image.size == 0
    ):
        shape = getattr(image, "shape", None)
        raise ValueError(f"{name} 必须是非空的 shape=(H, W, 3) BGR ndarray，实际为 {shape}")
    return image


def letterbox(
    image: np.ndarray,
    target_size: tuple[int, int] = (640, 640),
    pad_color: tuple[int, int, int] = (114, 114, 114),
) -> tuple[np.ndarray, float, tuple[int, int]]:
    """等比缩放并四周灰边填充，返回 (处理后图像, 缩放比例 scale, (pad_x, pad_y))。"""
    target_w, target_h = _validate_target_size(target_size)
    color = _validate_pad_color(pad_color)
    source = _require_bgr(image, "image")
    src_h, src_w = source.shape[:2]
    scale = min(target_w / src_w, target_h / src_h)
    new_w = max(1, int(round(src_w * scale)))
    new_h = max(1, int(round(src_h * scale)))
    if (new_w, new_h) != (src_w, src_h):
        resized = cv2.resize(source, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    else:
        resized = source
    pad_x = (target_w - new_w) // 2
    pad_y = (target_h - new_h) // 2
    canvas = np.full((target_h, target_w, 3), color, dtype=np.uint8)
    canvas[pad_y : pad_y + new_h, pad_x : pad_x + new_w] = resized
    return canvas, float(scale), (int(pad_x), int(pad_y))


def bgr_to_nchw_float32(image: np.ndarray) -> np.ndarray:
    """BGR 转 RGB、归一化到 [0, 1]、HWC 转 (1, 3, H, W) float32。"""
    source = _require_bgr(image, "image")
    rgb = source[:, :, ::-1].astype(np.float32) / np.float32(255.0)
    nchw = np.transpose(rgb, (2, 0, 1))[np.newaxis, :, :, :]
    return np.ascontiguousarray(nchw, dtype=np.float32)
