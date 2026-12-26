"""《火炬之光2》纯感知算法：红血球血量估计与小地图分析（零输入操作）。"""

from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np

from contracts import Frame, Point, Rect

_HP_STRIP_WIDTH = 5
_BLOCKED_SECTOR_PENALTY = 10.0


def _validate_bgr(image: Any, name: str) -> np.ndarray:
    if not isinstance(image, np.ndarray) or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"{name} 需要 shape=(H, W, 3) 的 BGR ndarray")
    return image


def _even_dft_size(length: int) -> int:
    """取不小于 length 的偶数最优 DFT 尺寸，避免 OpenCV 奇数填充产生 0.5 像素偏差。"""
    size = cv2.getOptimalDFTSize(length)
    while size % 2 == 1 or cv2.getOptimalDFTSize(size) != size:
        size += 1
    return size


def _int_pair(value: Any, name: str) -> tuple[int, int]:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(f"config 字段 {name} 必须是长度为 2 的整数列表，实际为 {value!r}")
    if any(type(item) is not int for item in value):
        raise ValueError(f"config 字段 {name} 的两个元素必须是整数，实际为 {value!r}")
    return int(value[0]), int(value[1])


def estimate_hp_ratio(
    frame: Frame,
    orb_roi: Rect,
    *,
    hue_low: int = 12,
    hue_high: int = 168,
    min_saturation: int = 120,
    min_value: int = 80,
) -> float:
    """在红血球 ROI 中轴竖条上统计高饱和红色像素的垂直覆盖率，返回 [0.0, 1.0]。"""
    image = _validate_bgr(frame.image, "estimate_hp_ratio")
    x0, y0 = max(0, orb_roi.x), max(0, orb_roi.y)
    x1 = min(image.shape[1], orb_roi.x + orb_roi.width)
    y1 = min(image.shape[0], orb_roi.y + orb_roi.height)
    if x1 <= x0 or y1 <= y0:
        return 0.0
    orb = image[y0:y1, x0:x1]
    height, width = orb.shape[:2]
    strip_width = min(_HP_STRIP_WIDTH, width)
    strip_x = max(0, (width - strip_width) // 2)
    strip = orb[:, strip_x : strip_x + strip_width]
    hsv = cv2.cvtColor(strip, cv2.COLOR_BGR2HSV)
    hue = hsv[:, :, 0]
    red_mask = (
        ((hue <= hue_low) | (hue >= hue_high))
        & (hsv[:, :, 1] >= min_saturation)
        & (hsv[:, :, 2] >= min_value)
    )
    red_rows = int(np.count_nonzero(red_mask.any(axis=1)))
    return float(red_rows) / float(height) if height > 0 else 0.0


class MinimapAnalyzer:
    """小地图环形区域裁剪、位移测量、扇区打分与目标点选择。"""

    def __init__(self, cfg: dict[str, Any]) -> None:
        self.center = _int_pair(cfg["minimap_center"], "minimap_center")
        self.inner_radius = int(cfg["minimap_inner_radius"])
        self.player_mask_radius = int(cfg["minimap_player_mask_radius"])
        self.ring_margin = int(cfg["minimap_ring_margin"])
        self.sector_count = int(cfg["sector_count"])
        origin = _int_pair(cfg["move_origin"], "move_origin")
        self.move_origin = Point(x=origin[0], y=origin[1])
        self.move_click_radius = int(cfg["move_click_radius"])
        self.heading_bonus = float(cfg["heading_inertia_bonus"])
        self.floor_min_value = int(cfg["minimap_floor_min_value"])
        self.floor_max_saturation = int(cfg["minimap_floor_max_saturation"])
        positive = (self.inner_radius, self.sector_count, self.move_click_radius)
        non_negative = (self.player_mask_radius, self.ring_margin)
        if any(value <= 0 for value in positive) or any(value < 0 for value in non_negative):
            raise ValueError("config 中半径/扇区数/点击半径须为正整数，掩膜半径与环形边距须为非负整数")

        self.side = self.inner_radius * 2
        ys, xs = np.indices((self.side, self.side), dtype=np.float32)
        dx = xs - float(self.inner_radius)
        dy = ys - float(self.inner_radius)
        radius = np.sqrt(dx * dx + dy * dy)
        outer = float(self.inner_radius - self.ring_margin)
        self._valid_mask = (radius <= outer) & (radius >= float(self.player_mask_radius))
        angle = np.arctan2(dy, dx)
        angle = np.where(angle < 0.0, angle + 2.0 * math.pi, angle)
        sector_width = 2.0 * math.pi / self.sector_count
        sectors = np.floor(angle / sector_width).astype(np.int32) % self.sector_count
        self._sector_masks = [
            self._valid_mask & (sectors == index) for index in range(self.sector_count)
        ]
        self._sector_totals = [int(np.count_nonzero(mask)) for mask in self._sector_masks]

    def crop_minimap(self, frame: Frame) -> np.ndarray:
        """按配置裁出小地图正方形区域并应用环形掩膜（去外框圆环与中心角色图标）。"""
        image = _validate_bgr(frame.image, "crop_minimap")
        cx, cy = self.center
        x0 = cx - self.inner_radius
        y0 = cy - self.inner_radius
        x1 = x0 + self.side
        y1 = y0 + self.side
        if x0 < 0 or y0 < 0 or x1 > image.shape[1] or y1 > image.shape[0]:
            raise ValueError(f"小地图区域 ({x0},{y0})-({x1},{y1}) 超出画面 {image.shape[1]}x{image.shape[0]}")
        crop = image[y0:y1, x0:x1]
        masked = np.zeros((self.side, self.side, 3), dtype=np.uint8)
        masked[self._valid_mask] = crop[self._valid_mask]
        return masked

    def measure_shift(self, prev_mm: np.ndarray, curr_mm: np.ndarray) -> float:
        """相位相关测量两帧小地图的欧氏位移像素距离。"""
        prev = _validate_bgr(prev_mm, "measure_shift.prev_mm")
        curr = _validate_bgr(curr_mm, "measure_shift.curr_mm")
        if prev.shape[:2] != curr.shape[:2]:
            raise ValueError(f"小地图尺寸不一致：{prev.shape[:2]} vs {curr.shape[:2]}")
        prev_gray = self._windowed_gray(prev)
        curr_gray = self._windowed_gray(curr)
        if not np.any(prev_gray) or not np.any(curr_gray):
            return 0.0
        (dx, dy), _response = cv2.phaseCorrelate(prev_gray, curr_gray)
        if not (math.isfinite(dx) and math.isfinite(dy)):
            return 0.0
        return float(math.hypot(float(dx), float(dy)))

    @staticmethod
    def _windowed_gray(mm: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(mm, cv2.COLOR_BGR2GRAY).astype(np.float32)
        height, width = gray.shape[:2]
        window = cv2.createHanningWindow((width, height), cv2.CV_32F)
        windowed = gray * window
        pad_h = _even_dft_size(height) - height
        pad_w = _even_dft_size(width) - width
        if pad_h or pad_w:
            windowed = np.pad(windowed, ((0, pad_h), (0, pad_w)))
        return np.ascontiguousarray(windowed, dtype=np.float32)

    def score_sectors(self, mm_bgr: np.ndarray) -> list[float]:
        """按扇区统计已探索可通行地板像素占比，返回长度 sector_count 的 [0,1] 分数。"""
        mm = _validate_bgr(mm_bgr, "score_sectors")
        if mm.shape[:2] != (self.side, self.side):
            raise ValueError(
                f"score_sectors 需要 {self.side}x{self.side} 小地图，实际为 {mm.shape[:2]}"
            )
        hsv = cv2.cvtColor(mm, cv2.COLOR_BGR2HSV)
        floor_mask = (
            self._valid_mask
            & (hsv[:, :, 2] >= self.floor_min_value)
            & (hsv[:, :, 1] <= self.floor_max_saturation)
        )
        scores: list[float] = []
        for index in range(self.sector_count):
            total = self._sector_totals[index]
            if total <= 0:
                scores.append(0.0)
                continue
            hit = int(np.count_nonzero(floor_mask & self._sector_masks[index]))
            scores.append(min(1.0, hit / total))
        return scores

    def pick_move_target(
        self,
        mm_bgr: np.ndarray,
        last_sector: int | None,
        blocked_sectors: dict[int, int],
    ) -> tuple[int, Point, list[float]]:
        """综合地板得分、航向惯性与阻塞惩罚选扇区，并映射为逻辑画布目标点。"""
        scores = self.score_sectors(mm_bgr)
        count = self.sector_count
        adjusted: list[float] = []
        for index, base in enumerate(scores):
            value = base
            if last_sector is not None:
                diff = (index - last_sector) % count
                if diff == 0:
                    value += self.heading_bonus
                elif diff in (1, count - 1):
                    value += self.heading_bonus / 2.0
            if blocked_sectors.get(index, 0) > 0:
                value -= _BLOCKED_SECTOR_PENALTY
            adjusted.append(value)
        best = max(range(count), key=lambda index: adjusted[index])
        angle = (best + 0.5) * (2.0 * math.pi / count)
        target = Point(
            x=int(round(self.move_origin.x + self.move_click_radius * math.cos(angle))),
            y=int(round(self.move_origin.y + self.move_click_radius * math.sin(angle))),
        )
        return best, target, scores
