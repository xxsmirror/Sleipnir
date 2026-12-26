"""逻辑画布与物理屏幕坐标换算 + Windows DPI 感知（仅标准库与 contracts）。"""

from __future__ import annotations

import ctypes
import math
import sys

from contracts import Point, Rect

_DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2 = -4


def enable_dpi_awareness() -> bool:
    """在 Windows 上依次尝试启用 Per-Monitor V2、System DPI 感知。

    非 Windows 平台或全部尝试失败时安全返回 False；不会在模块导入时自动调用。
    """
    if sys.platform != "win32":
        return False
    try:
        user32 = ctypes.windll.user32
    except (AttributeError, OSError):
        return False
    set_context = getattr(user32, "SetProcessDpiAwarenessContext", None)
    if set_context is not None:
        try:
            set_context.argtypes = [ctypes.c_void_p]
            set_context.restype = ctypes.c_int
            context = ctypes.c_void_p(_DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2)
            if set_context(context):
                return True
        except (AttributeError, OSError, ctypes.ArgumentError, OverflowError):
            pass
    try:
        if ctypes.windll.shcore.SetProcessDpiAwareness(2) == 0:
            return True
    except (AttributeError, OSError):
        pass
    try:
        if user32.SetProcessDPIAware():
            return True
    except (AttributeError, OSError):
        pass
    return False


def _is_exact_int(value: object) -> bool:
    return type(value) is int


class Viewport:
    """逻辑画布坐标 <-> 物理屏幕客户区像素坐标 的双向换算器。"""

    def __init__(
        self,
        logical_size: tuple[int, int] = (1280, 720),
        physical_rect: Rect | None = None,
    ) -> None:
        if not isinstance(logical_size, (tuple, list)) or len(logical_size) != 2:
            raise ValueError(
                f"logical_size 必须是 (width, height) 二元组，实际为 {logical_size!r}"
            )
        lw, lh = logical_size
        if not (_is_exact_int(lw) and _is_exact_int(lh)) or lw <= 0 or lh <= 0:
            raise ValueError(
                f"logical_size 的宽高必须是正整数，实际为 {logical_size!r}"
            )
        if physical_rect is None:
            physical_rect = Rect(x=0, y=0, width=lw, height=lh)
        if not isinstance(physical_rect, Rect):
            raise TypeError(
                f"physical_rect 必须是 Rect，实际为 {type(physical_rect).__name__}"
            )
        for field_name in ("x", "y", "width", "height"):
            value = getattr(physical_rect, field_name)
            if not _is_exact_int(value):
                raise ValueError(
                    f"physical_rect.{field_name} 必须是整数，实际为 {value!r}"
                )
        if physical_rect.width <= 0 or physical_rect.height <= 0:
            raise ValueError(
                "physical_rect 的宽高必须是正整数，"
                f"实际为 {physical_rect.width}x{physical_rect.height}"
            )
        self.logical_size: tuple[int, int] = (lw, lh)
        self.physical_rect: Rect = physical_rect

    @property
    def scale_x(self) -> float:
        return self.physical_rect.width / self.logical_size[0]

    @property
    def scale_y(self) -> float:
        return self.physical_rect.height / self.logical_size[1]

    def norm_to_logical(self, nx: float, ny: float, clamp: bool = True) -> Point:
        """归一化坐标 [0.0, 1.0] -> 逻辑像素点（含两端点）。"""
        if not (math.isfinite(nx) and math.isfinite(ny)):
            raise ValueError(f"归一化坐标必须是有限数值，实际为 ({nx!r}, {ny!r})")
        if clamp:
            nx = min(max(nx, 0.0), 1.0)
            ny = min(max(ny, 0.0), 1.0)
        elif not (0.0 <= nx <= 1.0 and 0.0 <= ny <= 1.0):
            raise ValueError(
                f"归一化坐标越界（严格模式）：({nx}, {ny}) 不在 [0.0, 1.0] 内"
            )
        lw, lh = self.logical_size
        return Point(x=int(round(nx * (lw - 1))), y=int(round(ny * (lh - 1))))

    def logical_to_physical(self, p: Point, clamp: bool = True) -> Point:
        """逻辑像素点 -> 物理屏幕像素点。"""
        lw, lh = self.logical_size
        rect = self.physical_rect
        if clamp:
            lx = min(max(p.x, 0), lw - 1)
            ly = min(max(p.y, 0), lh - 1)
        else:
            if not (0 <= p.x < lw and 0 <= p.y < lh):
                raise ValueError(
                    f"逻辑点 ({p.x}, {p.y}) 越界："
                    f"有效范围 x∈[0, {lw - 1}], y∈[0, {lh - 1}]"
                )
            lx, ly = p.x, p.y
        px = rect.x + int(round(lx * self.scale_x))
        py = rect.y + int(round(ly * self.scale_y))
        px = min(max(px, rect.x), rect.x + rect.width - 1)
        py = min(max(py, rect.y), rect.y + rect.height - 1)
        return Point(x=px, y=py)

    def physical_to_logical(self, p: Point, clamp: bool = True) -> Point:
        """物理屏幕像素点 -> 逻辑像素点。"""
        lw, lh = self.logical_size
        rect = self.physical_rect
        min_x, max_x = rect.x, rect.x + rect.width - 1
        min_y, max_y = rect.y, rect.y + rect.height - 1
        if clamp:
            px = min(max(p.x, min_x), max_x)
            py = min(max(p.y, min_y), max_y)
        else:
            if not (min_x <= p.x <= max_x and min_y <= p.y <= max_y):
                raise ValueError(
                    f"物理点 ({p.x}, {p.y}) 越界：有效范围 "
                    f"x∈[{min_x}, {max_x}], y∈[{min_y}, {max_y}]"
                )
            px, py = p.x, p.y
        lx = int(round((px - rect.x) / self.scale_x))
        ly = int(round((py - rect.y) / self.scale_y))
        if clamp:
            lx = min(max(lx, 0), lw - 1)
            ly = min(max(ly, 0), lh - 1)
        elif not (0 <= lx < lw and 0 <= ly < lh):
            raise ValueError(f"换算后的逻辑点 ({lx}, {ly}) 越界")
        return Point(x=lx, y=ly)