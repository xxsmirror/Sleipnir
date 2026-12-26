"""core/viewport.py 单元测试：精确复现 docs/spec.md 第 4 节用例 A。"""

from __future__ import annotations

from typing import Any

import pytest

from contracts import Point, Rect
from core.viewport import Viewport, enable_dpi_awareness


def test_default_viewport_uses_logical_size_as_physical_rect() -> None:
    vp = Viewport()
    assert vp.logical_size == (1280, 720)
    assert vp.physical_rect == Rect(x=0, y=0, width=1280, height=720)


def test_case_a_1_unit_scale_window() -> None:
    vp = Viewport(
        logical_size=(1280, 720),
        physical_rect=Rect(x=320, y=180, width=1280, height=720),
    )
    logical = vp.norm_to_logical(0.5, 0.5)
    assert logical == Point(x=640, y=360)
    physical = vp.logical_to_physical(logical)
    assert physical == Point(x=960, y=540)
    assert vp.physical_to_logical(physical) == Point(x=640, y=360)


def test_case_a_2_scaled_window_1_5x_forward_and_inverse() -> None:
    vp = Viewport(
        logical_size=(1280, 720),
        physical_rect=Rect(x=100, y=50, width=1920, height=1080),
    )
    assert vp.scale_x == pytest.approx(1.5)
    assert vp.scale_y == pytest.approx(1.5)

    physical = vp.logical_to_physical(Point(x=200, y=100))
    assert physical == Point(x=400, y=200)

    logical = vp.physical_to_logical(Point(x=700, y=350))
    assert logical == Point(x=400, y=200)

    # 往返闭合：逻辑 (400, 200) -> 物理 (700, 350)
    assert vp.logical_to_physical(Point(x=400, y=200)) == Point(x=700, y=350)


def test_case_a_3_out_of_range_logical_point() -> None:
    vp = Viewport()
    assert vp.logical_to_physical(Point(x=-10, y=800), clamp=True) == Point(x=0, y=719)
    with pytest.raises(ValueError):
        vp.logical_to_physical(Point(x=-10, y=800), clamp=False)


def test_logical_valid_range_is_inclusive_0_to_size_minus_1() -> None:
    vp = Viewport()
    assert vp.logical_to_physical(Point(x=0, y=0), clamp=False) == Point(x=0, y=0)
    assert vp.logical_to_physical(Point(x=1279, y=719), clamp=False) == Point(x=1279, y=719)
    with pytest.raises(ValueError):
        vp.logical_to_physical(Point(x=1280, y=0), clamp=False)
    with pytest.raises(ValueError):
        vp.logical_to_physical(Point(x=0, y=720), clamp=False)


def test_norm_to_logical_endpoints_and_clamp() -> None:
    vp = Viewport()
    assert vp.norm_to_logical(0.0, 0.0) == Point(x=0, y=0)
    assert vp.norm_to_logical(1.0, 1.0) == Point(x=1279, y=719)
    assert vp.norm_to_logical(0.5, 0.5) == Point(x=640, y=360)
    assert vp.norm_to_logical(-0.5, 1.5, clamp=True) == Point(x=0, y=719)
    with pytest.raises(ValueError):
        vp.norm_to_logical(-0.5, 0.5, clamp=False)
    with pytest.raises(ValueError):
        vp.norm_to_logical(0.5, 1.5, clamp=False)
    with pytest.raises(ValueError):
        vp.norm_to_logical(float("nan"), 0.5)


def test_physical_to_logical_clamps_or_raises() -> None:
    vp = Viewport(
        logical_size=(1280, 720),
        physical_rect=Rect(x=100, y=50, width=1920, height=1080),
    )
    assert vp.physical_to_logical(Point(x=50, y=20), clamp=True) == Point(x=0, y=0)
    with pytest.raises(ValueError):
        vp.physical_to_logical(Point(x=50, y=20), clamp=False)
    assert vp.physical_to_logical(Point(x=99999, y=99999), clamp=True) == Point(
        x=1279, y=719
    )
    with pytest.raises(ValueError):
        vp.physical_to_logical(Point(x=100 + 1920, y=50), clamp=False)
    # 物理客户区右下角像素 (2019, 1129) 对应逻辑右下角 (1279, 719)
    assert vp.physical_to_logical(Point(x=2019, y=1129), clamp=False) == Point(
        x=1279, y=719
    )


@pytest.mark.parametrize(
    "bad_size",
    [(0, 720), (-1280, 720), (1280.0, 720), (True, 720), (1280,), (1280, 720, 1)],
)
def test_invalid_logical_size_raises(bad_size: Any) -> None:
    with pytest.raises(ValueError):
        Viewport(logical_size=bad_size)


@pytest.mark.parametrize(
    "bad_rect",
    [Rect(0, 0, 0, 720), Rect(0, 0, 1280, -1), Rect(0, 0, 1280, 720.0)],
)
def test_invalid_physical_rect_raises(bad_rect: Rect) -> None:
    with pytest.raises(ValueError):
        Viewport(physical_rect=bad_rect)


def test_enable_dpi_awareness_returns_bool() -> None:
    assert isinstance(enable_dpi_awareness(), bool)