"""Sleipnir 全局接口契约。

本文件是 AI 了解项目的最小上下文入口：只放跨层共享的数据结构与协议，
严格不超过 150 行，且只允许导入 Python 标准库。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

# ---------------------------------------------------------------------------
# 基础值对象（全部不可变）
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Point:
    """逻辑画布上的整数像素点。"""

    x: int
    y: int


@dataclass(frozen=True)
class Rect:
    """矩形区域：窗口客户区、ROI 或检测框。"""

    x: int
    y: int
    width: int
    height: int


@dataclass(frozen=True)
class Frame:
    """统一图像帧；image 仅作通用占位，契约层不依赖 numpy。"""

    frame_id: int
    timestamp_ms: int
    width: int
    height: int
    image: Any
    source: str


@dataclass(frozen=True)
class Detection:
    """统一感知结果：模板匹配、OCR、YOLO、控件树均归一化为该结构。"""

    label: str
    confidence: float
    box: Rect
    source: str


@dataclass(frozen=True)
class ActionRecord:
    """动作执行记录，供黑匣子落盘审计。"""

    timestamp_ms: int
    action: str
    params: dict[str, Any]
    dry_run: bool


# ---------------------------------------------------------------------------
# 跨层接口协议
# ---------------------------------------------------------------------------


@runtime_checkable
class FrameSource(Protocol):
    """图像帧来源：截屏、离线回放、采集卡等能力包统一实现该协议。"""

    def grab(self) -> Frame:
        """抓取一帧画面。"""
        ...

    def close(self) -> None:
        """释放底层采集资源。"""
        ...


@runtime_checkable
class Detector(Protocol):
    """感知检测器：模板匹配、找色、OCR、YOLO 等统一实现该协议。"""

    def detect(self, frame: Frame, roi: Rect | None = None) -> list[Detection]:
        """在整帧或指定 ROI 内检测目标。"""
        ...


@runtime_checkable
class InputPort(Protocol):
    """输入端口：真实键鼠、ADB 触控、演练空驱动等统一实现该协议。"""

    def move(self, p: Point) -> None:
        """移动指针到逻辑画布像素点 p。"""
        ...

    def click(self, p: Point, button: str = "left") -> None:
        """在逻辑画布像素点 p 执行点击。"""
        ...

    def swipe(self, start: Point, end: Point, duration_ms: int = 200) -> None:
        """从 start 滑动到 end，持续 duration_ms 毫秒。"""
        ...

    def key_press(self, key: str, hold_ms: int = 50) -> None:
        """按下按键 key 并保持 hold_ms 毫秒后释放。"""
        ...

    def release_all(self) -> None:
        """释放所有仍处于按下状态的按键与鼠标按钮。"""
        ...