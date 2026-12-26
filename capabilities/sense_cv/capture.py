"""Windows 真实屏幕截取（dxcam 主后端 + mss 安全回退）。"""

from __future__ import annotations

import ctypes
import logging
import sys
import time
from collections.abc import Callable
from typing import Any

import cv2
import numpy as np

from contracts import Frame, Rect
from core.viewport import enable_dpi_awareness

from .window import find_window_client_rect

logger = logging.getLogger(__name__)

_SM_CXSCREEN = 0
_SM_CYSCREEN = 1
_Grabber = Callable[[Rect], Any]


def _primary_screen_rect() -> Rect:
    """读取主屏幕物理像素范围（需先调用 enable_dpi_awareness）。"""
    if sys.platform != "win32":
        raise RuntimeError(
            "未指定 window_title 或 region 时，仅支持在 Windows 上截取主屏幕"
        )
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    width = int(user32.GetSystemMetrics(_SM_CXSCREEN))
    height = int(user32.GetSystemMetrics(_SM_CYSCREEN))
    if width <= 0 or height <= 0:
        raise RuntimeError(f"读取主屏幕尺寸失败：{width}x{height}")
    return Rect(x=0, y=0, width=width, height=height)


def _to_bgr(raw: Any) -> np.ndarray:
    """把截屏回调返回值规范化为连续 BGR uint8 ndarray。"""
    if raw is None:
        raise ValueError("截屏回调返回了 None")
    arr = np.asarray(raw)
    if arr.size == 0:
        raise ValueError("截屏回调返回了空图像")
    if arr.ndim == 2:
        arr = cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
    elif arr.ndim == 3 and arr.shape[2] == 4:
        arr = arr[:, :, :3]
    elif arr.ndim == 3 and arr.shape[2] == 1:
        arr = cv2.cvtColor(arr[:, :, 0], cv2.COLOR_GRAY2BGR)
    elif not (arr.ndim == 3 and arr.shape[2] == 3):
        raise ValueError(f"不支持的截屏图像形状：{arr.shape}")
    return np.ascontiguousarray(arr, dtype=np.uint8)


class ScreenFrameSource:
    """真实屏幕帧源：优先 dxcam，静态帧复用缓存，失败自动回退 mss。"""

    source_name = "sense_cv"

    def __init__(
        self,
        window_title: str | None = None,
        region: Rect | None = None,
        logical_size: tuple[int, int] | None = (1280, 720),
        backend: str = "dxcam",
        grabber: _Grabber | None = None,
        fallback_grabber: _Grabber | None = None,
    ) -> None:
        enable_dpi_awareness()
        if backend not in ("dxcam", "mss"):
            raise ValueError(f"backend 只支持 'dxcam' 或 'mss'，实际为 {backend!r}")
        if logical_size is not None:
            if (
                not isinstance(logical_size, (tuple, list))
                or len(logical_size) != 2
                or any(type(value) is not int or value <= 0 for value in logical_size)
            ):
                raise ValueError(
                    "logical_size 必须是正整数二元组或 None，"
                    f"实际为 {logical_size!r}"
                )
            logical_size = (int(logical_size[0]), int(logical_size[1]))
        self.logical_size = logical_size
        self.backend = backend
        self.matched_title: str | None = None
        if region is not None:
            self._physical_rect = self._validate_region(region)
        elif window_title is not None:
            title, rect = find_window_client_rect(window_title)
            self.matched_title = title
            self._physical_rect = rect
        else:
            self._physical_rect = _primary_screen_rect()

        self._fallback_grabber = fallback_grabber
        self._dxcam: Any = None
        self._mss: Any = None
        self._last_frame: np.ndarray | None = None
        self._frame_id = 0
        self._closed = False

        if grabber is not None:
            self._grabber: _Grabber | None = grabber
        elif backend == "dxcam":
            try:
                self._grabber = self._create_dxcam_grabber()
            except Exception as exc:  # dxcam 初始化失败必须安全降级到 mss
                logger.warning("dxcam 初始化失败（%s），自动回退 mss 抓屏", exc)
                self.backend = "mss"
                self._grabber = self._create_mss_grabber()
        else:
            self._grabber = self._create_mss_grabber()

    @property
    def physical_rect(self) -> Rect:
        """物理屏幕坐标系下的截屏区域（供外部构造 Viewport）。"""
        return self._physical_rect

    @staticmethod
    def _validate_region(region: Rect) -> Rect:
        if not isinstance(region, Rect):
            raise TypeError(f"region 必须是 Rect，实际为 {type(region).__name__}")
        if region.width <= 0 or region.height <= 0:
            raise ValueError(
                f"region 宽高必须为正整数，实际为 {region.width}x{region.height}"
            )
        return region

    def _create_dxcam_grabber(self) -> _Grabber:
        import dxcam

        camera = dxcam.create(output_color="BGR")
        if camera is None:
            raise RuntimeError("dxcam.create(output_color='BGR') 返回 None")
        self._dxcam = camera

        def _grab(rect: Rect) -> Any:
            return camera.grab(
                region=(rect.x, rect.y, rect.x + rect.width, rect.y + rect.height)
            )

        return _grab

    def _create_mss_grabber(self) -> _Grabber:
        import mss as mss_module

        factory = getattr(mss_module, "MSS", None) or mss_module.mss
        screen = factory()
        self._mss = screen

        def _grab(rect: Rect) -> np.ndarray:
            shot = screen.grab(
                {
                    "left": rect.x,
                    "top": rect.y,
                    "width": rect.width,
                    "height": rect.height,
                }
            )
            return np.ascontiguousarray(np.asarray(shot, dtype=np.uint8)[:, :, :3])

        return _grab

    def _fallback_capture(self, rect: Rect) -> np.ndarray:
        if self._fallback_grabber is None:
            self._fallback_grabber = self._create_mss_grabber()
        raw = self._fallback_grabber(rect)
        if raw is None:
            raise RuntimeError("截屏失败：主后端与 mss 回退均未返回有效帧")
        return _to_bgr(raw)

    def _capture(self) -> np.ndarray:
        rect = self._physical_rect
        raw: Any = None
        try:
            if self._grabber is not None:
                raw = self._grabber(rect)
        except Exception as exc:  # 主后端异常同样走安全回退
            logger.warning("主截屏后端 %s 抓帧失败（%s），尝试回退", self.backend, exc)
            raw = None
        if raw is not None:
            image = _to_bgr(raw)
            self._last_frame = image
            return image
        if self._last_frame is not None:
            return self._last_frame
        logger.warning(
            "主截屏后端 %s 无新帧且无缓存，自动回退 mss 抓取", self.backend
        )
        image = self._fallback_capture(rect)
        self._last_frame = image
        return image

    def grab(self) -> Frame:
        """抓取一帧 BGR 图像；必要时按 logical_size 缩放。"""
        if self._closed:
            raise RuntimeError("ScreenFrameSource 已关闭，无法继续抓帧")
        image = self._capture()
        if self.logical_size is not None and (
            image.shape[1],
            image.shape[0],
        ) != self.logical_size:
            image = cv2.resize(
                image, self.logical_size, interpolation=cv2.INTER_LINEAR
            )
        self._frame_id += 1
        height, width = image.shape[:2]
        return Frame(
            frame_id=self._frame_id,
            timestamp_ms=int(time.time() * 1000),
            width=int(width),
            height=int(height),
            image=image,
            source=self.source_name,
        )

    def close(self) -> None:
        """释放 dxcam / mss 资源，重复调用安全。"""
        if self._closed:
            return
        self._closed = True
        if self._dxcam is not None:
            try:
                self._dxcam.release()
            except Exception as exc:
                logger.warning("释放 dxcam 失败：%s", exc)
            self._dxcam = None
        if self._mss is not None:
            try:
                self._mss.close()
            except Exception as exc:
                logger.warning("释放 mss 失败：%s", exc)
            self._mss = None
