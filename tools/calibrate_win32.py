"""Windows 真实视觉与 DPI 实机校准工具（不随业务交付包导出）。"""

from __future__ import annotations

import argparse
import ctypes
import logging
import sys
import time
from ctypes import wintypes
from pathlib import Path

import cv2
import numpy as np

if __package__ in (None, ""):
    _BOOTSTRAP_ROOT = Path(__file__).resolve().parents[1]
    if str(_BOOTSTRAP_ROOT) not in sys.path:
        sys.path.insert(0, str(_BOOTSTRAP_ROOT))

from capabilities.input_win32 import Win32InputPort
from capabilities.sense_cv import ScreenFrameSource, WindowNotFoundError
from contracts import Point
from core.safety import SafetyGuard, SafetyStopError
from core.viewport import Viewport, enable_dpi_awareness

logger = logging.getLogger("calibrate_win32")

_CAPTURE_PATH = Path("debug") / "calibrate_capture.png"
_LOGICAL_SIZE = (1280, 720)
_MOVE_TARGETS = (Point(x=640, y=360), Point(x=200, y=150))


def _configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )


def _save_png(image: np.ndarray, path: Path) -> None:
    ok, encoded = cv2.imencode(".png", image)
    if not ok:
        raise RuntimeError(f"PNG 编码失败：{path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(encoded.tobytes())


def _get_cursor_pos() -> Point:
    if sys.platform != "win32":
        raise RuntimeError("GetCursorPos 仅支持 Windows 平台")
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    user32.GetCursorPos.argtypes = [ctypes.POINTER(wintypes.POINT)]
    user32.GetCursorPos.restype = wintypes.BOOL
    point = wintypes.POINT()
    if not user32.GetCursorPos(ctypes.byref(point)):
        raise OSError(f"GetCursorPos 失败，系统错误码：{ctypes.get_last_error()}")
    return Point(x=int(point.x), y=int(point.y))


def _run_test_move(source: ScreenFrameSource) -> int:
    """仅移动鼠标到参考点并回读 GetCursorPos 计算像素误差，绝不点击。"""
    viewport = Viewport(
        logical_size=_LOGICAL_SIZE, physical_rect=source.physical_rect
    )
    port = Win32InputPort(viewport=viewport)
    guard = SafetyGuard()
    try:
        for target in _MOVE_TARGETS:
            guard.check(port)
            port.move(target)
            time.sleep(0.05)
            physical_cursor = _get_cursor_pos()
            actual_logical = viewport.physical_to_logical(physical_cursor)
            error_x = actual_logical.x - target.x
            error_y = actual_logical.y - target.y
            print(
                f"移动目标 logical={target} -> 物理光标={physical_cursor} -> "
                f"逆算 logical={actual_logical}，像素误差 dx={error_x}, dy={error_y}"
            )
        guard.check(port)
        return 0
    except SafetyStopError as exc:
        print(f"已触发 F12 急停：{exc}")
        return 2
    finally:
        port.release_all()


def run_calibration(args: argparse.Namespace) -> int:
    """抓取 1 帧并打印校准信息，可选执行安全的鼠标移动校验。"""
    dpi_ok = enable_dpi_awareness()
    source = ScreenFrameSource(
        window_title=args.title,
        logical_size=None,
        backend=args.backend,
    )
    try:
        started = time.perf_counter()
        frame = source.grab()
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        image = frame.image
        all_black = not bool(np.any(image))
        print(f"DPI 感知状态：{'已启用' if dpi_ok else '未启用'}")
        print(
            f"匹配窗口标题：{source.matched_title or '(未指定 --title，截取主屏幕)'}"
        )
        print(f"物理客户区 Rect：{source.physical_rect}")
        print(f"截屏后端：{source.backend}")
        print(f"截屏耗时：{elapsed_ms:.1f} ms")
        print(f"画面尺寸：{frame.width}x{frame.height}")
        print(f"画面是否全黑：{all_black}")
        _save_png(image, _CAPTURE_PATH)
        print(f"截图已保存：{_CAPTURE_PATH}")
        if args.test_move:
            return _run_test_move(source)
        return 0
    finally:
        source.close()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Sleipnir Windows 真实视觉与 DPI 实机校准工具"
    )
    parser.add_argument(
        "--title", default=None, help="目标窗口标题关键词；不传则截取主屏幕"
    )
    parser.add_argument(
        "--backend",
        choices=("dxcam", "mss"),
        default="dxcam",
        help="截屏后端（默认 dxcam）",
    )
    parser.add_argument(
        "--test-move",
        action="store_true",
        help="开启后仅移动鼠标到逻辑中心与左上参考点并打印误差（绝不点击）",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    _configure_logging()
    args = build_parser().parse_args(argv)
    try:
        return run_calibration(args)
    except WindowNotFoundError as exc:
        print(f"窗口未找到：{exc}")
        return 1
    except Exception as exc:  # 校准工具入口统一兜底，打印清晰错误并返回非零
        logger.exception("校准失败：%s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
