"""Windows 窗口客户区定位（ctypes user32，仅标准库与 core/contracts）。"""

from __future__ import annotations

import ctypes
import sys
from ctypes import wintypes

from contracts import Rect
from core.viewport import enable_dpi_awareness

_TITLE_BUFFER_SIZE = 512


class WindowNotFoundError(RuntimeError):
    """找不到标题匹配的可见且未最小化窗口。"""


def _load_user32() -> ctypes.WinDLL:
    """加载 user32 并声明本模块用到的函数签名。"""
    if sys.platform != "win32":
        raise WindowNotFoundError("find_window_client_rect 仅支持 Windows 平台")
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    user32.EnumWindows.argtypes = [
        ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM),
        wintypes.LPARAM,
    ]
    user32.EnumWindows.restype = wintypes.BOOL
    user32.IsWindowVisible.argtypes = [wintypes.HWND]
    user32.IsWindowVisible.restype = wintypes.BOOL
    user32.IsIconic.argtypes = [wintypes.HWND]
    user32.IsIconic.restype = wintypes.BOOL
    user32.GetWindowTextW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
    user32.GetWindowTextW.restype = ctypes.c_int
    user32.GetClientRect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]
    user32.GetClientRect.restype = wintypes.BOOL
    user32.ClientToScreen.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.POINT)]
    user32.ClientToScreen.restype = wintypes.BOOL
    return user32


def _get_window_text(user32: ctypes.WinDLL, hwnd: int) -> str:
    buffer = ctypes.create_unicode_buffer(_TITLE_BUFFER_SIZE)
    user32.GetWindowTextW(hwnd, buffer, _TITLE_BUFFER_SIZE)
    return buffer.value


def find_window_client_rect(title_keyword: str) -> tuple[str, Rect]:
    """查找标题包含 title_keyword（忽略大小写）的可见且未最小化窗口。

    返回 (完整窗口标题, 物理屏幕坐标系下的纯客户区 Rect)。
    """
    if not isinstance(title_keyword, str) or not title_keyword.strip():
        raise ValueError(f"title_keyword 必须是非空字符串，实际为 {title_keyword!r}")
    enable_dpi_awareness()
    user32 = _load_user32()
    keyword = title_keyword.lower()
    matches: list[tuple[str, Rect]] = []
    minimized_titles: list[str] = []
    callback_type = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

    def _callback(hwnd: int, _lparam: int) -> bool:
        if not user32.IsWindowVisible(hwnd):
            return True
        title = _get_window_text(user32, hwnd)
        if keyword not in title.lower():
            return True
        if user32.IsIconic(hwnd):
            minimized_titles.append(title)
            return True
        client = wintypes.RECT()
        if not user32.GetClientRect(hwnd, ctypes.byref(client)):
            return True
        width = int(client.right - client.left)
        height = int(client.bottom - client.top)
        if width <= 0 or height <= 0:
            return True
        origin = wintypes.POINT(x=0, y=0)
        if not user32.ClientToScreen(hwnd, ctypes.byref(origin)):
            return True
        matches.append(
            (
                title,
                Rect(
                    x=int(origin.x),
                    y=int(origin.y),
                    width=width,
                    height=height,
                ),
            )
        )
        return False  # 找到最顶层匹配窗口即停止枚举

    enum_proc = callback_type(_callback)
    user32.EnumWindows(enum_proc, 0)
    if matches:
        return matches[0]
    if minimized_titles:
        raise WindowNotFoundError(
            f"窗口标题包含 {title_keyword!r}，但目标已最小化：{minimized_titles[0]!r}"
        )
    raise WindowNotFoundError(
        f"未找到标题包含 {title_keyword!r} 的可见且未最小化窗口"
    )
