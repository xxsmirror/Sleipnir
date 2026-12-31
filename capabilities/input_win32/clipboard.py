"""Windows Unicode 剪贴板读写（纯标准库 ctypes，64 位安全）。"""

from __future__ import annotations

import ctypes
import logging
import sys
import time
from ctypes import wintypes

from core.safety import SafetyGuard

logger = logging.getLogger(__name__)

CF_UNICODETEXT = 13
GMEM_MOVEABLE = 0x0002

_user32: ctypes.WinDLL | None = None
_kernel32: ctypes.WinDLL | None = None


def _load_libraries() -> tuple[ctypes.WinDLL, ctypes.WinDLL]:
    """懒加载 user32/kernel32，并显式声明 64 位安全的函数签名。"""
    global _user32, _kernel32
    if _user32 is not None and _kernel32 is not None:
        return _user32, _kernel32
    if sys.platform != "win32":
        raise RuntimeError("剪贴板能力仅支持 Windows 平台")
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    user32.OpenClipboard.argtypes = [wintypes.HWND]
    user32.OpenClipboard.restype = wintypes.BOOL
    user32.CloseClipboard.argtypes = []
    user32.CloseClipboard.restype = wintypes.BOOL
    user32.EmptyClipboard.argtypes = []
    user32.EmptyClipboard.restype = wintypes.BOOL
    user32.GetClipboardData.argtypes = [wintypes.UINT]
    user32.GetClipboardData.restype = wintypes.HANDLE
    user32.SetClipboardData.argtypes = [wintypes.UINT, wintypes.HANDLE]
    user32.SetClipboardData.restype = wintypes.HANDLE
    user32.IsClipboardFormatAvailable.argtypes = [wintypes.UINT]
    user32.IsClipboardFormatAvailable.restype = wintypes.BOOL
    kernel32.GlobalAlloc.argtypes = [wintypes.UINT, ctypes.c_size_t]
    kernel32.GlobalAlloc.restype = wintypes.HANDLE
    kernel32.GlobalLock.argtypes = [wintypes.HANDLE]
    kernel32.GlobalLock.restype = ctypes.c_void_p
    kernel32.GlobalUnlock.argtypes = [wintypes.HANDLE]
    kernel32.GlobalUnlock.restype = wintypes.BOOL
    kernel32.GlobalFree.argtypes = [wintypes.HANDLE]
    kernel32.GlobalFree.restype = wintypes.HANDLE
    _user32, _kernel32 = user32, kernel32
    return user32, kernel32


def encode_unicode_text(text: str) -> bytes:
    """编码为 CF_UNICODETEXT 所需的 UTF-16LE 字节串（含空终止符）。"""
    return (text + "\0").encode("utf-16-le")


def _read_clipboard_text_once() -> str:
    user32, kernel32 = _load_libraries()
    if not user32.OpenClipboard(None):
        raise OSError("OpenClipboard 失败：剪贴板被其他进程占用")
    try:
        if not user32.IsClipboardFormatAvailable(CF_UNICODETEXT):
            return ""
        handle = user32.GetClipboardData(CF_UNICODETEXT)
        if not handle:
            return ""
        pointer = kernel32.GlobalLock(handle)
        if not pointer:
            raise OSError("GlobalLock 失败：无法读取剪贴板内存")
        try:
            return ctypes.wstring_at(pointer)
        finally:
            kernel32.GlobalUnlock(handle)
    finally:
        user32.CloseClipboard()


def _write_clipboard_text_once(text: str) -> None:
    user32, kernel32 = _load_libraries()
    payload = encode_unicode_text(text)
    handle = kernel32.GlobalAlloc(GMEM_MOVEABLE, len(payload))
    if not handle:
        raise OSError("GlobalAlloc 失败：无法分配剪贴板内存")
    pointer = kernel32.GlobalLock(handle)
    if not pointer:
        kernel32.GlobalFree(handle)
        raise OSError("GlobalLock 失败：无法写入剪贴板内存")
    try:
        ctypes.memmove(pointer, payload, len(payload))
    finally:
        kernel32.GlobalUnlock(handle)
    if not user32.OpenClipboard(None):
        kernel32.GlobalFree(handle)
        raise OSError("OpenClipboard 失败：剪贴板被其他进程占用")
    try:
        if not user32.EmptyClipboard():
            kernel32.GlobalFree(handle)
            raise OSError("EmptyClipboard 失败")
        if not user32.SetClipboardData(CF_UNICODETEXT, handle):
            kernel32.GlobalFree(handle)
            raise OSError("SetClipboardData 失败")
    finally:
        user32.CloseClipboard()


def _validate_retry_args(retries: int, retry_delay_sec: float) -> int:
    if type(retries) is not int or retries < 1:
        raise ValueError(f"retries 必须是正整数，实际为 {retries!r}")
    if retry_delay_sec < 0:
        raise ValueError(f"retry_delay_sec 不能为负数，实际为 {retry_delay_sec!r}")
    return retries


def get_clipboard_text(retries: int = 5, retry_delay_sec: float = 0.05) -> str:
    """读取剪贴板 Unicode 文本；无文本格式返回空串，占锁时自动重试。"""
    attempts = _validate_retry_args(retries, retry_delay_sec)
    last_error: Exception | None = None
    for attempt in range(attempts):
        try:
            return _read_clipboard_text_once()
        except OSError as exc:
            last_error = exc
            if attempt + 1 < attempts:
                time.sleep(retry_delay_sec)
    raise OSError(f"读取剪贴板失败（已重试 {attempts} 次）：{last_error}") from last_error


def set_clipboard_text(
    text: str, retries: int = 5, retry_delay_sec: float = 0.05
) -> None:
    """写入剪贴板 Unicode 文本；占锁时自动重试。"""
    if not isinstance(text, str):
        raise TypeError(f"text 必须是 str，实际为 {type(text).__name__}")
    attempts = _validate_retry_args(retries, retry_delay_sec)
    last_error: Exception | None = None
    for attempt in range(attempts):
        try:
            _write_clipboard_text_once(text)
            return
        except OSError as exc:
            last_error = exc
            if attempt + 1 < attempts:
                time.sleep(retry_delay_sec)
    raise OSError(f"写入剪贴板失败（已重试 {attempts} 次）：{last_error}") from last_error


def wait_clipboard_change(
    previous_text: str,
    timeout_sec: float = 3.0,
    poll_interval_sec: float = 0.1,
    safety: SafetyGuard | None = None,
) -> str | None:
    """轮询等待剪贴板变为新的非空文本；超时返回 None，急停立即抛出。"""
    if timeout_sec < 0:
        raise ValueError(f"timeout_sec 不能为负数，实际为 {timeout_sec!r}")
    if poll_interval_sec <= 0:
        raise ValueError(f"poll_interval_sec 必须大于 0，实际为 {poll_interval_sec!r}")
    deadline = time.monotonic() + float(timeout_sec)
    while True:
        if safety is not None:
            safety.check()
        try:
            current = get_clipboard_text()
        except OSError as exc:
            logger.debug("轮询剪贴板暂时失败：%s", exc)
            current = ""
        if current and current != previous_text:
            return current
        if time.monotonic() >= deadline:
            return None
        time.sleep(poll_interval_sec)
