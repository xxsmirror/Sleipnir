"""Windows 真实键鼠输入能力包：公开 Win32InputPort、InputEvent 与剪贴板读写。"""

from .clipboard import (
    get_clipboard_text,
    set_clipboard_text,
    wait_clipboard_change,
)
from .driver import InputEvent, Win32InputPort, default_sender

__all__ = [
    "InputEvent",
    "Win32InputPort",
    "default_sender",
    "get_clipboard_text",
    "set_clipboard_text",
    "wait_clipboard_change",
]
