"""真实视觉能力包：公开窗口定位、屏幕截取与模板匹配。"""

from .capture import ScreenFrameSource
from .template import TemplateDetector
from .window import (
    WindowNotFoundError,
    activate_window,
    find_window_client_rect,
    get_foreground_window_client_rect,
)

__all__ = [
    "ScreenFrameSource",
    "TemplateDetector",
    "WindowNotFoundError",
    "activate_window",
    "find_window_client_rect",
    "get_foreground_window_client_rect",
]
