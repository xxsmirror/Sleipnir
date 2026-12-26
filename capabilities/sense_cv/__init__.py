"""真实视觉能力包：公开窗口定位、屏幕截取与模板匹配。"""

from .capture import ScreenFrameSource
from .template import TemplateDetector
from .window import WindowNotFoundError, find_window_client_rect

__all__ = [
    "ScreenFrameSource",
    "TemplateDetector",
    "WindowNotFoundError",
    "find_window_client_rect",
]
