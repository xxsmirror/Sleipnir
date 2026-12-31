"""RapidOCR 能力包：懒加载 OCR 引擎与统一结果模型。"""

from .engine import OcrEngine
from .models import OcrLine, OcrUnavailableError

__all__ = ["OcrEngine", "OcrLine", "OcrUnavailableError"]
