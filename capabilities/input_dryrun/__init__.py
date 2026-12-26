"""演练空驱动能力包：公开 DryRunInputPort、annotate_frame 与 write_image_png。"""

from .driver import DryRunInputPort, annotate_frame, write_image_png

__all__ = ["DryRunInputPort", "annotate_frame", "write_image_png"]