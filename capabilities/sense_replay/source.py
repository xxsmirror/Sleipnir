"""离线图片回放帧源与纯色方块检测器（opencv-python + numpy）。"""

from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np

from contracts import Detection, Frame, Rect

_SUPPORTED_SUFFIXES = {".png", ".jpg", ".bmp"}


class ReplayFrameSource:
    """按文件名顺序回放目录内静态图片，实现 FrameSource 协议。"""

    source_name = "sense_replay"

    def __init__(self, image_dir: Path, loop: bool = False) -> None:
        self.image_dir = Path(image_dir)
        if not self.image_dir.is_dir():
            raise FileNotFoundError(f"回放图片目录不存在：{self.image_dir}")
        self.loop = bool(loop)
        self._paths: list[Path] = sorted(
            (
                path
                for path in self.image_dir.iterdir()
                if path.is_file() and path.suffix.lower() in _SUPPORTED_SUFFIXES
            ),
            key=lambda path: path.name,
        )
        if not self._paths:
            raise ValueError(
                f"回放图片目录中没有任何 .png/.jpg/.bmp 图片：{self.image_dir}"
            )
        self._next_index = 0
        self._frame_id = 0
        self._closed = False

    def grab(self) -> Frame:
        """抓取下一条回放帧；不循环且已读完时抛出 StopIteration。"""
        if self._closed:
            raise StopIteration("回放帧源已关闭")
        if self._next_index >= len(self._paths):
            if not self.loop:
                raise StopIteration(
                    f"离线回放已播放完 {len(self._paths)} 帧：{self.image_dir}"
                )
            self._next_index = 0
        path = self._paths[self._next_index]
        self._next_index += 1
        image = self._read_image(path)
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
        """释放回放帧源（本实现无持久文件句柄，重复调用安全）。"""
        self._closed = True

    @staticmethod
    def _read_image(path: Path) -> np.ndarray:
        """用 imdecode 读取图片，规避 Windows 中文路径下 imread 的编码问题。"""
        data = np.frombuffer(path.read_bytes(), dtype=np.uint8)
        image = cv2.imdecode(data, cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"无法解码回放图片（文件损坏或格式不受支持）：{path}")
        return image


def _normalize_bgr(value: tuple[int, int, int], name: str) -> tuple[int, int, int]:
    if not isinstance(value, (tuple, list)) or len(value) != 3:
        raise ValueError(f"{name} 必须是长度为 3 的 BGR 整数序列，实际为 {value!r}")
    channels = tuple(int(channel) for channel in value)
    if any(channel < 0 or channel > 255 for channel in channels):
        raise ValueError(f"{name} 的每个通道必须在 0~255 之间，实际为 {value!r}")
    return (channels[0], channels[1], channels[2])


class ColorBoxDetector:
    """基于 cv2.inRange + 轮廓外接矩形的纯色块检测器，实现 Detector 协议。"""

    source_name = "color_box"

    def __init__(
        self,
        label: str,
        lower_bgr: tuple[int, int, int],
        upper_bgr: tuple[int, int, int],
        min_area: int = 100,
    ) -> None:
        if not isinstance(label, str) or not label.strip():
            raise ValueError(f"label 必须是非空字符串，实际为 {label!r}")
        self.label = label
        self.lower_bgr = _normalize_bgr(lower_bgr, "lower_bgr")
        self.upper_bgr = _normalize_bgr(upper_bgr, "upper_bgr")
        if type(min_area) is not int or min_area < 0:
            raise ValueError(f"min_area 必须是非负整数，实际为 {min_area!r}")
        self.min_area = min_area
        self._lower_array = np.array(self.lower_bgr, dtype=np.uint8)
        self._upper_array = np.array(self.upper_bgr, dtype=np.uint8)

    def detect(self, frame: Frame, roi: Rect | None = None) -> list[Detection]:
        """在整帧或 ROI 内检测目标色块，返回整帧逻辑坐标系下的 Detection 列表。"""
        image = frame.image
        if not isinstance(image, np.ndarray) or image.ndim != 3 or image.shape[2] != 3:
            raise ValueError("ColorBoxDetector 需要 shape=(H, W, 3) 的 BGR ndarray 图像")
        frame_height, frame_width = image.shape[:2]
        offset_x, offset_y = 0, 0
        if roi is None:
            region = image
        else:
            x0 = max(0, roi.x)
            y0 = max(0, roi.y)
            x1 = min(frame_width, roi.x + roi.width)
            y1 = min(frame_height, roi.y + roi.height)
            if x1 <= x0 or y1 <= y0:
                return []
            region = image[y0:y1, x0:x1]
            offset_x, offset_y = x0, y0

        mask = cv2.inRange(region, self._lower_array, self._upper_array)
        found = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        contours = found[0] if len(found) == 2 else found[1]

        detections: list[Detection] = []
        for contour in contours:
            if cv2.contourArea(contour) < self.min_area:
                continue
            x, y, width, height = cv2.boundingRect(contour)
            detections.append(
                Detection(
                    label=self.label,
                    confidence=1.0,
                    box=Rect(
                        x=int(x) + offset_x,
                        y=int(y) + offset_y,
                        width=int(width),
                        height=int(height),
                    ),
                    source=self.source_name,
                )
            )
        detections.sort(
            key=lambda det: (det.box.y, det.box.x, det.box.width, det.box.height)
        )
        return detections