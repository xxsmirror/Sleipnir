"""Slice 3A 测试：离线采图去重与 YOLO 预标注工具（全离线、零真实截屏与模型）。"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from contracts import Detection, Frame, Rect
from core.safety import SafetyStopError
from tools.dataset.autolabel import detection_to_yolo_line, prelabel_directory
from tools.dataset.collector import collect_frames, frame_diff_score


def _solid(value: int, height: int = 90, width: int = 160) -> np.ndarray:
    return np.full((height, width, 3), value, dtype=np.uint8)


def _write_png(path: Path, image: np.ndarray) -> None:
    ok, encoded = cv2.imencode(".png", image)
    assert ok
    path.write_bytes(encoded.tobytes())


class _FakeFrameSource:
    """按序吐帧的假帧源，记录 close() 是否被调用。"""

    def __init__(self, images: list[np.ndarray]) -> None:
        self._images = list(images)
        self._index = 0
        self.closed = False

    def grab(self) -> Frame:
        if self._index >= len(self._images):
            raise StopIteration("假帧源已播完")
        image = self._images[self._index]
        self._index += 1
        height, width = image.shape[:2]
        return Frame(
            frame_id=self._index,
            timestamp_ms=0,
            width=width,
            height=height,
            image=image,
            source="fake",
        )

    def close(self) -> None:
        self.closed = True


class _FakeSafety:
    """第 limit 次之后调用 check() 即抛 SafetyStopError 的假安全护栏。"""

    def __init__(self, limit: int) -> None:
        self._limit = limit
        self.calls = 0

    def check(self, input_port: object | None = None) -> None:
        self.calls += 1
        if self.calls > self._limit:
            raise SafetyStopError("测试用急停")


class _FakeDetector:
    """按 frame_id 返回预置检测结果的假检测器。"""

    def __init__(self, by_frame_id: dict[int, list[Detection]]) -> None:
        self._by_frame_id = by_frame_id

    def detect(self, frame: Frame, roi: Rect | None = None) -> list[Detection]:
        return list(self._by_frame_id.get(frame.frame_id, []))


def test_frame_diff_score_hand_computed() -> None:
    white = _solid(255)
    black = _solid(0)
    gray = _solid(128)

    # 完全相同的两张图差异为 0.0
    assert frame_diff_score(white, white.copy()) == 0.0
    # 全黑对全白：平均绝对差 255 / 255 = 1.0
    assert frame_diff_score(black, white) == pytest.approx(1.0)
    # 中灰(128)对全黑(0)：灰度 128，平均绝对差 128 / 255
    assert frame_diff_score(gray, black) == pytest.approx(128 / 255.0, abs=1e-6)


def test_collect_frames_dedups_repeated_frames(tmp_path: Path) -> None:
    # 5 帧中第 2 帧与第 1 帧重复、第 4 帧与第 3 帧重复 -> 只落盘 3 张 PNG
    black = _solid(0)
    gray = _solid(128)
    white = _solid(255)
    frames = [black, black.copy(), gray, gray.copy(), white]
    source = _FakeFrameSource(frames)
    sleeps: list[float] = []

    saved = collect_frames(
        source,
        tmp_path / "frames",
        max_frames=200,
        interval_ms=300,
        diff_threshold=0.03,
        safety=None,
        sleeper=sleeps.append,
    )

    assert len(saved) == 3
    assert all(path.is_file() and path.suffix == ".png" for path in saved)
    assert source.closed is True
    # 间隔秒数按毫秒换算传入 sleeper
    assert sleeps and all(value == pytest.approx(0.3) for value in sleeps)


def test_collect_frames_stops_gracefully_on_safety_stop(tmp_path: Path) -> None:
    frames = [_solid(value) for value in (0, 80, 160, 240, 255)]
    source = _FakeFrameSource(frames)
    safety = _FakeSafety(limit=2)

    saved = collect_frames(
        source,
        tmp_path / "frames",
        max_frames=200,
        interval_ms=100,
        diff_threshold=0.03,
        safety=safety,  # type: ignore[arg-type]
        sleeper=lambda _seconds: None,
    )

    # 前两帧保存后第 3 次 check() 触发急停，优雅返回已保存列表
    assert safety.calls == 3
    assert len(saved) == 2
    assert all(path.is_file() for path in saved)
    assert source.closed is True


def test_detection_to_yolo_line_hand_computed() -> None:
    det = Detection(
        label="door",
        confidence=0.85,
        box=Rect(x=128, y=72, width=256, height=144),
        source="test",
    )
    # 手算 1280x720：cx=(128+128)/1280=0.2，cy=(72+72)/720=0.2，w=256/1280=0.2，h=144/720=0.2
    line = detection_to_yolo_line(det, 2, 1280, 720)
    assert line == "2 0.200000 0.200000 0.200000 0.200000"

    # 越界框坐标与宽高必须安全截断在 [0, 1] 内
    overflow = Detection(
        label="door",
        confidence=0.5,
        box=Rect(x=-128, y=720, width=2560, height=1440),
        source="test",
    )
    parts = detection_to_yolo_line(overflow, 0, 1280, 720).split()
    assert parts[0] == "0"
    for token in parts[1:]:
        assert 0.0 <= float(token) <= 1.0


def test_prelabel_directory_generates_labels_and_uncertain(tmp_path: Path) -> None:
    images_dir = tmp_path / "images"
    images_dir.mkdir()
    _write_png(images_dir / "img1.png", _solid(10, height=72, width=128))
    _write_png(images_dir / "img2.png", _solid(120, height=72, width=128))
    _write_png(images_dir / "img3.png", _solid(230, height=72, width=128))

    detector = _FakeDetector(
        {
            1: [
                Detection(
                    label="door",
                    confidence=0.85,
                    box=Rect(x=0, y=0, width=64, height=36),
                    source="fake",
                )
            ],
            2: [
                Detection(
                    label="door",
                    confidence=0.40,
                    box=Rect(x=64, y=36, width=64, height=36),
                    source="fake",
                )
            ],
            3: [],
        }
    )
    output_dir = tmp_path / "prelabel"

    stats = prelabel_directory(
        images_dir,
        output_dir,
        detector,
        ["door", "elite"],
        uncertain_low=0.25,
        uncertain_high=0.55,
    )

    assert stats == {
        "total_images": 3,
        "labeled_images": 2,
        "total_boxes": 2,
        "uncertain_images": 1,
    }

    # classes.txt 每行一个类别名
    assert (output_dir / "classes.txt").read_text(encoding="utf-8") == (
        "door\nelite\n"
    )

    labels_dir = output_dir / "labels"
    assert sorted(path.name for path in labels_dir.iterdir()) == [
        "img1.txt",
        "img2.txt",
    ]
    assert (labels_dir / "img1.txt").read_text(encoding="utf-8") == (
        "0 0.250000 0.250000 0.500000 0.500000\n"
    )
    assert (labels_dir / "img2.txt").read_text(encoding="utf-8") == (
        "0 0.750000 0.750000 0.500000 0.500000\n"
    )

    # uncertain/ 只包含图2 的原图与对应预标注 txt
    uncertain_dir = output_dir / "uncertain"
    assert sorted(path.name for path in uncertain_dir.iterdir()) == [
        "img2.png",
        "img2.txt",
    ]
    assert (uncertain_dir / "img2.png").read_bytes() == (
        images_dir / "img2.png"
    ).read_bytes()
    assert (uncertain_dir / "img2.txt").read_bytes() == (
        labels_dir / "img2.txt"
    ).read_bytes()
