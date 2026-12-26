"""Slice 2A 测试：sense_cv 模板匹配与屏幕帧源（全离线、零真实截屏）。"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from capabilities.sense_cv import (
    ScreenFrameSource,
    TemplateDetector,
    WindowNotFoundError,
    find_window_client_rect,
)
from contracts import Detector, Frame, FrameSource, Rect

_W, _H = 1280, 720
_TPL_W, _TPL_H = 52, 36
_BG = (40, 40, 40)


def _make_canvas_and_template() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(20261226)
    template = rng.integers(0, 256, size=(_TPL_H, _TPL_W, 3), dtype=np.uint8)
    canvas = np.full((_H, _W, 3), _BG, dtype=np.uint8)
    return canvas, template


def _paste(canvas: np.ndarray, template: np.ndarray, x: int, y: int) -> None:
    h, w = template.shape[:2]
    canvas[y : y + h, x : x + w] = template


def _frame(image: np.ndarray) -> Frame:
    h, w = image.shape[:2]
    return Frame(
        frame_id=1,
        timestamp_ms=0,
        width=w,
        height=h,
        image=image,
        source="test",
    )


def test_template_detector_single_hit() -> None:
    canvas, template = _make_canvas_and_template()
    x, y = 300, 200
    _paste(canvas, template, x, y)
    detector = TemplateDetector(label="chest", template_image=template)
    assert isinstance(detector, Detector)

    detections = detector.detect(_frame(canvas))
    assert len(detections) == 1
    det = detections[0]
    assert det.label == "chest"
    assert det.source == "template"
    assert det.confidence >= 0.85
    assert det.box == Rect(x=x, y=y, width=_TPL_W, height=_TPL_H)


def test_template_detector_multi_target_nms_dedup() -> None:
    canvas, template = _make_canvas_and_template()
    positions = [(100, 80), (700, 420)]
    for x, y in positions:
        _paste(canvas, template, x, y)
    detector = TemplateDetector(
        label="chest", template_image=template, threshold=0.85, max_results=5
    )

    detections = detector.detect(_frame(canvas))
    assert len(detections) == 2
    assert all(det.confidence >= 0.85 for det in detections)
    assert detections[0].confidence >= detections[1].confidence
    boxes = sorted((det.box for det in detections), key=lambda b: (b.x, b.y))
    expected = sorted(
        (
            Rect(x=x, y=y, width=_TPL_W, height=_TPL_H)
            for x, y in positions
        ),
        key=lambda b: (b.x, b.y),
    )
    assert boxes == expected

    single = TemplateDetector(
        label="chest", template_image=template, max_results=1
    ).detect(_frame(canvas))
    assert len(single) == 1
    assert single[0].box == max(detections, key=lambda d: d.confidence).box


def test_template_detector_filters_below_threshold() -> None:
    canvas, template = _make_canvas_and_template()
    detector = TemplateDetector(
        label="chest", template_image=template, threshold=0.85
    )
    assert detector.detect(_frame(canvas)) == []


def test_template_detector_roi_coordinates_restored() -> None:
    canvas, template = _make_canvas_and_template()
    x, y = 900, 500
    _paste(canvas, template, x, y)
    detector = TemplateDetector(label="chest", template_image=template)
    frame = _frame(canvas)

    roi = Rect(x=850, y=450, width=300, height=200)
    detections = detector.detect(frame, roi=roi)
    assert len(detections) == 1
    assert detections[0].box == Rect(x=x, y=y, width=_TPL_W, height=_TPL_H)

    empty_roi = Rect(x=0, y=0, width=300, height=300)
    assert detector.detect(frame, roi=empty_roi) == []


def test_template_detector_loads_template_from_chinese_path(tmp_path: Path) -> None:
    canvas, template = _make_canvas_and_template()
    _paste(canvas, template, 400, 300)
    template_path = tmp_path / "模板_宝箱.png"
    ok, encoded = cv2.imencode(".png", template)
    assert ok
    template_path.write_bytes(encoded.tobytes())

    detector = TemplateDetector(label="chest", template_path=template_path)
    detections = detector.detect(_frame(canvas))
    assert len(detections) == 1
    assert detections[0].box == Rect(
        x=400, y=300, width=_TPL_W, height=_TPL_H
    )


def test_template_detector_validation() -> None:
    with pytest.raises(ValueError):
        TemplateDetector(label="chest")
    with pytest.raises(ValueError):
        TemplateDetector(
            label="chest",
            template_path=Path("a.png"),
            template_image=np.zeros((4, 4, 3), dtype=np.uint8),
        )


def test_screen_frame_source_reuses_cached_frame_when_primary_returns_none() -> None:
    region = Rect(x=10, y=20, width=64, height=48)
    first = np.full((48, 64, 3), 30, dtype=np.uint8)
    calls: list[Rect] = []
    fallback_calls: list[Rect] = []
    responses: list[np.ndarray | None] = [first, None, None]

    def fake_grabber(rect: Rect) -> np.ndarray | None:
        calls.append(rect)
        return responses.pop(0)

    def fake_fallback(rect: Rect) -> np.ndarray:
        fallback_calls.append(rect)
        raise AssertionError("有缓存时不应触发 mss 回退")

    source = ScreenFrameSource(
        region=region,
        logical_size=None,
        backend="dxcam",
        grabber=fake_grabber,
        fallback_grabber=fake_fallback,
    )
    assert isinstance(source, FrameSource)
    assert source.physical_rect == region

    frames = [source.grab() for _ in range(3)]
    assert [f.frame_id for f in frames] == [1, 2, 3]
    assert all(f.source == "sense_cv" for f in frames)
    assert all((f.width, f.height) == (64, 48) for f in frames)
    assert all(np.array_equal(f.image, first) for f in frames)
    assert calls == [region, region, region]
    assert fallback_calls == []
    source.close()
    source.close()


def test_screen_frame_source_falls_back_on_first_none_or_error() -> None:
    region = Rect(x=5, y=6, width=32, height=24)
    fallback_image = np.full((24, 32, 3), 77, dtype=np.uint8)
    fallback_calls: list[Rect] = []

    def fake_fallback(rect: Rect) -> np.ndarray:
        fallback_calls.append(rect)
        return fallback_image

    source = ScreenFrameSource(
        region=region,
        logical_size=None,
        backend="dxcam",
        grabber=lambda rect: None,
        fallback_grabber=fake_fallback,
    )
    frame = source.grab()
    assert np.array_equal(frame.image, fallback_image)
    assert fallback_calls == [region]
    source.close()

    def failing_grabber(rect: Rect) -> np.ndarray:
        raise RuntimeError("模拟 dxcam 抓帧失败")

    source2 = ScreenFrameSource(
        region=region,
        logical_size=None,
        backend="dxcam",
        grabber=failing_grabber,
        fallback_grabber=fake_fallback,
    )
    frame2 = source2.grab()
    assert np.array_equal(frame2.image, fallback_image)
    assert fallback_calls == [region, region]
    source2.close()


def test_screen_frame_source_never_returns_empty_frame() -> None:
    region = Rect(x=0, y=0, width=32, height=24)
    source = ScreenFrameSource(
        region=region,
        logical_size=None,
        backend="dxcam",
        grabber=lambda rect: None,
        fallback_grabber=lambda rect: None,
    )
    with pytest.raises(RuntimeError):
        source.grab()
    source.close()


def test_screen_frame_source_resizes_to_logical_size() -> None:
    region = Rect(x=0, y=0, width=1920, height=1080)
    raw = np.full((1080, 1920, 3), 10, dtype=np.uint8)
    raw[0:108, 0:192, :] = 200
    source = ScreenFrameSource(
        region=region,
        logical_size=(1280, 720),
        backend="dxcam",
        grabber=lambda rect: raw,
        fallback_grabber=lambda rect: raw,
    )
    frame = source.grab()
    assert (frame.width, frame.height) == (1280, 720)
    assert frame.image.shape == (720, 1280, 3)
    # 左上角 1/10 亮块缩放后仍位于左上角，右下区域保持暗色
    assert int(frame.image[30, 60, 0]) > 150
    assert int(frame.image[700, 1200, 0]) < 50
    source.close()


def test_screen_frame_source_rejects_invalid_arguments() -> None:
    with pytest.raises(ValueError):
        ScreenFrameSource(region=Rect(x=0, y=0, width=8, height=8), backend="bad")
    with pytest.raises(ValueError):
        ScreenFrameSource(
            region=Rect(x=0, y=0, width=8, height=8), logical_size=(0, 8)
        )
    source = ScreenFrameSource(
        region=Rect(x=0, y=0, width=8, height=8),
        logical_size=None,
        grabber=lambda rect: np.zeros((8, 8, 3), dtype=np.uint8),
    )
    source.close()
    with pytest.raises(RuntimeError):
        source.grab()


def test_find_window_client_rect_raises_for_missing_or_invalid_title() -> None:
    with pytest.raises(WindowNotFoundError):
        find_window_client_rect("Sleipnir_绝对不存在的窗口标题_9f3c2a")
    with pytest.raises(ValueError):
        find_window_client_rect("   ")
