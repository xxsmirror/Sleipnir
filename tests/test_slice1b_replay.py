"""Slice 1B 测试：离线回放 + 演练空驱动 + 首个闭环 Demo。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

from capabilities.input_dryrun import DryRunInputPort, annotate_frame
from capabilities.sense_replay import ColorBoxDetector, ReplayFrameSource
from contracts import (
    ActionRecord,
    Detection,
    Frame,
    FrameSource,
    InputPort,
    Point,
    Rect,
)
from targets.demo_replay.app import generate_sample_frames, run_demo

_WIDTH = 1280
_HEIGHT = 720
_BLOCK_WIDTH = 80
_BLOCK_HEIGHT = 60
_RED_BGR = (0, 0, 255)
_BACKGROUND_BGR = (40, 40, 40)
_KNOWN_POSITIONS = [(100, 100), (300, 200), (500, 300)]


def _draw_red_block(canvas: np.ndarray, x: int, y: int) -> None:
    """精确写入 80x60 纯红矩形像素块。"""
    canvas[y : y + _BLOCK_HEIGHT, x : x + _BLOCK_WIDTH] = _RED_BGR


def _write_png(path: Path, image: np.ndarray) -> None:
    ok, encoded = cv2.imencode(".png", image)
    assert ok
    path.write_bytes(encoded.tobytes())


def _read_png(path: Path) -> np.ndarray:
    image = cv2.imdecode(
        np.frombuffer(path.read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR
    )
    assert image is not None
    return image


def _make_known_frames(frames_dir: Path) -> list[Path]:
    frames_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for index, (x, y) in enumerate(_KNOWN_POSITIONS, start=1):
        canvas = np.full(
            (_HEIGHT, _WIDTH, 3), _BACKGROUND_BGR, dtype=np.uint8
        )
        _draw_red_block(canvas, x, y)
        path = frames_dir / f"frame_{index:03d}.png"
        _write_png(path, canvas)
        paths.append(path)
    return paths


def _read_summary(dump_dir: Path) -> dict[str, Any]:
    return json.loads((dump_dir / "summary.json").read_text(encoding="utf-8"))


def test_run_demo_end_to_end(tmp_path: Path) -> None:
    frames_dir = tmp_path / "frames"
    _make_known_frames(frames_dir)
    output_dir = tmp_path / "runs"

    dump_dir = run_demo(frames_dir=frames_dir, output_dir=output_dir)

    assert dump_dir.is_dir()
    assert dump_dir.parent == output_dir
    assert (dump_dir / "summary.json").is_file()
    summary = _read_summary(dump_dir)
    assert summary["reason"] == "demo_complete"
    assert summary["total_pushed"] == 3
    assert summary["dumped_count"] == 3
    records = summary["records"]
    assert len(records) == 3

    # a) 检测框与中心点误差 <= 2 像素，且空驱动记录到对应 click(dry_run=True)
    for index, (record, (x, y)) in enumerate(
        zip(records, _KNOWN_POSITIONS), start=1
    ):
        assert record["frame"]["frame_id"] == index
        detections = record["detections"]
        assert len(detections) == 1
        detection = detections[0]
        assert detection["label"] == "red_box"
        box = detection["box"]
        expected_center_x = x + _BLOCK_WIDTH // 2
        expected_center_y = y + _BLOCK_HEIGHT // 2
        assert abs(box["x"] - x) <= 2
        assert abs(box["y"] - y) <= 2
        assert abs(box["width"] - _BLOCK_WIDTH) <= 2
        assert abs(box["height"] - _BLOCK_HEIGHT) <= 2
        center_x = box["x"] + box["width"] // 2
        center_y = box["y"] + box["height"] // 2
        assert abs(center_x - expected_center_x) <= 2
        assert abs(center_y - expected_center_y) <= 2

        clicks = [act for act in record["actions"] if act["action"] == "click"]
        assert len(clicks) == 1
        assert clicks[0]["dry_run"] is True
        assert abs(clicks[0]["params"]["x"] - expected_center_x) <= 2
        assert abs(clicks[0]["params"]["y"] - expected_center_y) <= 2

    # 第 1 帧手算中心必须精确命中 (140, 130)（允许 <=2 像素误差）
    first_box = records[0]["detections"][0]["box"]
    assert abs(first_box["x"] + first_box["width"] // 2 - 140) <= 2
    assert abs(first_box["y"] + first_box["height"] // 2 - 130) <= 2

    # b) 结束时 release_all() 被调用且已写入黑匣子审计日志
    all_actions = [act for rec in records for act in rec["actions"]]
    releases = [act for act in all_actions if act["action"] == "release_all"]
    assert len(releases) == 1
    assert releases[0]["dry_run"] is True

    # c) 落盘目录含 summary.json 与 3 张有效 PNG，且第 1 张已写入标注像素
    png_files = sorted(
        path for path in dump_dir.iterdir() if path.suffix.lower() == ".png"
    )
    assert len(png_files) == 3
    image_files = [record["image_file"] for record in records]
    assert all(isinstance(name, str) and name.endswith(".png") for name in image_files)
    assert {path.name for path in png_files} == set(image_files)

    dumped_images: list[np.ndarray] = []
    for image_file in image_files:
        image = _read_png(dump_dir / image_file)
        assert image.shape == (_HEIGHT, _WIDTH, 3)
        dumped_images.append(image)

    original_first = _read_png(frames_dir / "frame_001.png")
    first_dumped = dumped_images[0]
    assert not np.array_equal(first_dumped, original_first)
    diff_pixels = int(
        np.count_nonzero(np.any(first_dumped != original_first, axis=2))
    )
    assert diff_pixels > 200
    green_pixels = int(
        np.count_nonzero(
            (first_dumped[:, :, 1] > 200)
            & (first_dumped[:, :, 2] < 80)
            & (first_dumped[:, :, 0] < 80)
        )
    )
    assert green_pixels > 100


def test_color_box_detector_roi_coordinates_restored(tmp_path: Path) -> None:
    canvas = np.full((_HEIGHT, _WIDTH, 3), _BACKGROUND_BGR, dtype=np.uint8)
    block_x, block_y = 600, 350
    _draw_red_block(canvas, block_x, block_y)
    frame = Frame(
        frame_id=1,
        timestamp_ms=0,
        width=_WIDTH,
        height=_HEIGHT,
        image=canvas,
        source="test",
    )
    detector = ColorBoxDetector(
        label="red_box",
        lower_bgr=(0, 0, 200),
        upper_bgr=(60, 60, 255),
        min_area=100,
    )

    # d) ROI 相对坐标必须准确还原回整帧逻辑坐标
    roi = Rect(x=550, y=320, width=200, height=120)
    detections = detector.detect(frame, roi=roi)
    assert len(detections) == 1
    box = detections[0].box
    assert abs(box.x - block_x) <= 1
    assert abs(box.y - block_y) <= 1
    assert abs(box.width - _BLOCK_WIDTH) <= 1
    assert abs(box.height - _BLOCK_HEIGHT) <= 1
    center = Point(x=box.x + box.width // 2, y=box.y + box.height // 2)
    assert abs(center.x - (block_x + _BLOCK_WIDTH // 2)) <= 1
    assert abs(center.y - (block_y + _BLOCK_HEIGHT // 2)) <= 1
    assert center == Point(x=640, y=380)

    full_detections = detector.detect(frame)
    assert len(full_detections) == 1
    assert full_detections[0].box == box
    assert detector.detect(frame, roi=Rect(x=0, y=0, width=300, height=300)) == []


def test_replay_frame_source_sorted_loop_and_protocol(tmp_path: Path) -> None:
    frames_dir = tmp_path / "frames"
    frames_dir.mkdir()
    name_positions = [
        ("frame_003.png", (500, 300)),
        ("frame_001.png", (100, 100)),
        ("frame_002.png", (300, 200)),
    ]
    for name, (x, y) in name_positions:
        canvas = np.full((_HEIGHT, _WIDTH, 3), _BACKGROUND_BGR, dtype=np.uint8)
        _draw_red_block(canvas, x, y)
        _write_png(frames_dir / name, canvas)
    (frames_dir / "not_an_image.txt").write_text("ignore", encoding="utf-8")

    source = ReplayFrameSource(frames_dir)
    assert isinstance(source, FrameSource)
    frames = [source.grab() for _ in range(3)]
    assert [frame.frame_id for frame in frames] == [1, 2, 3]
    for frame, (x, y) in zip(frames, _KNOWN_POSITIONS):
        assert frame.source == "sense_replay"
        assert (frame.width, frame.height) == (_WIDTH, _HEIGHT)
        assert isinstance(frame.image, np.ndarray)
        assert frame.image.shape == (_HEIGHT, _WIDTH, 3)
        assert tuple(int(v) for v in frame.image[y + 5, x + 5]) == _RED_BGR
    with pytest.raises(StopIteration):
        source.grab()
    source.close()

    loop_source = ReplayFrameSource(frames_dir, loop=True)
    loop_frames = [loop_source.grab() for _ in range(4)]
    assert [frame.frame_id for frame in loop_frames] == [1, 2, 3, 4]
    assert np.array_equal(loop_frames[0].image, loop_frames[3].image)
    loop_source.close()


def test_dry_run_input_port_records_without_real_input() -> None:
    port = DryRunInputPort()
    assert isinstance(port, InputPort)

    port.move(Point(x=1, y=2))
    port.click(Point(x=140, y=130))
    port.swipe(Point(x=1, y=1), Point(x=5, y=5), duration_ms=300)
    port.key_press("space", hold_ms=20)
    port.release_all()

    assert port.release_count == 1
    records = port.all_records
    assert [record.action for record in records] == [
        "move",
        "click",
        "swipe",
        "key_press",
        "release_all",
    ]
    assert all(record.dry_run is True for record in records)
    assert records[1].params == {"x": 140, "y": 130, "button": "left"}
    popped = port.pop_records()
    assert popped == records
    assert port.all_records == []


def test_annotate_frame_draws_layers_without_mutating_original() -> None:
    canvas = np.full((_HEIGHT, _WIDTH, 3), _BACKGROUND_BGR, dtype=np.uint8)
    original = canvas.copy()
    frame = Frame(
        frame_id=7,
        timestamp_ms=0,
        width=_WIDTH,
        height=_HEIGHT,
        image=canvas,
        source="test",
    )
    detections = [
        Detection(
            label="red_box",
            confidence=1.0,
            box=Rect(x=100, y=100, width=_BLOCK_WIDTH, height=_BLOCK_HEIGHT),
            source="color_box",
        )
    ]
    actions = [
        ActionRecord(
            timestamp_ms=1,
            action="click",
            params={"x": 140, "y": 130, "button": "left"},
            dry_run=True,
        ),
        ActionRecord(
            timestamp_ms=2,
            action="swipe",
            params={
                "start_x": 20,
                "start_y": 20,
                "end_x": 220,
                "end_y": 60,
                "duration_ms": 100,
            },
            dry_run=True,
        ),
        ActionRecord(
            timestamp_ms=3, action="release_all", params={}, dry_run=True
        ),
    ]

    annotated = annotate_frame(frame, detections, actions)

    assert annotated is not frame
    assert annotated.frame_id == frame.frame_id
    assert annotated.image is not canvas
    assert np.array_equal(canvas, original)
    assert not np.array_equal(annotated.image, original)
    # 红色十字准星中心像素
    assert tuple(int(v) for v in annotated.image[130, 140]) == _RED_BGR
    # 绿色检测框与黄色滑动箭头均已写入
    assert np.count_nonzero(
        (annotated.image[:, :, 1] > 200)
        & (annotated.image[:, :, 2] < 80)
        & (annotated.image[:, :, 0] < 80)
    ) > 100
    assert np.count_nonzero(
        (annotated.image[:, :, 1] > 200)
        & (annotated.image[:, :, 2] > 200)
        & (annotated.image[:, :, 0] < 80)
    ) > 10


def test_generate_sample_frames_creates_moving_blocks(tmp_path: Path) -> None:
    output_dir = generate_sample_frames(tmp_path / "samples", count=3)
    files = sorted(output_dir.glob("*.png"))
    assert output_dir == tmp_path / "samples"
    assert len(files) == 3
    images = [_read_png(path) for path in files]
    assert all(image.shape == (_HEIGHT, _WIDTH, 3) for image in images)
    assert not np.array_equal(images[0], images[1])
    assert not np.array_equal(images[1], images[2])