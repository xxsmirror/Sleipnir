"""Slice 2B 测试：sense_yolo letterbox / 预处理 / ONNX 检测器解码（全离线、零真实模型）。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from capabilities.sense_yolo import YoloOnnxDetector, bgr_to_nchw_float32, letterbox
from contracts import Detector, Frame, Rect

_CLASS_NAMES = {0: "door", 1: "elite"}


def _frame(image: np.ndarray, frame_id: int = 1) -> Frame:
    h, w = image.shape[:2]
    return Frame(
        frame_id=frame_id,
        timestamp_ms=0,
        width=w,
        height=h,
        image=image,
        source="test",
    )


def _fake_v8_output() -> np.ndarray:
    """构造 YOLOv8/v11 风格原始输出 (1, 4+2, 3)，坐标在 640x640 letterbox 输入系。

    - 锚点 0：门，原始像素框 (100, 200)-(300, 400)，类别 0 置信度 0.90
    - 锚点 1：与锚点 0 高度重叠的门，置信度 0.80（应被同类 NMS 抑止）
    - 锚点 2：精英，原始像素框 (600, 300)-(700, 400)，最高置信度 0.30（应被过滤）
    """
    raw = np.zeros((1, 6, 3), dtype=np.float32)
    raw[0, 0, :] = [100.0, 105.0, 325.0]  # cx = orig_x * 0.5
    raw[0, 1, :] = [290.0, 295.0, 315.0]  # cy = orig_y * 0.5 + 140
    raw[0, 2, :] = [100.0, 100.0, 50.0]  # w = orig_w * 0.5
    raw[0, 3, :] = [100.0, 100.0, 50.0]  # h = orig_h * 0.5
    raw[0, 4, :] = [0.90, 0.80, 0.20]  # 类别 0 分数
    raw[0, 5, :] = [0.10, 0.05, 0.30]  # 类别 1 分数
    return raw


def test_letterbox_hand_computed_1280x720_to_640() -> None:
    image = np.full((720, 1280, 3), (10, 20, 30), dtype=np.uint8)
    padded, scale, pad = letterbox(image, (640, 640))

    # 手算：scale = min(640/1280, 640/720) = 0.5，缩放后 640x360，上下各 140 灰边
    assert scale == 0.5
    assert pad == (0, 140)
    assert padded.shape == (640, 640, 3)
    assert padded.dtype == np.uint8
    # 有效图像区域 y ∈ [140, 500)，上下灰边为 (114, 114, 114)
    assert tuple(int(v) for v in padded[140, 0]) == (10, 20, 30)
    assert tuple(int(v) for v in padded[499, 639]) == (10, 20, 30)
    assert tuple(int(v) for v in padded[139, 0]) == (114, 114, 114)
    assert tuple(int(v) for v in padded[500, 0]) == (114, 114, 114)

    # 竖图 720x1280 对称校验：左右各 140 灰边
    portrait = np.zeros((1280, 720, 3), dtype=np.uint8)
    padded_portrait, portrait_scale, portrait_pad = letterbox(portrait, (640, 640))
    assert portrait_scale == 0.5
    assert portrait_pad == (140, 0)
    assert padded_portrait.shape == (640, 640, 3)


def test_bgr_to_nchw_float32_channel_order_and_range() -> None:
    image = np.zeros((2, 3, 3), dtype=np.uint8)
    image[0, 0] = (10, 20, 30)  # BGR
    image[1, 2] = (255, 0, 255)  # 紫红（B=255, G=0, R=255）

    blob = bgr_to_nchw_float32(image)

    assert blob.shape == (1, 3, 2, 3)
    assert blob.dtype == np.float32
    assert blob[0, 0, 0, 0] == pytest.approx(30 / 255.0)  # R
    assert blob[0, 1, 0, 0] == pytest.approx(20 / 255.0)  # G
    assert blob[0, 2, 0, 0] == pytest.approx(10 / 255.0)  # B
    assert blob[0, 0, 1, 2] == pytest.approx(1.0)
    assert blob[0, 1, 1, 2] == pytest.approx(0.0)
    assert blob[0, 2, 1, 2] == pytest.approx(1.0)
    assert float(blob.min()) >= 0.0
    assert float(blob.max()) <= 1.0


def test_yolo_detector_v8_output_decodes_nms_and_filters() -> None:
    seen_blobs: list[np.ndarray] = []

    def runner(blob: np.ndarray) -> np.ndarray:
        seen_blobs.append(blob)
        return _fake_v8_output()

    detector = YoloOnnxDetector(
        model_path=None,
        class_names=_CLASS_NAMES,
        input_size=(640, 640),
        conf_threshold=0.35,
        iou_threshold=0.45,
        runner=runner,
    )
    assert isinstance(detector, Detector)

    image = np.zeros((720, 1280, 3), dtype=np.uint8)
    detections = detector.detect(_frame(image))

    # 送入 runner 的是 letterbox 后的 (1, 3, 640, 640) float32 张量
    assert len(seen_blobs) == 1
    assert seen_blobs[0].shape == (1, 3, 640, 640)
    assert seen_blobs[0].dtype == np.float32
    # 重叠同类框被 NMS 抑止、低置信度框被过滤，只剩 1 个精确还原的门框
    assert len(detections) == 1
    det = detections[0]
    assert det.label == "door"
    assert det.source == "sense_yolo"
    assert det.confidence == pytest.approx(0.9, abs=1e-4)
    assert det.box == Rect(x=100, y=200, width=200, height=200)


def test_yolo_detector_accepts_transposed_output_layout() -> None:
    transposed = np.transpose(_fake_v8_output(), (0, 2, 1)).copy()
    detector = YoloOnnxDetector(
        model_path=None,
        class_names=_CLASS_NAMES,
        conf_threshold=0.35,
        iou_threshold=0.45,
        runner=lambda blob: transposed,
    )
    frame = _frame(np.zeros((720, 1280, 3), dtype=np.uint8))
    detections = detector.detect(frame)
    assert [(d.label, d.box) for d in detections] == [
        ("door", Rect(x=100, y=200, width=200, height=200))
    ]


def test_yolo_detector_roi_coordinates_restored_and_clamped() -> None:
    # ROI 为 (640, 400) 起 640x320 区域：letterbox 到 640x640 时 scale=1.0、pad=(0, 160)
    raw = np.zeros((1, 6, 2), dtype=np.float32)
    # 锚点 0：ROI 局部框 (100, 50)-(250, 150)
    raw[0, 0, 0] = 175.0  # cx = (100 + 250) / 2
    raw[0, 1, 0] = 100.0 + 160.0  # cy = (50 + 150) / 2 + pad_y
    raw[0, 2, 0] = 150.0  # w
    raw[0, 3, 0] = 100.0  # h
    raw[0, 4, 0] = 0.90  # door
    # 锚点 1：ROI 局部框 (500, 250)-(900, 500)，越出 ROI 右/下边界，应裁剪在整帧内
    raw[0, 0, 1] = 700.0  # cx = (500 + 900) / 2
    raw[0, 1, 1] = 375.0 + 160.0  # cy = (250 + 500) / 2 + pad_y
    raw[0, 2, 1] = 400.0  # w
    raw[0, 3, 1] = 250.0  # h
    raw[0, 5, 1] = 0.85  # elite（与 door 不同类，互不抑止）

    detector = YoloOnnxDetector(
        model_path=None,
        class_names=_CLASS_NAMES,
        runner=lambda blob: raw,
    )
    frame = _frame(np.zeros((720, 1280, 3), dtype=np.uint8))
    roi = Rect(x=640, y=400, width=640, height=320)

    detections = detector.detect(frame, roi=roi)
    by_label = {det.label: det for det in detections}
    assert set(by_label) == {"door", "elite"}
    # ROI 偏移加回后精确还原：局部 (100, 50, 150, 100) + (640, 400)
    assert by_label["door"].box == Rect(x=740, y=450, width=150, height=100)
    # 越界框被裁剪在整帧 1280x720 边界内
    clipped = by_label["elite"].box
    assert clipped == Rect(x=1140, y=650, width=140, height=70)
    assert clipped.x >= 0 and clipped.y >= 0
    assert clipped.x + clipped.width <= 1280
    assert clipped.y + clipped.height <= 720

    # 完全落在帧外的 ROI 直接返回空
    outside = Rect(x=5000, y=5000, width=10, height=10)
    assert detector.detect(frame, roi=outside) == []


def test_yolo_detector_validation_and_bad_output_shape() -> None:
    with pytest.raises(ValueError):
        YoloOnnxDetector(model_path=None, class_names=_CLASS_NAMES)
    with pytest.raises(FileNotFoundError):
        YoloOnnxDetector(
            model_path=Path("不存在的模型.onnx"), class_names=_CLASS_NAMES
        )
    with pytest.raises(ValueError):
        YoloOnnxDetector(model_path=None, class_names=[], runner=lambda blob: blob)
    with pytest.raises(ValueError):
        YoloOnnxDetector(
            model_path=None, class_names={1: "a"}, runner=lambda blob: blob
        )
    with pytest.raises(ValueError):
        YoloOnnxDetector(
            model_path=None,
            class_names=["door"],
            input_size=(0, 640),
            runner=lambda blob: blob,
        )

    # 输出形状既不匹配 (4+nc, anchors) 也不匹配 (anchors, 4+nc) 时报错
    bad = YoloOnnxDetector(
        model_path=None,
        class_names=["door"],
        runner=lambda blob: np.zeros((1, 4, 7), dtype=np.float32),
    )
    with pytest.raises(ValueError):
        bad.detect(_frame(np.zeros((720, 1280, 3), dtype=np.uint8)))

    # 0 个候选锚点时安全返回空列表
    empty = YoloOnnxDetector(
        model_path=None,
        class_names=["door"],
        runner=lambda blob: np.zeros((1, 5, 0), dtype=np.float32),
    )
    assert empty.detect(_frame(np.zeros((720, 1280, 3), dtype=np.uint8))) == []
