"""Slice 1B 首个闭环 Demo：离线回放 + 纯色块检测 + 演练空驱动 + 黑匣子落盘。"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml

if __package__ in (None, ""):
    _BOOTSTRAP_ROOT = Path(__file__).resolve().parents[2]
    if str(_BOOTSTRAP_ROOT) not in sys.path:
        sys.path.insert(0, str(_BOOTSTRAP_ROOT))

from capabilities.input_dryrun import DryRunInputPort, annotate_frame, write_image_png
from capabilities.sense_replay import ColorBoxDetector, ReplayFrameSource
from contracts import ActionRecord, Detection, Frame, Point
from core.blackbox import Blackbox
from core.lock import DesktopLock
from core.manifest import load_manifest
from core.safety import SafetyGuard
from core.viewport import Viewport

logger = logging.getLogger(__name__)

_TARGET_DIR = Path(__file__).resolve().parent
_ROOT_DIR = Path(__file__).resolve().parents[2]

_SAMPLE_WIDTH = 1280
_SAMPLE_HEIGHT = 720
_SAMPLE_BLOCK_WIDTH = 80
_SAMPLE_BLOCK_HEIGHT = 60
_SAMPLE_BACKGROUND_BGR = (40, 40, 40)
_SAMPLE_RED_BGR = (0, 0, 255)
_SAMPLE_START_X = 100
_SAMPLE_START_Y = 100
_SAMPLE_STEP_X = 180
_SAMPLE_STEP_Y = 90
_SAMPLE_SPAN_WIDTH = 1100
_SAMPLE_SPAN_HEIGHT = 560


def generate_sample_frames(output_dir: Path, count: int = 3) -> Path:
    """生成 count 张 1280x720 合成 PNG：深灰背景 + 位置逐帧移动的 80x60 纯红方块。"""
    if type(count) is not int or count <= 0:
        raise ValueError(f"count 必须是正整数，实际为 {count!r}")
    target_dir = Path(output_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    for index in range(count):
        canvas = np.full(
            (_SAMPLE_HEIGHT, _SAMPLE_WIDTH, 3),
            _SAMPLE_BACKGROUND_BGR,
            dtype=np.uint8,
        )
        x = _SAMPLE_START_X + (index * _SAMPLE_STEP_X) % _SAMPLE_SPAN_WIDTH
        y = _SAMPLE_START_Y + (index * _SAMPLE_STEP_Y) % _SAMPLE_SPAN_HEIGHT
        cv2.rectangle(
            canvas,
            (x, y),
            (x + _SAMPLE_BLOCK_WIDTH - 1, y + _SAMPLE_BLOCK_HEIGHT - 1),
            _SAMPLE_RED_BGR,
            thickness=-1,
        )
        write_image_png(canvas, target_dir / f"frame_{index + 1:03d}.png")
    return target_dir


def _load_config(config_path: Path) -> dict[str, Any]:
    try:
        data = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ValueError(f"config.yaml 解析失败：{config_path}（{exc}）") from exc
    if not isinstance(data, dict):
        raise ValueError(f"{config_path}: 顶层必须是键值映射")
    return data


def _require(config: dict[str, Any], key: str) -> Any:
    if key not in config:
        raise ValueError(f"config.yaml 缺少必填字段：{key}")
    return config[key]


def _parse_bgr(value: Any, field_name: str) -> tuple[int, int, int]:
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        raise ValueError(f"config.yaml 字段 {field_name} 必须是 3 元素 BGR 列表")
    channels = tuple(int(item) for item in value)
    if any(item < 0 or item > 255 for item in channels):
        raise ValueError(f"config.yaml 字段 {field_name} 的通道必须在 0~255 之间")
    return (channels[0], channels[1], channels[2])


def run_demo(
    frames_dir: Path | None = None,
    output_dir: Path | None = None,
) -> Path:
    """跑完回放闭环并返回 Blackbox 实际落盘目录。"""
    manifest = load_manifest(
        _TARGET_DIR / "manifest.yaml",
        capabilities_dir=_ROOT_DIR / "capabilities",
    )
    config = _load_config(_TARGET_DIR / "config.yaml")
    lower_bgr = _parse_bgr(_require(config, "lower_bgr"), "lower_bgr")
    upper_bgr = _parse_bgr(_require(config, "upper_bgr"), "upper_bgr")
    min_area = _require(config, "min_area")
    if type(min_area) is not int or min_area < 0:
        raise ValueError(f"config.yaml 字段 min_area 必须是非负整数，实际为 {min_area!r}")
    capacity = _require(config, "blackbox_capacity")
    if type(capacity) is not int or capacity <= 0:
        raise ValueError(
            f"config.yaml 字段 blackbox_capacity 必须是正整数，实际为 {capacity!r}"
        )
    label = str(_require(config, "label"))

    if output_dir is None:
        configured_output = Path(str(_require(config, "output_dir")))
        base_output = (
            configured_output
            if configured_output.is_absolute()
            else _ROOT_DIR / configured_output
        )
    else:
        base_output = Path(output_dir)
    base_output.mkdir(parents=True, exist_ok=True)
    if frames_dir is None:
        frame_root = generate_sample_frames(base_output / "sample_frames")
    else:
        frame_root = Path(frames_dir)

    viewport = Viewport(logical_size=manifest.logical_size)
    lock = DesktopLock(
        base_output / "desktop.lock",
        target_name=manifest.name,
        exclusive_desktop=manifest.exclusive_desktop,
    )
    safety = SafetyGuard()
    blackbox = Blackbox(
        capacity=capacity,
        dump_dir=base_output,
        image_writer=write_image_png,
    )
    source = ReplayFrameSource(frame_root, loop=False)
    detector = ColorBoxDetector(
        label=label,
        lower_bgr=lower_bgr,
        upper_bgr=upper_bgr,
        min_area=min_area,
    )
    port = DryRunInputPort()
    pending: list[tuple[Frame, list[Detection], list[ActionRecord]]] = []

    with lock:
        try:
            while True:
                safety.check(port)
                try:
                    frame = source.grab()
                except StopIteration:
                    break
                detections = detector.detect(frame)
                if detections:
                    target = max(
                        detections,
                        key=lambda det: (
                            det.confidence,
                            det.box.width * det.box.height,
                        ),
                    )
                    center = Point(
                        x=target.box.x + target.box.width // 2,
                        y=target.box.y + target.box.height // 2,
                    )
                    physical_center = viewport.logical_to_physical(center)
                    logger.info(
                        "frame_id=%d 命中 %s，逻辑中心=%s，物理映射=%s",
                        frame.frame_id,
                        target.label,
                        center,
                        physical_center,
                    )
                    port.click(center)
                    safety.mark_progress()
                actions = port.pop_records()
                pending.append((frame, detections, actions))

            port.release_all()
            release_actions = port.pop_records()
            if pending and release_actions:
                last_frame, last_detections, last_actions = pending[-1]
                pending[-1] = (
                    last_frame,
                    last_detections,
                    [*last_actions, *release_actions],
                )
            for saved_frame, saved_detections, saved_actions in pending:
                annotated = annotate_frame(saved_frame, saved_detections, saved_actions)
                blackbox.push(
                    annotated,
                    detections=saved_detections,
                    actions=saved_actions,
                    note=f"detections={len(saved_detections)}",
                )
            dump_path = blackbox.dump("demo_complete")
        except Exception:
            port.release_all()
            blackbox.dump("aborted")
            raise
        finally:
            source.close()
    return dump_path


def main() -> Path:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    dump_path = run_demo()
    print(dump_path)
    return dump_path


if __name__ == "__main__":
    main()