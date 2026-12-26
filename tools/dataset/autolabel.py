"""ONNX 预标注与疑难帧自动捞取工具（不随交付包导出）。"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import cv2
import numpy as np

if __package__ in (None, ""):
    _BOOTSTRAP_ROOT = Path(__file__).resolve().parents[2]
    if str(_BOOTSTRAP_ROOT) not in sys.path:
        sys.path.insert(0, str(_BOOTSTRAP_ROOT))

from capabilities.sense_yolo import YoloOnnxDetector
from contracts import Detection, Detector, Frame

logger = logging.getLogger("tools.dataset.autolabel")

_IMAGE_SUFFIXES = {".png", ".jpg", ".bmp"}


def _clamp01(value: float) -> float:
    return min(1.0, max(0.0, value))


def detection_to_yolo_line(
    det: Detection, class_id: int, img_width: int, img_height: int
) -> str:
    """把 Detection 像素框转成标准 YOLO 归一化单行（class cx cy w h）。"""
    if type(class_id) is not int or class_id < 0:
        raise ValueError(f"class_id 必须是非负整数，实际为 {class_id!r}")
    if type(img_width) is not int or type(img_height) is not int:
        raise ValueError(f"宽高必须是整数，实际为 {img_width!r}/{img_height!r}")
    if img_width <= 0 or img_height <= 0:
        raise ValueError(f"图像宽高必须为正整数，实际为 {img_width}x{img_height}")
    box = det.box
    cx = _clamp01((box.x + box.width / 2.0) / img_width)
    cy = _clamp01((box.y + box.height / 2.0) / img_height)
    width = _clamp01(box.width / img_width)
    height = _clamp01(box.height / img_height)
    return f"{class_id} {cx:.6f} {cy:.6f} {width:.6f} {height:.6f}"


def _read_image(path: Path) -> np.ndarray:
    """用 imdecode 读取图片，规避 Windows 中文路径下 imread 的编码问题。"""
    data = np.frombuffer(path.read_bytes(), dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"无法解码图片（文件损坏或格式不受支持）：{path}")
    return image


def prelabel_directory(
    images_dir: Path,
    output_dir: Path,
    detector: Detector,
    class_names: list[str],
    uncertain_low: float = 0.25,
    uncertain_high: float = 0.55,
) -> dict[str, int]:
    """批量预标注图片目录，并把含疑难框的图片与标注捞取到 uncertain/。"""
    src_dir = Path(images_dir)
    if not src_dir.is_dir():
        raise FileNotFoundError(f"图片目录不存在：{src_dir}")
    if not class_names or any(
        not isinstance(name, str) or not name.strip() for name in class_names
    ):
        raise ValueError(f"class_names 必须是非空字符串列表，实际为 {class_names!r}")
    if not (0.0 <= float(uncertain_low) < float(uncertain_high) <= 1.0):
        raise ValueError(
            "置信度区间必须满足 0 <= uncertain_low < uncertain_high <= 1，"
            f"实际为 [{uncertain_low}, {uncertain_high})"
        )

    out_dir = Path(output_dir)
    labels_dir = out_dir / "labels"
    uncertain_dir = out_dir / "uncertain"
    labels_dir.mkdir(parents=True, exist_ok=True)
    uncertain_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "classes.txt").write_text(
        "\n".join(class_names) + "\n", encoding="utf-8"
    )

    class_ids = {name: index for index, name in enumerate(class_names)}
    stats = {
        "total_images": 0,
        "labeled_images": 0,
        "total_boxes": 0,
        "uncertain_images": 0,
    }
    image_paths = sorted(
        (
            path
            for path in src_dir.iterdir()
            if path.is_file() and path.suffix.lower() in _IMAGE_SUFFIXES
        ),
        key=lambda path: path.name,
    )
    for frame_id, image_path in enumerate(image_paths, start=1):
        image = _read_image(image_path)
        height, width = image.shape[:2]
        frame = Frame(
            frame_id=frame_id,
            timestamp_ms=0,
            width=int(width),
            height=int(height),
            image=image,
            source="autolabel",
        )
        stats["total_images"] += 1
        lines: list[str] = []
        has_uncertain = False
        for det in detector.detect(frame):
            class_id = class_ids.get(det.label)
            if class_id is None:
                continue
            if float(uncertain_low) <= det.confidence < float(uncertain_high):
                has_uncertain = True
            if det.confidence >= float(uncertain_low):
                lines.append(detection_to_yolo_line(det, class_id, width, height))
        label_path = labels_dir / f"{image_path.stem}.txt"
        if lines:
            label_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
            stats["labeled_images"] += 1
            stats["total_boxes"] += len(lines)
        if has_uncertain:
            (uncertain_dir / image_path.name).write_bytes(image_path.read_bytes())
            if label_path.is_file():
                (uncertain_dir / label_path.name).write_bytes(label_path.read_bytes())
            stats["uncertain_images"] += 1
        logger.info(
            "%s：写入 %d 个标注框%s",
            image_path.name,
            len(lines),
            "（含疑难框，已捞取复核）" if has_uncertain else "",
        )
    return stats


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Sleipnir ONNX 预标注与疑难帧自动捞取工具"
    )
    parser.add_argument("--images", required=True, help="待标注图片目录")
    parser.add_argument("--model", required=True, help="ONNX 模型文件路径")
    parser.add_argument(
        "--classes", required=True, help="逗号分隔类别名，顺序即 class_id"
    )
    parser.add_argument("--out", required=True, help="预标注输出目录")
    parser.add_argument(
        "--low", type=float, default=0.25, help="低置信度阈值（默认 0.25）"
    )
    parser.add_argument("--high", type=float, default=0.55, help="疑难帧置信度上限（默认 0.55）")
    return parser


def run_autolabel(args: argparse.Namespace) -> int:
    """用 ONNX 模型对整个图片目录做预标注并统计结果。"""
    class_names = [name.strip() for name in args.classes.split(",") if name.strip()]
    detector = YoloOnnxDetector(
        model_path=Path(args.model),
        class_names=class_names,
        conf_threshold=args.low,
    )
    stats = prelabel_directory(
        Path(args.images),
        Path(args.out),
        detector,
        class_names,
        uncertain_low=args.low,
        uncertain_high=args.high,
    )
    print(f"总图片数：{stats['total_images']}")
    print(f"已生成标注图片数：{stats['labeled_images']}")
    print(f"标注框总数：{stats['total_boxes']}")
    print(f"疑难帧图片数：{stats['uncertain_images']}")
    return 0


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    args = build_parser().parse_args(argv)
    try:
        return run_autolabel(args)
    except Exception as exc:  # 工具入口统一兜底，打印清晰错误并返回非零
        logger.exception("预标注失败：%s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
