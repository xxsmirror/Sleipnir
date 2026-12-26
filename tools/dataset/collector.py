"""离线采图去重器：灰度均值差判重抽帧、F12 急停与 CLI（不随交付包导出）。"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np

if __package__ in (None, ""):
    _BOOTSTRAP_ROOT = Path(__file__).resolve().parents[2]
    if str(_BOOTSTRAP_ROOT) not in sys.path:
        sys.path.insert(0, str(_BOOTSTRAP_ROOT))

from capabilities.sense_cv import ScreenFrameSource, WindowNotFoundError
from contracts import FrameSource
from core.safety import SafetyGuard, SafetyStopError

logger = logging.getLogger("tools.dataset.collector")

_LOGICAL_SIZE = (1280, 720)


def _validate_sample_size(sample_size: tuple[int, int]) -> tuple[int, int]:
    if (
        not isinstance(sample_size, (tuple, list))
        or len(sample_size) != 2
        or any(type(item) is not int or item <= 0 for item in sample_size)
    ):
        raise ValueError(f"sample_size 必须是两个正整数，实际为 {sample_size!r}")
    return (int(sample_size[0]), int(sample_size[1]))


def _to_gray_sample(image: np.ndarray, sample_size: tuple[int, int]) -> np.ndarray:
    """转为灰度并缩放到 sample_size，返回 float32 数组用于像素差计算。"""
    arr = np.asarray(image)
    if arr.ndim == 2:
        gray = arr
    elif arr.ndim == 3 and arr.shape[2] == 1:
        gray = arr[:, :, 0]
    elif arr.ndim == 3 and arr.shape[2] >= 3:
        gray = cv2.cvtColor(arr[:, :, :3], cv2.COLOR_BGR2GRAY)
    else:
        raise ValueError(f"不支持的图像形状：{arr.shape}")
    resized = cv2.resize(gray, sample_size, interpolation=cv2.INTER_AREA)
    return resized.astype(np.float32)


def frame_diff_score(
    img_a: np.ndarray,
    img_b: np.ndarray,
    sample_size: tuple[int, int] = (160, 90),
) -> float:
    """计算两帧画面的平均绝对像素差并归一化到 [0.0, 1.0]。"""
    size = _validate_sample_size(sample_size)
    gray_a = _to_gray_sample(img_a, size)
    gray_b = _to_gray_sample(img_b, size)
    diff = float(np.mean(np.abs(gray_a - gray_b))) / 255.0
    return float(min(1.0, max(0.0, diff)))


def _save_png(image: np.ndarray, path: Path) -> None:
    """用 imencode + write_bytes 保存 PNG，规避 Windows 中文路径问题。"""
    ok, encoded = cv2.imencode(".png", np.asarray(image))
    if not ok:
        raise RuntimeError(f"PNG 编码失败：{path}")
    path.write_bytes(encoded.tobytes())


def collect_frames(
    frame_source: FrameSource,
    output_dir: Path,
    max_frames: int = 200,
    interval_ms: int = 300,
    diff_threshold: float = 0.03,
    safety: SafetyGuard | None = None,
    sleeper: Callable[[float], None] = time.sleep,
) -> list[Path]:
    """循环抓帧，首帧无条件保存，后续帧与上一张已保存画面差异足够大才落盘。"""
    if type(max_frames) is not int or max_frames <= 0:
        raise ValueError(f"max_frames 必须是正整数，实际为 {max_frames!r}")
    if type(interval_ms) is not int or interval_ms < 0:
        raise ValueError(f"interval_ms 必须是非负整数，实际为 {interval_ms!r}")
    if not (0.0 <= float(diff_threshold) <= 1.0):
        raise ValueError(
            f"diff_threshold 必须在 [0, 1] 之间，实际为 {diff_threshold!r}"
        )
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    last_image: np.ndarray | None = None
    try:
        while len(saved) < max_frames:
            if safety is not None:
                safety.check()
            frame = frame_source.grab()
            image = np.asarray(frame.image)
            score = 1.0 if last_image is None else frame_diff_score(last_image, image)
            if last_image is None or score >= float(diff_threshold):
                path = out_dir / f"frame_{len(saved) + 1:06d}.png"
                _save_png(image, path)
                saved.append(path)
                last_image = image
                logger.info(
                    "已保存第 %d 张去重截图 %s（差异分 %.4f）",
                    len(saved),
                    path,
                    score,
                )
            if len(saved) >= max_frames:
                break
            sleeper(interval_ms / 1000.0)
    except SafetyStopError as exc:
        logger.warning("采集被安全护栏终止：%s", exc)
    except StopIteration:
        logger.info("帧源已结束，采集正常收尾")
    finally:
        frame_source.close()
    return saved


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Sleipnir 离线采图去重工具（F12 急停，仅保存画面变化的新帧）"
    )
    parser.add_argument(
        "--title", default=None, help="目标窗口标题关键词；不传则截取主屏幕"
    )
    parser.add_argument("--out", required=True, help="截图输出目录")
    parser.add_argument(
        "--max-frames", type=int, default=200, help="最多保存帧数（默认 200）"
    )
    parser.add_argument(
        "--interval-ms", type=int, default=300, help="抓帧间隔毫秒（默认 300）"
    )
    parser.add_argument(
        "--diff-threshold",
        type=float,
        default=0.03,
        help="去重差异阈值 [0,1]（默认 0.03）",
    )
    parser.add_argument(
        "--backend",
        choices=("dxcam", "mss"),
        default="dxcam",
        help="截屏后端（默认 dxcam）",
    )
    return parser


def run_collector(args: argparse.Namespace) -> int:
    """抓取真实屏幕并按去重阈值落盘 PNG。"""
    source = ScreenFrameSource(
        window_title=args.title,
        logical_size=_LOGICAL_SIZE,
        backend=args.backend,
    )
    safety = SafetyGuard()
    saved = collect_frames(
        source,
        Path(args.out),
        max_frames=args.max_frames,
        interval_ms=args.interval_ms,
        diff_threshold=args.diff_threshold,
        safety=safety,
    )
    print(f"共保存 {len(saved)} 张去重截图到：{args.out}")
    for path in saved:
        print(path)
    return 0


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    args = build_parser().parse_args(argv)
    try:
        return run_collector(args)
    except WindowNotFoundError as exc:
        print(f"窗口未找到：{exc}")
        return 1
    except Exception as exc:  # 工具入口统一兜底，打印清晰错误并返回非零
        logger.exception("采图失败：%s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
