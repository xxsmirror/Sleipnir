"""《火炬之光2》Slice 3B 入口：血量感知 + 小地图寻路与防卡墙（离线干跑 / 实机）。"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import yaml

if __package__ in (None, ""):
    _BOOTSTRAP_ROOT = Path(__file__).resolve().parents[2]
    if str(_BOOTSTRAP_ROOT) not in sys.path:
        sys.path.insert(0, str(_BOOTSTRAP_ROOT))

from capabilities.input_dryrun import DryRunInputPort, write_image_png
from capabilities.input_win32 import Win32InputPort
from capabilities.runner_hybrid import HybridRunner
from capabilities.sense_cv import ScreenFrameSource
from capabilities.sense_replay import ReplayFrameSource
from contracts import Frame, FrameSource, InputPort
from core.blackbox import Blackbox
from core.lock import DesktopLock
from core.manifest import load_manifest
from core.safety import SafetyGuard, SafetyStopError
from core.viewport import Viewport
from targets.torchlight2.sensors import MinimapAnalyzer
from targets.torchlight2.states import build_explore_states, draw_torchlight_debug

logger = logging.getLogger(__name__)

_TARGET_DIR = Path(__file__).resolve().parent
_ROOT_DIR = Path(__file__).resolve().parents[2]
_DEFAULT_FRAMES_DIR = Path("datasets") / "torchlight2" / "raw"


def _load_config() -> dict[str, Any]:
    path = _TARGET_DIR / "config.yaml"
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ValueError(f"config.yaml 解析失败：{path}（{exc}）") from exc
    if not isinstance(data, dict):
        raise ValueError(f"{path}: 顶层必须是键值映射")
    return data


def _require(cfg: dict[str, Any], key: str) -> Any:
    if key not in cfg:
        raise ValueError(f"config.yaml 缺少必填字段：{key}")
    return cfg[key]


def _resolve_output(cfg: dict[str, Any], output_dir: Path | None) -> Path:
    if output_dir is not None:
        return Path(output_dir)
    configured = Path(str(_require(cfg, "output_dir")))
    return configured if configured.is_absolute() else _ROOT_DIR / configured


class _PacedSource:
    """live 节流帧源：首帧直出，之后每次抓帧前按间隔休眠。"""

    def __init__(
        self, inner: FrameSource, interval_sec: float, sleeper: Callable[[float], None]
    ) -> None:
        self._inner, self._interval_sec = inner, interval_sec
        self._sleeper, self._started = sleeper, False

    def grab(self) -> Frame:
        if self._started and self._interval_sec > 0:
            self._sleeper(self._interval_sec)
        frame = self._inner.grab()
        self._started = True
        return frame

    def close(self) -> None:
        self._inner.close()


def _countdown(seconds: float, safety: SafetyGuard, port: InputPort, sleeper: Callable[[float], None]) -> bool:
    """live 启动前打印倒计时并每秒检查急停；返回 False 表示被急停中止。"""
    total = max(1, int(round(seconds)))
    for remaining in range(total, 0, -1):
        print(f"[live] {remaining} 秒后开始，按 F12 可中止...", flush=True)
        try:
            safety.check(port)
        except SafetyStopError:
            logger.error("倒计时期间触发安全停机（F12），已中止启动")
            return False
        if remaining > 1:
            sleeper(1.0)
    return True


def run_torchlight2(
    mode: str = "dryrun", frames_dir: Path | None = None, title: str | None = None,
    max_ticks: int | None = None, output_dir: Path | None = None,
    sleeper: Callable[[float], None] | None = None,
) -> Path:
    """按模式运行《火炬之光2》探索闭环，返回黑匣子实际落盘目录。"""
    if mode not in ("dryrun", "live"):
        raise ValueError(f"mode 只支持 'dryrun' 或 'live'，实际为 {mode!r}")
    manifest = load_manifest(_TARGET_DIR / "manifest.yaml", capabilities_dir=_ROOT_DIR / "capabilities")
    cfg = _load_config()
    base_output = _resolve_output(cfg, output_dir)
    base_output.mkdir(parents=True, exist_ok=True)
    capacity = _require(cfg, "blackbox_capacity")
    if type(capacity) is not int or capacity <= 0:
        raise ValueError(f"blackbox_capacity 必须是正整数，实际为 {capacity!r}")
    sleep_fn = sleeper or time.sleep
    start_delay_sec = float(_require(cfg, "start_delay_sec"))
    tick_interval_ms = _require(cfg, "tick_interval_ms")
    if start_delay_sec < 0 or type(tick_interval_ms) is not int or tick_interval_ms < 0:
        raise ValueError("config 中 start_delay_sec 须 >= 0，tick_interval_ms 须为非负整数")

    analyzer = MinimapAnalyzer(cfg)
    states = build_explore_states(cfg, analyzer)
    blackbox = Blackbox(capacity=capacity, dump_dir=base_output, image_writer=write_image_png)
    safety = SafetyGuard()

    if mode == "dryrun":
        exclusive = False  # 离线干跑强制不占桌面锁
        frame_root = _DEFAULT_FRAMES_DIR if frames_dir is None else Path(frames_dir)
        if not frame_root.is_absolute():
            frame_root = _ROOT_DIR / frame_root
        source: FrameSource = ReplayFrameSource(frame_root, loop=False)
        port = DryRunInputPort()
    else:
        exclusive = manifest.exclusive_desktop
        window_title = title or str(_require(cfg, "window_title"))
        screen_source = ScreenFrameSource(
            window_title=window_title, logical_size=manifest.logical_size,
            backend=str(_require(cfg, "capture_backend")),
        )
        viewport = Viewport(logical_size=manifest.logical_size, physical_rect=screen_source.physical_rect)
        port = Win32InputPort(viewport=viewport)
        source = screen_source
        if tick_interval_ms > 0:
            source = _PacedSource(screen_source, tick_interval_ms / 1000.0, sleep_fn)

    runner = HybridRunner(
        initial_state="explore",
        states=states,
        frame_source=source,
        detectors=[],
        input_port=port,
        safety=safety,
        blackbox=blackbox,
        frame_annotator=lambda frame, dets, _acts: draw_torchlight_debug(
            frame, dets, runner.state_data.get("last_actions", []), runner.state_data
        ),
    )
    runner.state_data["dry_run"] = mode == "dryrun"
    lock = DesktopLock(base_output / "desktop.lock", target_name=manifest.name, exclusive_desktop=exclusive)
    with lock:
        if mode == "live" and start_delay_sec > 0:
            if not _countdown(start_delay_sec, safety, port, sleep_fn):
                port.release_all()
                dump_path = blackbox.dump("safety_stop")
                logger.error("倒计时期间被急停中止，黑匣子已落盘：%s", dump_path)
                return dump_path
        exit_reason = runner.run(max_ticks=max_ticks)
    reason = "dryrun_complete" if mode == "dryrun" else f"live_{exit_reason}"
    dump_path = blackbox.dump(reason)
    logger.info("run_torchlight2 结束：mode=%s exit=%s dump=%s", mode, exit_reason, dump_path)
    return dump_path


def main(argv: list[str] | None = None) -> Path:
    parser = argparse.ArgumentParser(description="《火炬之光2》血量感知 + 小地图探索闭环")
    parser.add_argument("--mode", choices=("dryrun", "live"), default="dryrun")
    parser.add_argument("--frames", type=Path, default=None)
    parser.add_argument("--title", default=None)
    parser.add_argument("--max-ticks", type=int, default=None)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    dump_path = run_torchlight2(
        mode=args.mode,
        frames_dir=args.frames,
        title=args.title,
        max_ticks=args.max_ticks,
        output_dir=args.output,
    )
    print(dump_path)
    return dump_path


if __name__ == "__main__":
    main()
