"""win_snap：桌面围墙内容捕手（纯只读截屏 + VLM 结构化 + Muninn 入库，F9 急停）。"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml

from capabilities.odin_bridge import IngestRecord, OdinClient
from capabilities.sense_cv import (
    ScreenFrameSource,
    WindowNotFoundError,
    activate_window,
    find_window_client_rect,
    get_foreground_window_client_rect,
)
from contracts import Rect
from core.lock import DesktopLock
from core.manifest import load_manifest
from core.safety import SafetyGuard, SafetyStopError
from targets.win_snap.parser import build_vision_prompt, parse_vision_output, resize_for_vision

logger = logging.getLogger(__name__)

_TARGET_DIR = Path(__file__).resolve().parent
_ROOT_DIR = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class WinSnapSummary:
    """单次桌面捕获结果摘要（不可变）。"""

    status: str
    window_title: str
    screenshot_path: Path
    item_id: str | None
    ingest_status: str | None
    queued_path: Path | None
    title: str
    detail: str


def _load_config() -> dict[str, Any]:
    data = yaml.safe_load((_TARGET_DIR / "config.yaml").read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("config.yaml 顶层必须是键值映射")
    return data


def _sleep_with_safety(seconds: float, safety: SafetyGuard, sleeper: Callable[[float], None]) -> None:
    """按 0.1s 切片休眠并在每片后检查 F9 急停。"""
    remaining = max(0.0, float(seconds))
    safety.check()
    while remaining > 1e-9:
        step = min(0.1, remaining)
        sleeper(step)
        remaining -= step
        safety.check()


def _resolve_live_region(title: str | None, activate: bool) -> tuple[str, Rect | None]:
    """有 title 时前置/定位窗口；无 title 取前台窗口，失败安全回退主屏幕。"""
    if title:
        return activate_window(title) if activate else find_window_client_rect(title)
    try:
        return get_foreground_window_client_rect()
    except WindowNotFoundError as exc:
        logger.warning("获取前台焦点窗口失败（%s），安全回退主屏幕截屏", exc)
        return "主屏幕", None


def _grab_live_bgr(backend: str, rect: Rect | None, hint: str) -> tuple[str, np.ndarray]:
    """用原分辨率 ScreenFrameSource（logical_size=None 保持长宽比）抓一帧并释放。"""
    source = ScreenFrameSource(region=rect, logical_size=None, backend=backend)
    try:
        frame = source.grab()
        return source.matched_title or hint, np.asarray(frame.image, dtype=np.uint8)
    finally:
        source.close()


def _capture_bgr(
    cfg: dict[str, Any], dry_run: bool, title: str | None, delay_sec: float | None,
    image_path: Path | None, activate: bool, capturer: Callable[..., Any] | None,
    sleeper: Callable[[float], None], guard: SafetyGuard,
) -> tuple[str, np.ndarray]:
    """按优先级返回 (window_title, BGR 图像)：本地图片 > 注入截屏器 > 实机截屏。"""
    if image_path is not None:
        raw = Path(image_path).read_bytes()
        bgr = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError(f"无法解码本地图片：{image_path}")
        return title or Path(image_path).stem, bgr

    is_live = not dry_run
    if capturer is None and is_live and title:
        # 先前置目标窗口，再等待 title_activate_delay_sec 让画面稳定
        window_title, rect = _resolve_live_region(title, activate)
        wait = delay_sec if delay_sec is not None else float(cfg["title_activate_delay_sec"])
        _sleep_with_safety(wait, guard, sleeper)
        return _grab_live_bgr(str(cfg["capture_backend"]), rect, window_title)

    if is_live:
        default_key = "title_activate_delay_sec" if title else "default_delay_sec"
        wait = delay_sec if delay_sec is not None else float(cfg[default_key])
        _sleep_with_safety(wait, guard, sleeper)
    if capturer is not None:
        out = capturer()
        if isinstance(out, tuple) and len(out) == 2:
            return str(out[0]), out[1]
        return title or "屏幕快照", out
    window_title, rect = _resolve_live_region(title, activate)
    return _grab_live_bgr(str(cfg["capture_backend"]), rect, window_title or title or "主屏幕")


def _save_png(bgr_image: np.ndarray, max_edge: int, output_dir: Path) -> tuple[Path, bytes, str]:
    """等比缩放编码 PNG 并立即落盘 capture.png，返回 (路径, 字节, sha256)。"""
    ok, encoded = cv2.imencode(".png", resize_for_vision(bgr_image, max_edge=max_edge))
    if not ok:
        raise RuntimeError("cv2.imencode 编码 PNG 失败")
    png_bytes = encoded.tobytes()
    digest = hashlib.sha256(png_bytes).hexdigest()
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    save_dir, seq = output_dir / f"{stamp}_{digest[:8]}", 1
    while save_dir.exists():
        save_dir = output_dir / f"{stamp}_{digest[:8]}_{seq}"
        seq += 1
    save_dir.mkdir(parents=True, exist_ok=False)
    png_path = save_dir / "capture.png"
    png_path.write_bytes(png_bytes)
    return png_path, png_bytes, digest


def _send_to_odin(
    client: OdinClient | None, odin_url: str | None, cfg: dict[str, Any],
    window_title: str, png_bytes: bytes, png_path: Path, digest: str, size: tuple[int, int],
) -> tuple[dict[str, Any], IngestRecord, Any]:
    """调用 VLM 提取结构化内容并推送 Muninn；仅在内部自建 client 时负责关闭。"""
    own_client = client is None
    odin = client or OdinClient(
        base_url=odin_url or str(cfg["odin_base_url"]),
        queue_dir=Path(str(cfg["pending_queue_dir"])),
    )
    try:
        system_prompt, user_prompt = build_vision_prompt(window_title)
        vision = odin.chat_vision(
            user_prompt, [(png_bytes, "image/png")], system_prompt=system_prompt,
            max_tokens=int(cfg["vision_max_tokens"]), temperature=float(cfg["vision_temperature"]),
        )
        parsed = parse_vision_output(vision.text, window_title)
        default_tags = [str(t) for t in cfg.get("default_tags", [])]
        tags = tuple(dict.fromkeys(t for t in default_tags + parsed["tags"] if t))
        extra_meta: dict[str, Any] = {
            **parsed["extra_meta"],
            "task": "win_snap",
            "window_title": window_title,
            "capture_width": int(size[0]),
            "capture_height": int(size[1]),
            "image_sha256": digest,
            "local_screenshot_path": str(png_path),
            "vision_model": vision.model or "vision",
        }
        record = IngestRecord(
            title=parsed["title"],
            content_text=parsed["content_text"],
            occurred_at=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            source_uri=f"sleipnir://win_snap/{digest[:16]}",
            summary=parsed["summary"],
            tags=tags,
            extra_meta=extra_meta,
        )
        return parsed, record, odin.ingest(record, fallback_to_queue=True)
    finally:
        if own_client:
            odin.close()


def run_win_snap(
    dry_run: bool = False, title: str | None = None, delay_sec: float | None = None,
    odin_url: str | None = None, image_path: Path | None = None, activate: bool = True,
    client: OdinClient | None = None, capturer: Callable[..., Any] | None = None,
    sleeper: Callable[[float], None] = time.sleep, safety: SafetyGuard | None = None,
) -> WinSnapSummary:
    """捕获桌面或本地图片，先本地落盘再按需调用 VLM 与 Muninn，返回结果摘要。"""
    manifest = load_manifest(_TARGET_DIR / "manifest.yaml", capabilities_dir=_ROOT_DIR / "capabilities")
    cfg = _load_config()
    output_dir = Path(str(cfg["output_dir"]))
    exclusive = bool(manifest.exclusive_desktop) and not dry_run and image_path is None
    guard = safety or SafetyGuard()

    with DesktopLock(output_dir / "desktop.lock", manifest.name, exclusive_desktop=exclusive):
        window_title, bgr = _capture_bgr(
            cfg, dry_run, title, delay_sec, image_path, activate, capturer, sleeper, guard
        )
        height, width = bgr.shape[:2]
        png_path, png_bytes, digest = _save_png(bgr, int(cfg["max_image_edge"]), output_dir)

        if dry_run:
            meta = {
                "dry_run": True, "window_title": window_title, "capture_width": width,
                "capture_height": height, "image_sha256": digest,
                "source_uri": f"sleipnir://win_snap/{digest[:16]}", "screenshot_path": str(png_path),
            }
            (png_path.parent / "preview_meta.json").write_text(
                json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            fallback_title = f"桌面捕获：{window_title or '屏幕快照'}"
            return WinSnapSummary(
                "dry_run", window_title, png_path, None, None, None, fallback_title,
                f"status=dry_run screenshot_path={png_path}（未请求 Odin）",
            )

        parsed, record, ingested = _send_to_odin(
            client, odin_url, cfg, window_title, png_bytes, png_path, digest, (width, height)
        )
        status = "ok" if ingested.status in ("created", "duplicate") else "queued"
        detail = (
            f"status={status} ingest_status={ingested.status} item_id={ingested.item_id or '-'} "
            f"screenshot_path={png_path} title={parsed['title']}"
        )
        saved = {
            **record.to_payload(), "status": status, "ingest_status": ingested.status,
            "item_id": ingested.item_id,
            "queued_path": str(ingested.queued_path) if ingested.queued_path else None,
        }
        (png_path.parent / "result.json").write_text(
            json.dumps(saved, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        logger.info("win_snap 完成：%s", detail)
        return WinSnapSummary(
            status=status, window_title=window_title, screenshot_path=png_path,
            item_id=ingested.item_id, ingest_status=ingested.status,
            queued_path=ingested.queued_path, title=parsed["title"], detail=detail,
        )


def main(argv: list[str] | None = None) -> int:
    """模块直跑 CLI：python -m targets.win_snap.app [--dry-run] [--title ...] [--image ...]。"""
    parser = argparse.ArgumentParser(description="win_snap 桌面围墙内容捕手")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--title", default=None)
    parser.add_argument("--delay", type=float, default=None)
    parser.add_argument("--image", type=Path, default=None)
    parser.add_argument("--odin-url", default=None)
    args = parser.parse_args(argv)
    try:
        summary = run_win_snap(
            dry_run=args.dry_run, title=args.title, delay_sec=args.delay,
            odin_url=args.odin_url, image_path=args.image,
        )
        print(summary.detail)
        return 0
    except SafetyStopError as exc:
        print(f"F9 急停中止：{exc}")
        return 2
    except Exception as exc:
        print(f"{type(exc).__name__}: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
