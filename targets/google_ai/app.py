"""google_ai：队列限速提问 + 历史页一键归档（支持依赖注入离线单测）。"""

from __future__ import annotations

import argparse
import hashlib
import logging
import random
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from capabilities.input_win32 import (
    Win32InputPort,
    get_clipboard_text,
    set_clipboard_text,
    wait_clipboard_change,
)
from capabilities.odin_bridge import OdinClient
from capabilities.sense_cv import (
    ScreenFrameSource,
    activate_window,
    find_window_client_rect,
    get_foreground_window_client_rect,
    load_template_bgr,
)
from capabilities.sense_ocr import OcrEngine
from contracts import Point, Rect
from core.lock import DesktopLock
from core.manifest import load_manifest
from core.safety import SafetyGuard, SafetyStopError
from core.viewport import Viewport
from targets.google_ai.detector import (
    build_qa_ingest_record,
    compute_frame_diff,
    copy_button_point,
    detect_risk_keyword,
    extract_question_from_ocr,
    find_action_bars,
    is_gray_bubble_line,
    max_template_score,
)
from targets.google_ai.queue_store import QuestionQueueStore

logger = logging.getLogger(__name__)

_TARGET_DIR = Path(__file__).resolve().parent
_ROOT_DIR = Path(__file__).resolve().parents[2]
_TEMPLATE_MISSING_HINT = (
    "请用 Win+Shift+S 截取 [复制 分享 赞 踩] 工具栏保存到配置路径：{path}"
)


@dataclass(frozen=True)
class GoogleAiSummary:
    """单次运行结果摘要（不可变）。"""

    status: str
    mode: str
    processed: int
    created: int
    duplicate: int
    queued: int
    failed: int
    detail: str


class _SystemClipboard:
    """把 input_win32 的剪贴板函数包装成可注入对象。"""

    def set_text(self, text: str) -> None:
        set_clipboard_text(text)

    def get_text(self) -> str:
        return get_clipboard_text()

    def wait_change(
        self, previous: str, timeout_sec: float, safety: SafetyGuard | None
    ) -> str | None:
        return wait_clipboard_change(previous, timeout_sec=timeout_sec, safety=safety)


def _load_config(config_path: Path | None) -> dict[str, Any]:
    path = Path(config_path) if config_path is not None else _TARGET_DIR / "config.yaml"
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"config.yaml 顶层必须是键值映射：{path}")
    return data


def _mark_progress(safety: Any) -> None:
    marker = getattr(safety, "mark_progress", None)
    if callable(marker):
        marker()


def _sleep_with_safety(
    seconds: float,
    safety: Any,
    sleeper: Callable[[float], None],
    *,
    keep_progress: bool = False,
) -> None:
    """按 0.1s 切片休眠并在每片后检查 F9 急停；keep_progress 时同步刷新卡死计时。"""
    remaining = max(0.0, float(seconds))
    safety.check()
    while remaining > 1e-9:
        step = min(0.1, remaining)
        sleeper(step)
        remaining -= step
        safety.check()
        if keep_progress:
            _mark_progress(safety)


def _resolve_template_path(raw: str, config_path: Path | None) -> Path:
    path = Path(raw)
    if path.is_absolute() or path.is_file():
        return path
    root_candidate = _ROOT_DIR / path
    if root_candidate.is_file():
        return root_candidate
    if config_path is not None:
        sibling = Path(config_path).resolve().parent / path
        if sibling.is_file():
            return sibling
    return path


def _relative_point(rel: Any, width: int, height: int) -> Point:
    x_ratio, y_ratio = float(rel[0]), float(rel[1])
    x = int(round(x_ratio * (width - 1)))
    y = int(round(y_ratio * (height - 1)))
    return Point(
        x=max(0, min(width - 1, x)),
        y=max(0, min(height - 1, y)),
    )


def _content_bounds(cfg: dict[str, Any], width: int, height: int) -> tuple[int, int]:
    """返回内容区垂直像素区间 [top, bottom]，屏蔽 Chrome 顶部栏与底部输入区。"""
    top_ratio = float(cfg.get("content_top_ratio", 0.16))
    bottom_ratio = float(cfg.get("content_bottom_ratio", 0.84))
    if not (0.0 <= top_ratio < bottom_ratio <= 1.0):
        raise ValueError(
            "content_top_ratio/content_bottom_ratio 必须满足 "
            f"0 <= top < bottom <= 1，实际为 {top_ratio!r}/{bottom_ratio!r}"
        )
    if width <= 0 or height <= 0:
        raise ValueError(f"帧尺寸必须为正整数，实际为 {width}x{height}")
    top = max(0, min(height - 1, int(round(height * top_ratio))))
    bottom = max(top + 1, min(height, int(round(height * bottom_ratio))))
    return top, bottom


def _content_roi(cfg: dict[str, Any], width: int, height: int) -> Rect:
    top, bottom = _content_bounds(cfg, width, height)
    return Rect(x=0, y=top, width=width, height=bottom - top)


def _main_col_ocr_roi(
    col_x: int,
    col_width: int,
    bubble_min_rel_x: float,
    width: int,
    top: int,
    bottom: int,
) -> Rect:
    """把 OCR ROI 收敛到主对话栏提问气泡区域，并做图像边界 clamp。"""
    raw_x = int(col_x + col_width * bubble_min_rel_x)
    raw_w = int(col_width * (1.05 - bubble_min_rel_x))
    x0 = max(0, min(width - 1, raw_x))
    x1 = min(width, max(x0 + 1, x0 + max(1, raw_w)))
    return Rect(x=x0, y=top, width=x1 - x0, height=max(1, bottom - top))


def _build_capturer(
    title: str | None, cfg: dict[str, Any], activate: bool
) -> tuple[Callable[[], np.ndarray], Callable[[], None], Rect, str]:
    """真实窗口抓帧器：严格保留 1:1 物理像素，与 Win+Shift+S 模板尺寸一致。"""
    if title:
        window_title, rect = (
            activate_window(title) if activate else find_window_client_rect(title)
        )
    else:
        window_title, rect = get_foreground_window_client_rect()
    source = ScreenFrameSource(
        region=rect,
        logical_size=None,
        backend=str(cfg["capture_backend"]),
    )

    def _grab() -> np.ndarray:
        return np.asarray(source.grab().image, dtype=np.uint8)

    return _grab, source.close, rect, window_title


def _resolve_capturer(
    capturer: Any,
    title: str | None,
    cfg: dict[str, Any],
    activate: bool,
) -> tuple[Callable[[], np.ndarray], Callable[[], None], Rect | None, str]:
    if capturer is None:
        return _build_capturer(title, cfg, activate)

    def _grab() -> np.ndarray:
        out = capturer.grab() if hasattr(capturer, "grab") else capturer()
        if hasattr(out, "image"):
            out = out.image
        return np.asarray(out, dtype=np.uint8)

    close = getattr(capturer, "close", None)
    return _grab, (close if callable(close) else (lambda: None)), None, title or "屏幕快照"


def _make_summary(
    status: str,
    mode: str,
    processed: int,
    created: int,
    duplicate: int,
    queued: int,
    failed: int,
    extra: str = "",
) -> GoogleAiSummary:
    detail = (
        f"status={status} mode={mode} processed={processed} created={created} "
        f"duplicate={duplicate} queued={queued} failed={failed}"
    )
    if extra:
        detail = f"{detail} {extra}"
    return GoogleAiSummary(
        status=status,
        mode=mode,
        processed=processed,
        created=created,
        duplicate=duplicate,
        queued=queued,
        failed=failed,
        detail=detail,
    )


def _wait_for_answer_complete(
    grab: Callable[[], np.ndarray],
    template: np.ndarray,
    cfg: dict[str, Any],
    ocr: Any,
    safety: Any,
    sleeper: Callable[[float], None],
    clock: Callable[[], float],
) -> tuple[np.ndarray | None, list[Any] | None, str | None]:
    """等待回答生成完成：静止度 + 底部工具栏 + OCR 风险词。"""
    _sleep_with_safety(float(cfg["min_wait_after_submit_sec"]), safety, sleeper)
    threshold = float(cfg["template_threshold"])
    settle_threshold = float(cfg["settle_diff_threshold"])
    settle_needed = float(cfg["settle_seconds"])
    timeout = float(cfg["answer_timeout_sec"])
    keywords = [str(k) for k in cfg.get("captcha_keywords", [])]
    deadline = clock() + timeout
    interval = 1.0
    prev = grab()
    settle_elapsed = 0.0
    while True:
        safety.check()
        if clock() >= deadline:
            return None, None, f"等待回答超时（{timeout:.1f}s）"
        _sleep_with_safety(interval, safety, sleeper, keep_progress=True)
        curr = grab()
        diff = compute_frame_diff(prev, curr)
        prev = curr
        lines = ocr.recognize(curr)
        risk = detect_risk_keyword(lines, keywords)
        if risk:
            return None, None, f"触发风控关键词：{risk}"
        height, width = curr.shape[:2]
        bars = find_action_bars(
            curr, template, threshold, roi=_content_roi(cfg, width, height)
        )
        if diff < settle_threshold:
            settle_elapsed += interval
        else:
            settle_elapsed = 0.0
            _mark_progress(safety)
        if settle_elapsed >= settle_needed and bars:
            _mark_progress(safety)
            return curr, bars, None
        if clock() >= deadline:
            return None, None, f"等待回答超时（{timeout:.1f}s）"


def _copy_answer(
    port: Any,
    clipboard: Any,
    bars: list[Any],
    cfg: dict[str, Any],
    safety: Any,
) -> tuple[str | None, str | None]:
    """点击最底部工具栏复制图标读剪贴板，失败重试一次。"""
    bottom = max(bars, key=lambda match: match.bbox.y + match.bbox.height)
    point = copy_button_point(bottom, float(cfg["copy_icon_rel_x"]))
    last_error = "读取复制回答失败"
    for attempt in range(2):
        try:
            previous = clipboard.get_text()
        except Exception as exc:  # 读取旧剪贴板失败不阻断点击复制
            logger.debug("读取旧剪贴板失败：%s", exc)
            previous = ""
        port.click(point)
        answer = clipboard.wait_change(previous, timeout_sec=3.0, safety=safety)
        if answer is not None and answer.strip():
            _mark_progress(safety)
            return answer.strip(), None
        last_error = f"读取复制回答失败（第 {attempt + 1} 次）"
    return None, last_error


def _run_queue_live(
    cfg: dict[str, Any],
    template: np.ndarray,
    store: QuestionQueueStore,
    limit: int,
    port: Any,
    clipboard: Any,
    ocr: Any,
    odin: Any,
    tags: tuple[str, ...],
    safety: Any,
    sleeper: Callable[[float], None],
    rng: Any,
    clock: Callable[[], float],
    grab: Callable[[], np.ndarray],
) -> GoogleAiSummary:
    processed = created = duplicate = queued = failed = 0
    circuit_reason = ""
    while processed + failed < limit:
        item = store.next_pending()
        if item is None:
            break
        clipboard.set_text(item.question)
        frame = grab()
        height, width = frame.shape[:2]
        port.click(_relative_point(cfg["input_box_rel"], width, height))
        port.hotkey("ctrl", "v")
        port.key_press("enter", hold_ms=50)
        _mark_progress(safety)
        _, bars, wait_error = _wait_for_answer_complete(
            grab, template, cfg, ocr, safety, sleeper, clock
        )
        if wait_error is not None:
            store.mark_status(item.id, "failed", error=wait_error)
            failed += 1
            processed += 1
            circuit_reason = wait_error
            break
        answer, copy_error = _copy_answer(port, clipboard, bars or [], cfg, safety)
        if copy_error is not None:
            store.mark_status(item.id, "failed", error=copy_error)
            failed += 1
            processed += 1
            circuit_reason = copy_error
            break
        record = build_qa_ingest_record(item.question, answer or "", "queue", tags)
        try:
            result = odin.ingest(record, fallback_to_queue=True)
        except Exception as exc:
            message = f"{type(exc).__name__}: {exc}"
            store.mark_status(item.id, "failed", error=message)
            failed += 1
            processed += 1
            circuit_reason = message
            break
        if result.status in ("created", "duplicate"):
            if result.status == "created":
                created += 1
            else:
                duplicate += 1
            store.mark_status(
                item.id,
                "done",
                item_id=result.item_id,
                ingest_status=result.status,
                error=result.error,
            )
        else:
            queued += 1
            store.mark_status(
                item.id,
                "queued",
                item_id=result.item_id,
                ingest_status=result.status,
                error=result.error,
            )
        processed += 1
        _mark_progress(safety)
        if processed + failed < limit and store.next_pending() is not None:
            cooldown = rng.uniform(
                float(cfg["cooldown_min_sec"]), float(cfg["cooldown_max_sec"])
            )
            _sleep_with_safety(cooldown, safety, sleeper, keep_progress=True)
    status = "circuit_breaker" if circuit_reason else "ok"
    extra = f"circuit={circuit_reason}" if circuit_reason else ""
    return _make_summary(
        status, "queue", processed, created, duplicate, queued, failed, extra.strip()
    )


def _archive_copy_answer(
    port: Any,
    clipboard: Any,
    point: Point,
    safety: Any,
) -> str | None:
    for _attempt in range(2):
        try:
            previous = clipboard.get_text()
        except Exception as exc:
            logger.debug("读取旧剪贴板失败：%s", exc)
            previous = ""
        port.click(point)
        answer = clipboard.wait_change(previous, timeout_sec=3.0, safety=safety)
        if answer is not None and answer.strip():
            _mark_progress(safety)
            return answer.strip()
    return None


def _run_archive_live(
    cfg: dict[str, Any],
    template: np.ndarray,
    port: Any,
    clipboard: Any,
    ocr: Any,
    odin: Any,
    tags: tuple[str, ...],
    safety: Any,
    sleeper: Callable[[float], None],
    clock: Callable[[], float],
    grab: Callable[[], np.ndarray],
) -> GoogleAiSummary:
    threshold = float(cfg["template_threshold"])
    settle_threshold = float(cfg["settle_diff_threshold"])
    min_x_ratio = float(cfg["user_bubble_min_x_ratio"])
    main_col_factor = float(cfg.get("main_col_width_factor", 4.5))
    bubble_min_rel_x = float(cfg.get("bubble_min_rel_x", 0.35))
    luma_min = int(cfg.get("bubble_bg_luma_min", 225))
    luma_max = int(cfg.get("bubble_bg_luma_max", 250))
    keywords = [str(k) for k in cfg.get("captcha_keywords", [])]
    max_steps = int(cfg["max_scroll_steps"])
    processed = created = duplicate = queued = failed = 0
    seen_hashes: set[str] = set()
    last_seen_question = ""
    col_x: int | None = None
    col_width: int | None = None
    pending_batches: list[list[Any]] = []
    scroll_count = 0
    reached_bottom = False
    circuit_reason = ""
    frame = grab()
    while True:
        safety.check()
        height, width = frame.shape[:2]
        top, bottom = _content_bounds(cfg, width, height)
        content_roi = Rect(x=0, y=top, width=width, height=bottom - top)
        bars = find_action_bars(frame, template, threshold, roi=content_roi)
        if bars and col_x is None:
            col_x = int(bars[0].bbox.x)
            col_width = int(bars[0].bbox.width * main_col_factor)
            for batch in reversed(pending_batches):
                recovered = extract_question_from_ocr(
                    batch, width, top, bottom, min_x_ratio,
                    main_col_x=col_x, main_col_width=col_width,
                    bubble_min_rel_x=bubble_min_rel_x,
                    bubble_luma_min=luma_min, bubble_luma_max=luma_max,
                )
                if recovered:
                    last_seen_question = recovered
                    break
            pending_batches.clear()
        if col_x is not None and col_width is not None:
            ocr_roi = _main_col_ocr_roi(
                col_x, col_width, bubble_min_rel_x, width, top, bottom
            )
        else:
            ocr_roi = content_roi
        lines = ocr.recognize(frame, roi=ocr_roi)
        risk = detect_risk_keyword(lines, keywords)
        if risk:
            circuit_reason = f"触发风控关键词：{risk}"
            break
        if col_x is None:
            candidates = [
                line for line in lines
                if (line.text or "").strip()
                and is_gray_bubble_line(frame, line.bbox, luma_min, luma_max)
            ]
            if candidates:
                pending_batches.append(candidates)
        else:
            if bars:
                prev_bottom = top
                for bar in bars:
                    band_min = max(prev_bottom, top)
                    band_max = min(bar.bbox.y, bottom)
                    question = (
                        extract_question_from_ocr(
                            lines, width, band_min, band_max, min_x_ratio,
                            image_bgr=frame, main_col_x=col_x, main_col_width=col_width,
                            bubble_min_rel_x=bubble_min_rel_x,
                            bubble_luma_min=luma_min, bubble_luma_max=luma_max,
                        )
                        if band_max >= band_min
                        else None
                    )
                    prev_bottom = bar.bbox.y + bar.bbox.height
                    if question:
                        last_seen_question = question
                    else:
                        question = last_seen_question
                    point = copy_button_point(bar, float(cfg["copy_icon_rel_x"]))
                    answer = _archive_copy_answer(port, clipboard, point, safety)
                    processed += 1
                    if answer is None:
                        failed += 1
                        continue
                    digest = hashlib.sha256(answer.encode("utf-8")).hexdigest()
                    if digest in seen_hashes:
                        duplicate += 1
                        continue
                    seen_hashes.add(digest)
                    record = build_qa_ingest_record(question, answer, "archive", tags)
                    result = odin.ingest(record, fallback_to_queue=True)
                    if result.status == "created":
                        created += 1
                    elif result.status == "duplicate":
                        duplicate += 1
                    else:
                        queued += 1
                    _mark_progress(safety)
            # 尾区扫描：捕获本屏最后一个 action_bar 下方的新提问气泡，供下一屏配对
            tail_min = (
                bars[-1].bbox.y + bars[-1].bbox.height if bars else top
            )
            tail_min = max(tail_min, top)
            if bottom >= tail_min:
                tail_question = extract_question_from_ocr(
                    lines, width, tail_min, bottom, min_x_ratio,
                    image_bgr=frame, main_col_x=col_x, main_col_width=col_width,
                    bubble_min_rel_x=bubble_min_rel_x,
                    bubble_luma_min=luma_min, bubble_luma_max=luma_max,
                )
                if tail_question:
                    last_seen_question = tail_question
        if scroll_count >= max_steps:
            break
        stagnant = 0
        while scroll_count < max_steps:
            anchor = _relative_point(cfg["scroll_anchor_rel"], width, height)
            port.scroll(int(cfg["scroll_step_delta"]), anchor)
            scroll_count += 1
            _sleep_with_safety(1.0, safety, sleeper)
            next_frame = grab()
            diff = compute_frame_diff(frame, next_frame)
            frame = next_frame
            if diff < settle_threshold:
                stagnant += 1
                if stagnant >= 2:
                    reached_bottom = True
                    break
            else:
                stagnant = 0
                break
        if reached_bottom or scroll_count >= max_steps:
            break
    status = "circuit_breaker" if circuit_reason else "ok"
    extra = f"scrolls={scroll_count} reached_bottom={reached_bottom}"
    if circuit_reason:
        extra = f"{extra} circuit={circuit_reason}"
    return _make_summary(
        status, "archive", processed, created, duplicate, queued, failed, extra
    )


def _run_dry_run(
    cfg: dict[str, Any],
    template: np.ndarray,
    mode: str,
    grab: Callable[[], np.ndarray],
    ocr: Any,
    window_title: str = "",
) -> GoogleAiSummary:
    frame = grab()
    height, width = frame.shape[:2]
    top, bottom = _content_bounds(cfg, width, height)
    roi = Rect(x=0, y=top, width=width, height=bottom - top)
    threshold = float(cfg["template_threshold"])
    bars = find_action_bars(frame, template, threshold, roi=roi)
    tpl_h, tpl_w = template.shape[:2]
    score = max_template_score(frame, template, roi=roi)
    window_preview = " ".join((window_title or "").split())[:20] or "-"
    bar_x = str(bars[0].bbox.x) if bars else "-"
    extra = (
        f"action_bars={len(bars)} bar_x={bar_x} frame={width}x{height} "
        f"tpl={tpl_w}x{tpl_h} max_score={score:.2f} window={window_preview}"
    )
    if mode == "archive":
        lines = ocr.recognize(frame, roi=roi)
        main_col_x = int(bars[0].bbox.x) if bars else None
        main_col_width = (
            int(bars[0].bbox.width * float(cfg.get("main_col_width_factor", 4.5)))
            if bars
            else None
        )
        question = extract_question_from_ocr(
            lines, width, top, bottom, float(cfg["user_bubble_min_x_ratio"]),
            image_bgr=frame, main_col_x=main_col_x, main_col_width=main_col_width,
            bubble_min_rel_x=float(cfg.get("bubble_min_rel_x", 0.35)),
            bubble_luma_min=int(cfg.get("bubble_bg_luma_min", 225)),
            bubble_luma_max=int(cfg.get("bubble_bg_luma_max", 250)),
        )
        risk = detect_risk_keyword(lines, [str(k) for k in cfg.get("captcha_keywords", [])])
        preview = " ".join((question or "").split())[:40] or "-"
        extra = f"{extra} ocr_lines={len(lines)} question_preview={preview} risk={risk or '-'}"
    return _make_summary("dry_run", mode, 0, 0, 0, 0, 0, extra)


def run_google_ai(
    mode: str = "queue",
    queue_file: Path | None = None,
    import_txt: Path | None = None,
    max_items: int | None = None,
    title: str | None = None,
    delay_sec: float | None = None,
    dry_run: bool = False,
    odin_url: str | None = None,
    capturer: Any = None,
    input_port: Any = None,
    clipboard: Any = None,
    ocr_engine: Any = None,
    client: OdinClient | None = None,
    sleeper: Callable[[float], None] = time.sleep,
    rng: Any = None,
    safety: SafetyGuard | None = None,
    clock: Callable[[], float] = time.monotonic,
    config_path: Path | None = None,
    template_path: Path | None = None,
) -> GoogleAiSummary:
    """运行 google_ai：queue 队列限速提问或 archive 历史页归档。"""
    if mode not in ("queue", "archive"):
        raise ValueError(f"mode 只支持 'queue' 或 'archive'，实际为 {mode!r}")
    manifest = load_manifest(
        _TARGET_DIR / "manifest.yaml", capabilities_dir=_ROOT_DIR / "capabilities"
    )
    cfg = _load_config(config_path)
    queue_path = Path(queue_file) if queue_file is not None else Path(
        str(cfg["default_queue_file"])
    )
    store = QuestionQueueStore(queue_path)
    if import_txt is not None:
        store.import_from_txt(Path(import_txt))

    template_file = (
        Path(template_path)
        if template_path is not None
        else _resolve_template_path(str(cfg["action_bar_template"]), config_path)
    )
    if not template_file.is_file():
        raise FileNotFoundError(_TEMPLATE_MISSING_HINT.format(path=template_file))
    template = load_template_bgr(template_file)

    guard = safety or SafetyGuard()
    rand = rng or random.Random()
    board = clipboard or _SystemClipboard()
    ocr = ocr_engine or OcrEngine()
    tags = tuple(str(t) for t in cfg.get("default_tags", []))

    if dry_run:
        if delay_sec is not None and float(delay_sec) > 0:
            _sleep_with_safety(float(delay_sec), guard, sleeper)
        grab, close_capturer, _, window_title = _resolve_capturer(
            capturer, title, cfg, activate=False
        )
        try:
            return _run_dry_run(cfg, template, mode, grab, ocr, window_title)
        finally:
            close_capturer()

    with DesktopLock(
        Path("runs/google_ai/desktop.lock"),
        manifest.name,
        exclusive_desktop=bool(manifest.exclusive_desktop),
    ):
        delay = (
            float(cfg["default_delay_sec"]) if delay_sec is None else float(delay_sec)
        )
        _sleep_with_safety(delay, guard, sleeper)
        grab, close_capturer, rect, _ = _resolve_capturer(
            capturer, title, cfg, activate=True
        )
        own_client = client is None
        odin = client or OdinClient(
            base_url=odin_url or str(cfg["odin_base_url"]),
            queue_dir=Path(str(cfg["pending_queue_dir"])),
        )
        port = input_port
        try:
            if port is None:
                if rect is None:
                    raise RuntimeError("未解析到目标窗口客户区，无法创建 Win32 输入端口")
                # 帧与模板均为 1:1 物理像素，逻辑画布直接采用窗口物理客户区尺寸
                viewport = Viewport(
                    logical_size=(rect.width, rect.height), physical_rect=rect
                )
                port = Win32InputPort(viewport=viewport)
            if mode == "queue":
                max_per_run = int(cfg["max_questions_per_run"])
                limit = max_per_run if max_items is None else min(int(max_items), max_per_run)
                if limit <= 0:
                    return _make_summary("ok", mode, 0, 0, 0, 0, 0, "limit=0")
                return _run_queue_live(
                    cfg, template, store, limit, port, board, ocr, odin, tags,
                    guard, sleeper, rand, clock, grab,
                )
            return _run_archive_live(
                cfg, template, port, board, ocr, odin, tags,
                guard, sleeper, clock, grab,
            )
        finally:
            if port is not None:
                try:
                    port.release_all()
                except Exception as exc:
                    logger.warning("退出时释放输入状态失败：%s", exc)
            close_capturer()
            if own_client:
                odin.close()


def main(argv: list[str] | None = None) -> int:
    """模块直跑 CLI：python -m targets.google_ai.app --mode queue|archive。"""
    parser = argparse.ArgumentParser(description="google_ai 队列限速提问与历史归档")
    parser.add_argument("--mode", choices=["queue", "archive"], default="queue")
    parser.add_argument("--import-txt", type=Path, default=None)
    parser.add_argument("--queue-file", type=Path, default=None)
    parser.add_argument("--max-items", type=int, default=None)
    parser.add_argument("--delay", type=float, default=None)
    parser.add_argument("--title", default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--odin-url", default=None)
    args = parser.parse_args(argv)
    try:
        summary = run_google_ai(
            mode=args.mode,
            queue_file=args.queue_file,
            import_txt=args.import_txt,
            max_items=args.max_items,
            title=args.title,
            delay_sec=args.delay,
            dry_run=args.dry_run,
            odin_url=args.odin_url,
        )
        print(summary.detail)
        return 0 if summary.status != "circuit_breaker" else 1
    except SafetyStopError as exc:
        print(f"F9 急停中止：{exc}")
        return 2
    except Exception as exc:
        print(f"{type(exc).__name__}: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
