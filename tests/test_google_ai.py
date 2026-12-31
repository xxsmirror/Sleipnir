"""Slice 6B 离线单元测试：google_ai 队列限速提问与历史归档（零真实键鼠/剪贴板/联网）。"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest
import yaml

import cli
from capabilities.input_win32 import InputEvent, Win32InputPort
from capabilities.odin_bridge import IngestResult
from capabilities.sense_cv import TemplateMatch
from capabilities.sense_ocr import OcrLine
from contracts import Point, Rect
from core.safety import SafetyGuard, SafetyStopError
from targets.google_ai import app as google_app
from targets.google_ai.app import run_google_ai
from targets.google_ai.detector import (
    build_qa_ingest_record,
    compute_frame_diff,
    copy_button_point,
    detect_risk_keyword,
    extract_question_from_ocr,
    find_action_bars,
    is_gray_bubble_line,
)
from targets.google_ai.queue_store import QuestionQueueStore

# ---------------------------------------------------------------------------
# 通用合成素材与 Mock
# ---------------------------------------------------------------------------


def _make_pattern() -> np.ndarray:
    rng = np.random.default_rng(11)
    small = rng.integers(0, 256, size=(4, 5, 3), dtype=np.uint8)
    return cv2.resize(small, (32, 24), interpolation=cv2.INTER_CUBIC)


def _save_template(path: Path, pattern: np.ndarray) -> Path:
    ok, encoded = cv2.imencode(".png", pattern)
    assert ok
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(encoded.tobytes())
    return path


def _make_frame(
    pattern: np.ndarray,
    positions: list[tuple[int, int]],
    background: int = 220,
    size: tuple[int, int] = (360, 640),
) -> np.ndarray:
    height, width = size
    canvas = np.full((height, width, 3), background, dtype=np.uint8)
    tpl_h, tpl_w = pattern.shape[:2]
    for x, y in positions:
        canvas[y : y + tpl_h, x : x + tpl_w] = pattern
    return canvas


def _write_config(tmp_path: Path, template_path: Path, **overrides: Any) -> Path:
    cfg: dict[str, Any] = {
        "odin_base_url": "http://127.0.0.1:8700",
        "capture_backend": "dxcam",
        "default_delay_sec": 0.0,
        "action_bar_template": str(template_path),
        "template_threshold": 0.86,
        "content_top_ratio": 0.16,
        "content_bottom_ratio": 0.84,
        "copy_icon_rel_x": 0.10,
        "input_box_rel": [0.50, 0.90],
        "scroll_anchor_rel": [0.50, 0.50],
        "scroll_step_delta": -1200,
        "max_scroll_steps": 6,
        "settle_diff_threshold": 0.003,
        "settle_seconds": 1.0,
        "min_wait_after_submit_sec": 0.0,
        "answer_timeout_sec": 4.0,
        "cooldown_min_sec": 0.2,
        "cooldown_max_sec": 0.4,
        "max_questions_per_run": 10,
        "captcha_keywords": [
            "人机身份验证",
            "异常流量",
            "unusual traffic",
            "CAPTCHA",
            "请重试",
        ],
        "user_bubble_min_x_ratio": 0.45,
        "main_col_width_factor": 12.0,
        "bubble_min_rel_x": 0.35,
        "bubble_bg_luma_min": 225,
        "bubble_bg_luma_max": 250,
        "default_queue_file": str(tmp_path / "runs" / "google_ai" / "queue.json"),
        "pending_queue_dir": str(tmp_path / "runs" / "odin_pending"),
        "default_tags": ["google_ai", "qa"],
    }
    cfg.update(overrides)
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")
    return path


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds


class FakeRng:
    def __init__(self, ratio: float = 0.5) -> None:
        self.ratio = ratio
        self.calls: list[tuple[float, float]] = []

    def uniform(self, low: float, high: float) -> float:
        self.calls.append((low, high))
        return low + (high - low) * self.ratio


class MockClipboard:
    def __init__(self, answers: list[str] | None = None) -> None:
        self.text = ""
        self.set_calls: list[str] = []
        self.answers = list(answers or [])

    def set_text(self, text: str) -> None:
        self.text = text
        self.set_calls.append(text)

    def get_text(self) -> str:
        return self.text

    def wait_change(self, previous: str, timeout_sec: float, safety: Any) -> str | None:
        safety.check()
        if not self.answers:
            return None
        answer = self.answers.pop(0)
        if not answer or answer == previous:
            return None
        self.text = answer
        return answer


class MockInput:
    def __init__(self) -> None:
        self.clicks: list[Point] = []
        self.hotkeys: list[tuple[str, ...]] = []
        self.keys: list[str] = []
        self.scrolls: list[tuple[int, Point | None]] = []
        self.released = 0

    def move(self, p: Point) -> None:
        pass

    def click(self, p: Point, button: str = "left") -> None:
        self.clicks.append(p)

    def swipe(self, start: Point, end: Point, duration_ms: int = 200) -> None:
        pass

    def key_press(self, key: str, hold_ms: int = 50) -> None:
        self.keys.append(key)

    def hotkey(self, *keys: str) -> None:
        self.hotkeys.append(tuple(keys))

    def scroll(self, delta: int, point: Point | None = None) -> None:
        self.scrolls.append((delta, point))

    def release_all(self) -> None:
        self.released += 1


class MockOcr:
    def __init__(self, lines: list[OcrLine] | list[list[OcrLine]]) -> None:
        self._lines = lines
        self.calls = 0
        self.rois: list[Rect | None] = []

    def recognize(self, image: np.ndarray, roi: Rect | None = None) -> list[OcrLine]:
        self.calls += 1
        self.rois.append(roi)
        if not self._lines:
            return []
        first = self._lines[0]
        if isinstance(first, OcrLine):
            return list(self._lines)  # type: ignore[arg-type]
        queue = self._lines  # type: ignore[assignment]
        if queue:
            return list(queue.pop(0))  # type: ignore[arg-type]
        return []


class MockOdin:
    def __init__(
        self, statuses: list[str] | None = None, on_ingest: Any = None
    ) -> None:
        self.statuses = list(statuses or [])
        self.records: list[Any] = []
        self.on_ingest = on_ingest

    def ingest(self, record: Any, fallback_to_queue: bool = True) -> IngestResult:
        self.records.append(record)
        status = self.statuses.pop(0) if self.statuses else "created"
        if callable(self.on_ingest):
            self.on_ingest(record)
        return IngestResult(
            ok=status != "queued",
            status=status,
            item_id=f"item-{len(self.records)}",
            error=None,
        )


class SeqCapturer:
    def __init__(self, frames: list[np.ndarray]) -> None:
        self.frames = list(frames)
        self.index = 0

    def __call__(self) -> np.ndarray:
        frame = self.frames[min(self.index, len(self.frames) - 1)]
        self.index += 1
        return frame


def _write_questions(path: Path, questions: list[str]) -> Path:
    path.write_text("\n".join(questions) + "\n", encoding="utf-8")
    return path


def _fill_rect(image: np.ndarray, rect: Rect, luma: int) -> None:
    image[rect.y : rect.y + rect.height, rect.x : rect.x + rect.width] = luma


# ---------------------------------------------------------------------------
# QuestionQueueStore
# ---------------------------------------------------------------------------


def test_queue_store_import_dedup_comments_and_atomic_reload(tmp_path: Path) -> None:
    store = QuestionQueueStore(tmp_path / "runs" / "google_ai" / "队列.json")
    txt = tmp_path / "questions.txt"
    txt.write_text(
        "# 注释行应跳过\n\n什么是微内核?\n  什么是微内核?  \n第二题\n",
        encoding="utf-8",
    )
    assert store.import_from_txt(txt) == 2
    items = store.load()
    assert [item.question for item in items] == ["什么是微内核?", "第二题"]
    assert all(item.status == "pending" and item.id for item in items)

    txt2 = tmp_path / "more.txt"
    txt2.write_text("第二题\n   \n第三题\n# 结束\n", encoding="utf-8")
    assert store.import_from_txt(txt2) == 1
    items = store.load()
    assert [item.question for item in items] == ["什么是微内核?", "第二题", "第三题"]

    first = store.next_pending()
    assert first is not None and first.question == "什么是微内核?"
    store.mark_status(
        first.id, "done", item_id="item-1", ingest_status="created"
    )
    reloaded = QuestionQueueStore(store.path).load()
    assert reloaded[0].status == "done"
    assert reloaded[0].item_id == "item-1"
    assert reloaded[0].ingest_status == "created"
    assert reloaded[0].updated_at
    assert QuestionQueueStore(store.path).next_pending().question == "第二题"  # type: ignore[union-attr]
    assert list(store.path.parent.glob("*.tmp")) == []
    assert "什么是微内核?" in store.path.read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# detector 纯逻辑
# ---------------------------------------------------------------------------


def test_compute_frame_diff_and_action_bar_helpers() -> None:
    black = np.zeros((50, 80, 3), dtype=np.uint8)
    white = np.full((50, 80, 3), 255, dtype=np.uint8)
    gray = np.full((50, 80, 3), 128, dtype=np.uint8)
    assert compute_frame_diff(black, black) == pytest.approx(0.0)
    assert compute_frame_diff(black, white) == pytest.approx(1.0)
    assert compute_frame_diff(black, gray) == pytest.approx(128 / 255)

    pattern = _make_pattern()
    frame = _make_frame(pattern, [(40, 200), (100, 50)])
    bars = find_action_bars(frame, pattern, 0.86)
    assert len(bars) == 2
    assert [bar.bbox.y for bar in bars] == sorted(bar.bbox.y for bar in bars)
    assert bars[0].bbox.y < bars[1].bbox.y

    match = TemplateMatch(bbox=Rect(x=100, y=200, width=100, height=30), center=Point(150, 215), score=0.9)
    assert copy_button_point(match, 0.10) == Point(x=110, y=215)


def test_detect_risk_keyword_and_extract_right_bubble() -> None:
    lines = [
        OcrLine("左侧回答内容", Rect(x=20, y=40, width=200, height=20), 0.95),
        OcrLine("右侧提问第一行", Rect(x=500, y=50, width=120, height=20), 0.95),
        OcrLine("右侧提问第二行", Rect(x=520, y=80, width=100, height=20), 0.95),
        OcrLine("更下方的问题", Rect(x=520, y=150, width=100, height=20), 0.95),
    ]
    question = extract_question_from_ocr(lines, 640, 0, 100, 0.45)
    assert question == "右侧提问第一行\n右侧提问第二行"
    assert extract_question_from_ocr(lines, 640, 0, 30, 0.45) is None
    assert extract_question_from_ocr(lines, 640, 0, 200, 0.90) is None

    risk_lines = [OcrLine("检测到异常流量，请稍后重试", Rect(x=0, y=0, width=200, height=20), 0.9)]
    assert detect_risk_keyword(risk_lines, ["人机身份验证", "异常流量"]) == "异常流量"
    assert detect_risk_keyword(risk_lines, ["CAPTCHA"]) is None
    assert detect_risk_keyword(
        [OcrLine("Please solve Unusual Traffic", Rect(x=0, y=0, width=200, height=20), 0.9)],
        ["unusual traffic"],
    ) == "unusual traffic"


def test_extract_question_respects_gray_bubble_and_main_column() -> None:
    image = np.full((600, 1000, 3), 255, dtype=np.uint8)
    # 左侧纯白底 AI 正文（位于主栏水平范围内但非浅灰底）
    _fill_rect(image, Rect(x=320, y=180, width=300, height=24), 255)
    # 主栏右对齐浅灰底提问气泡
    _fill_rect(image, Rect(x=555, y=95, width=190, height=40), 240)
    # 最右侧参考来源卡片（同为浅灰底但位于主栏之外）
    _fill_rect(image, Rect(x=820, y=95, width=150, height=60), 240)
    lines = [
        OcrLine("纯白底正文文字", Rect(x=330, y=185, width=260, height=18), 0.95),
        OcrLine("真正的提问", Rect(x=570, y=105, width=160, height=20), 0.95),
        OcrLine("参考来源卡片", Rect(x=830, y=115, width=130, height=20), 0.95),
    ]
    assert is_gray_bubble_line(image, lines[0].bbox, 225, 250) is False
    assert is_gray_bubble_line(image, lines[1].bbox, 225, 250) is True
    assert is_gray_bubble_line(image, lines[2].bbox, 225, 250) is True
    question = extract_question_from_ocr(
        lines, 1000, 0, 600,
        image_bgr=image,
        main_col_x=300,
        main_col_width=450,
        bubble_min_rel_x=0.35,
        bubble_luma_min=225,
        bubble_luma_max=250,
    )
    assert question == "真正的提问"


def test_extract_question_rejects_inline_citation_capsule_with_ai_text() -> None:
    image = np.full((600, 1000, 3), 255, dtype=np.uint8)
    # 上方：右对齐浅灰提问气泡，同行主栏左侧纯白
    _fill_rect(image, Rect(x=555, y=95, width=190, height=40), 240)
    # 下方（更靠近 max_y）：左侧黑色 AI 正文 + 同行偏右浅灰引用胶囊
    _fill_rect(image, Rect(x=320, y=302, width=220, height=8), 20)
    _fill_rect(image, Rect(x=605, y=292, width=170, height=44), 240)
    lines = [
        OcrLine("katcoder额度", Rect(x=570, y=105, width=160, height=20), 0.95),
        OcrLine("Tencent +1", Rect(x=620, y=300, width=140, height=20), 0.95),
    ]
    question = extract_question_from_ocr(
        lines, 1000, 0, 400,
        image_bgr=image,
        main_col_x=300,
        main_col_width=450,
        bubble_min_rel_x=0.35,
        bubble_luma_min=225,
        bubble_luma_max=250,
    )
    assert question == "katcoder额度"


def test_extract_question_picks_bubble_nearest_answer() -> None:
    image = np.full((600, 1000, 3), 255, dtype=np.uint8)
    _fill_rect(image, Rect(x=555, y=95, width=190, height=40), 240)
    _fill_rect(image, Rect(x=555, y=295, width=190, height=40), 240)
    lines = [
        OcrLine("更早的提问", Rect(x=570, y=105, width=160, height=20), 0.95),
        OcrLine("当前提问", Rect(x=570, y=305, width=160, height=20), 0.95),
    ]
    question = extract_question_from_ocr(
        lines, 1000, 0, 400,
        image_bgr=image,
        main_col_x=300,
        main_col_width=450,
    )
    assert question == "当前提问"


def test_build_qa_ingest_record_fields_and_no_attachments() -> None:
    question = "如何配置 微内核?" * 20
    answer = "第一行回答\n详细内容"
    rec_q = build_qa_ingest_record(question, answer, "queue", ("google_ai", "qa"))
    assert rec_q.source_uri == (
        f"sleipnir://google_ai/q/{hashlib.sha256(question.encode('utf-8')).hexdigest()[:16]}"
    )
    assert rec_q.title == " ".join(question.split())[:80]
    assert "## 提问" in rec_q.content_text and answer in rec_q.content_text
    assert rec_q.extra_meta == {
        "task": "google_ai",
        "mode": "queue",
        "question": question,
        "answer_chars": len(answer),
    }
    payload = rec_q.to_payload()
    assert payload["source_app"] == "sleipnir"
    assert "attachments" not in payload
    assert rec_q.tags == ("google_ai", "qa")

    rec_a = build_qa_ingest_record("", answer, "archive", ("google_ai",))
    assert rec_a.source_uri == (
        f"sleipnir://google_ai/a/{hashlib.sha256(answer.encode('utf-8')).hexdigest()[:16]}"
    )
    assert rec_a.title == "第一行回答"
    assert rec_a.extra_meta["mode"] == "archive"
    assert rec_a.extra_meta["answer_chars"] == len(answer)
    assert "attachments" not in rec_a.to_payload()


# ---------------------------------------------------------------------------
# input_win32 新增 hotkey / paste_shortcut / scroll（注入 sender，零真实键鼠）
# ---------------------------------------------------------------------------


def test_input_win32_hotkey_and_scroll_emit_events() -> None:
    events: list[InputEvent] = []
    port = Win32InputPort(
        viewport=None, sender=events.append, virtual_screen=Rect(x=0, y=0, width=1920, height=1080)
    )
    port.hotkey("ctrl", "v")
    assert [(e.kind, e.key, e.pressed) for e in events] == [
        ("key", "ctrl", True),
        ("key", "v", True),
        ("key", "v", False),
        ("key", "ctrl", False),
    ]
    assert port.pressed_keys == frozenset()
    events.clear()
    port.paste_shortcut()
    assert [(e.key, e.pressed) for e in events] == [
        ("ctrl", True),
        ("v", True),
        ("v", False),
        ("ctrl", False),
    ]
    events.clear()
    port.scroll(-600, Point(x=100, y=200))
    assert events[0].kind == "mouse_move" and (events[0].physical_x, events[0].physical_y) == (100, 200)
    assert events[1] == InputEvent(kind="mouse_wheel", wheel_delta=-600)
    events.clear()
    port.scroll(120)
    assert events == [InputEvent(kind="mouse_wheel", wheel_delta=120)]
    with pytest.raises(ValueError):
        port.hotkey()
    with pytest.raises(ValueError):
        port.hotkey("ctrl", "ctrl")
    with pytest.raises(ValueError):
        port.scroll(0)
    with pytest.raises(ValueError):
        port.scroll(True)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# queue 模式端到端
# ---------------------------------------------------------------------------


def test_queue_mode_runs_two_questions_with_cooldown(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    pattern = _make_pattern()
    template_path = _save_template(tmp_path / "action_bar.png", pattern)
    cfg_path = _write_config(tmp_path, template_path)
    frame = _make_frame(pattern, [(100, 200)])
    txt = _write_questions(tmp_path / "questions.txt", ["问题一", "问题二"])

    clock = FakeClock()
    rng = FakeRng(0.5)
    clipboard = MockClipboard(["答案一", "答案二"])
    port = MockInput()
    odin = MockOdin()
    summary = run_google_ai(
        mode="queue",
        queue_file=tmp_path / "queue.json",
        import_txt=txt,
        max_items=2,
        delay_sec=0.0,
        config_path=cfg_path,
        capturer=lambda: frame.copy(),
        input_port=port,
        clipboard=clipboard,
        ocr_engine=MockOcr([]),
        client=odin,  # type: ignore[arg-type]
        sleeper=clock.sleep,
        rng=rng,
        safety=SafetyGuard(kill_switch_checker=lambda: False),
        clock=clock,
    )
    assert summary.status == "ok"
    assert (summary.processed, summary.created, summary.duplicate, summary.queued, summary.failed) == (2, 2, 0, 0, 0)
    assert clipboard.set_calls == ["问题一", "问题二"]
    assert port.hotkeys == [("ctrl", "v"), ("ctrl", "v")]
    assert port.keys == ["enter", "enter"]
    assert len(port.clicks) == 4  # 每题：输入框点击 + 复制图标点击
    assert port.released == 1
    assert len(rng.calls) == 1  # 两题之间触发一次随机冷却
    assert rng.calls[0] == (0.2, 0.4)

    assert len(odin.records) == 2
    assert odin.records[0].source_uri.startswith("sleipnir://google_ai/q/")
    assert odin.records[0].extra_meta["question"] == "问题一"
    assert "attachments" not in odin.records[0].to_payload()
    items = QuestionQueueStore(tmp_path / "queue.json").load()
    assert [item.status for item in items] == ["done", "done"]
    assert [item.item_id for item in items] == ["item-1", "item-2"]
    assert [item.ingest_status for item in items] == ["created", "created"]


def test_queue_mode_risk_keyword_circuit_breaker_stops_batch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    pattern = _make_pattern()
    template_path = _save_template(tmp_path / "action_bar.png", pattern)
    cfg_path = _write_config(tmp_path, template_path)
    frame = _make_frame(pattern, [(100, 200)])
    txt = _write_questions(tmp_path / "questions.txt", ["问题一", "问题二"])
    risk_line = OcrLine("检测到异常流量，请稍后重试", Rect(x=100, y=100, width=200, height=20), 0.95)

    clock = FakeClock()
    clipboard = MockClipboard(["答案一"])
    port = MockInput()
    odin = MockOdin()
    summary = run_google_ai(
        mode="queue",
        queue_file=tmp_path / "queue.json",
        import_txt=txt,
        max_items=2,
        delay_sec=0.0,
        config_path=cfg_path,
        capturer=lambda: frame.copy(),
        input_port=port,
        clipboard=clipboard,
        ocr_engine=MockOcr([risk_line]),
        client=odin,  # type: ignore[arg-type]
        sleeper=clock.sleep,
        rng=FakeRng(),
        safety=SafetyGuard(kill_switch_checker=lambda: False),
        clock=clock,
    )
    assert summary.status == "circuit_breaker"
    assert (summary.processed, summary.created, summary.failed) == (1, 0, 1)
    assert "异常流量" in summary.detail
    assert clipboard.set_calls == ["问题一"]  # 第二题绝不执行
    assert port.hotkeys == [("ctrl", "v")]
    assert odin.records == []
    items = QuestionQueueStore(tmp_path / "queue.json").load()
    assert items[0].status == "failed"
    assert "异常流量" in (items[0].error or "")
    assert items[1].status == "pending"


def test_queue_mode_wait_timeout_circuit_breaker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    pattern = _make_pattern()
    template_path = _save_template(tmp_path / "action_bar.png", pattern)
    cfg_path = _write_config(tmp_path, template_path, answer_timeout_sec=2.0)
    no_bar_frame = _make_frame(pattern, [])  # 画面静止但始终不出现工具栏
    txt = _write_questions(tmp_path / "questions.txt", ["问题一", "问题二"])
    clock = FakeClock()
    summary = run_google_ai(
        mode="queue",
        queue_file=tmp_path / "queue.json",
        import_txt=txt,
        max_items=2,
        delay_sec=0.0,
        config_path=cfg_path,
        capturer=lambda: no_bar_frame.copy(),
        input_port=MockInput(),
        clipboard=MockClipboard(["答案一"]),
        ocr_engine=MockOcr([]),
        client=MockOdin(),  # type: ignore[arg-type]
        sleeper=clock.sleep,
        rng=FakeRng(),
        safety=SafetyGuard(kill_switch_checker=lambda: False),
        clock=clock,
    )
    assert summary.status == "circuit_breaker"
    assert summary.failed == 1 and summary.processed == 1
    assert "超时" in summary.detail
    items = QuestionQueueStore(tmp_path / "queue.json").load()
    assert items[0].status == "failed" and items[1].status == "pending"


def test_queue_mode_f9_during_cooldown_preserves_done_item(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    pattern = _make_pattern()
    template_path = _save_template(tmp_path / "action_bar.png", pattern)
    cfg_path = _write_config(tmp_path, template_path)
    frame = _make_frame(pattern, [(100, 200)])
    txt = _write_questions(tmp_path / "questions.txt", ["问题一", "问题二"])
    flag = {"stop": False}
    odin = MockOdin(on_ingest=lambda _record: flag.__setitem__("stop", True))
    clock = FakeClock()
    with pytest.raises(SafetyStopError):
        run_google_ai(
            mode="queue",
            queue_file=tmp_path / "queue.json",
            import_txt=txt,
            max_items=2,
            delay_sec=0.0,
            config_path=cfg_path,
            capturer=lambda: frame.copy(),
            input_port=MockInput(),
            clipboard=MockClipboard(["答案一", "答案二"]),
            ocr_engine=MockOcr([]),
            client=odin,  # type: ignore[arg-type]
            sleeper=clock.sleep,
            rng=FakeRng(),
            safety=SafetyGuard(kill_switch_checker=lambda: flag["stop"]),
            clock=clock,
        )
    items = QuestionQueueStore(tmp_path / "queue.json").load()
    assert items[0].status == "done"
    assert items[1].status == "pending"
    assert len(odin.records) == 1


def test_queue_cooldown_longer_than_safety_stuck_threshold_does_not_trip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    pattern = _make_pattern()
    template_path = _save_template(tmp_path / "action_bar.png", pattern)
    cfg_path = _write_config(
        tmp_path,
        template_path,
        cooldown_min_sec=0.3,
        cooldown_max_sec=0.4,
        settle_seconds=1.0,
        min_wait_after_submit_sec=0.0,
    )
    frame = _make_frame(pattern, [(100, 200)])
    txt = _write_questions(tmp_path / "questions.txt", ["问题一", "问题二"])
    clock = FakeClock()
    safety = SafetyGuard(
        max_stuck_seconds=0.15,
        kill_switch_checker=lambda: False,
        clock=clock,
    )
    summary = run_google_ai(
        mode="queue",
        queue_file=tmp_path / "queue.json",
        import_txt=txt,
        max_items=2,
        delay_sec=0.0,
        config_path=cfg_path,
        capturer=lambda: frame.copy(),
        input_port=MockInput(),
        clipboard=MockClipboard(["答案一", "答案二"]),
        ocr_engine=MockOcr([]),
        client=MockOdin(),  # type: ignore[arg-type]
        sleeper=clock.sleep,
        rng=FakeRng(0.5),
        safety=safety,
        clock=clock,
    )
    assert summary.status == "ok"
    assert (summary.processed, summary.created, summary.failed) == (2, 2, 0)
    assert clock.now >= 0.35


def test_queue_cooldown_f9_still_stops_immediately(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    pattern = _make_pattern()
    template_path = _save_template(tmp_path / "action_bar.png", pattern)
    cfg_path = _write_config(
        tmp_path,
        template_path,
        cooldown_min_sec=0.3,
        cooldown_max_sec=0.4,
        settle_seconds=1.0,
        min_wait_after_submit_sec=0.0,
    )
    frame = _make_frame(pattern, [(100, 200)])
    txt = _write_questions(tmp_path / "questions.txt", ["问题一", "问题二"])
    clock = FakeClock()
    flag = {"stop": False}

    def sleeper(seconds: float) -> None:
        clock.sleep(seconds)
        if clock.now > 1.05:
            flag["stop"] = True

    safety = SafetyGuard(
        max_stuck_seconds=0.15,
        kill_switch_checker=lambda: flag["stop"],
        clock=clock,
    )
    with pytest.raises(SafetyStopError, match="F9"):
        run_google_ai(
            mode="queue",
            queue_file=tmp_path / "queue.json",
            import_txt=txt,
            max_items=2,
            delay_sec=0.0,
            config_path=cfg_path,
            capturer=lambda: frame.copy(),
            input_port=MockInput(),
            clipboard=MockClipboard(["答案一", "答案二"]),
            ocr_engine=MockOcr([]),
            client=MockOdin(),  # type: ignore[arg-type]
            sleeper=sleeper,
            rng=FakeRng(0.5),
            safety=safety,
            clock=clock,
        )
    items = QuestionQueueStore(tmp_path / "queue.json").load()
    assert items[0].status == "done"
    assert items[1].status == "pending"


# ---------------------------------------------------------------------------
# archive 模式端到端
# ---------------------------------------------------------------------------


def test_archive_mode_scrolls_dedups_and_reaches_bottom(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    pattern = _make_pattern()
    template_path = _save_template(tmp_path / "action_bar.png", pattern)
    cfg_path = _write_config(tmp_path, template_path, max_scroll_steps=6)
    screen1 = _make_frame(pattern, [(100, 140)], background=255)
    _fill_rect(screen1, Rect(x=372, y=62, width=116, height=36), 240)
    screen2 = _make_frame(pattern, [(100, 90), (100, 220)], background=40)

    ocr_screen1 = [
        OcrLine("跨屏长问题", Rect(x=380, y=70, width=100, height=20), 0.95),
        OcrLine("左侧回答文字", Rect(x=20, y=180, width=200, height=20), 0.95),
    ]
    ocr_screen2 = [
        OcrLine("回答继续但左侧对齐", Rect(x=20, y=80, width=200, height=20), 0.95),
    ]
    ocr = MockOcr([ocr_screen1, ocr_screen2])
    clipboard = MockClipboard(["重复回答X", "长回答续段", "重复回答X"])
    port = MockInput()
    odin = MockOdin()
    clock = FakeClock()
    capturer = SeqCapturer([screen1, screen2, screen2, screen2])

    summary = run_google_ai(
        mode="archive",
        queue_file=tmp_path / "queue.json",
        delay_sec=0.0,
        config_path=cfg_path,
        capturer=capturer,
        input_port=port,
        clipboard=clipboard,
        ocr_engine=ocr,
        client=odin,  # type: ignore[arg-type]
        sleeper=clock.sleep,
        rng=FakeRng(),
        safety=SafetyGuard(kill_switch_checker=lambda: False),
        clock=clock,
    )
    assert summary.status == "ok"
    assert (summary.processed, summary.created, summary.duplicate, summary.failed) == (3, 2, 1, 0)
    assert "reached_bottom=True" in summary.detail
    assert len(port.scrolls) == 3
    assert all(delta == -1200 for delta, _point in port.scrolls)
    anchor = port.scrolls[0][1]
    assert anchor == Point(x=320, y=180)
    assert len(port.clicks) == 3
    assert ocr.calls == 2  # 触底重复画面不再重复 OCR

    assert len(odin.records) == 2
    assert odin.records[0].extra_meta["question"] == "跨屏长问题"
    assert odin.records[0].extra_meta["mode"] == "archive"
    assert odin.records[1].extra_meta["question"] == "跨屏长问题"
    assert "长回答续段" in odin.records[1].content_text
    assert odin.records[0].source_uri.startswith("sleipnir://google_ai/a/")
    assert odin.records[0].extra_meta["answer_chars"] == len("重复回答X")


def test_archive_mode_tail_scan_pairs_next_screen_question(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    pattern = _make_pattern()
    template_path = _save_template(tmp_path / "action_bar.png", pattern)
    cfg_path = _write_config(tmp_path, template_path, max_scroll_steps=6)
    # 第 1 屏：顶部上一轮 action_bar + 其下方新提问气泡（该轮 action_bar 尚未出现）
    screen1 = _make_frame(pattern, [(100, 120)], background=255)
    _fill_rect(screen1, Rect(x=372, y=62, width=116, height=32), 240)
    _fill_rect(screen1, Rect(x=372, y=214, width=136, height=32), 240)
    # 第 2 屏：新提问气泡滚出屏幕，底部出现该轮 action_bar
    screen2 = _make_frame(pattern, [(100, 230)], background=40)

    ocr_screen1 = [
        OcrLine("上一轮提问", Rect(x=380, y=68, width=100, height=20), 0.95),
        OcrLine("katcoder额度", Rect(x=380, y=220, width=120, height=20), 0.95),
    ]
    ocr_screen2 = [
        OcrLine("额度回答正文", Rect(x=20, y=80, width=200, height=20), 0.95),
    ]
    ocr = MockOcr([ocr_screen1, ocr_screen2])
    clipboard = MockClipboard(["上一轮回答", "额度回答"])
    port = MockInput()
    odin = MockOdin()
    clock = FakeClock()
    capturer = SeqCapturer([screen1, screen2, screen2, screen2])

    summary = run_google_ai(
        mode="archive",
        queue_file=tmp_path / "queue.json",
        delay_sec=0.0,
        config_path=cfg_path,
        capturer=capturer,
        input_port=port,
        clipboard=clipboard,
        ocr_engine=ocr,
        client=odin,  # type: ignore[arg-type]
        sleeper=clock.sleep,
        rng=FakeRng(),
        safety=SafetyGuard(kill_switch_checker=lambda: False),
        clock=clock,
    )
    assert summary.status == "ok"
    assert len(odin.records) == 2
    assert odin.records[0].extra_meta["question"] == "上一轮提问"
    target = odin.records[1]
    assert target.extra_meta["question"] == "katcoder额度"
    assert "## 提问\n\nkatcoder额度" in target.content_text
    assert "（未识别到提问）" not in target.content_text
    # 主栏锚定后 OCR ROI 收敛到提问气泡区域
    assert len(ocr.rois) == 2
    assert ocr.rois[0] == Rect(x=234, y=58, width=268, height=244)
    assert ocr.rois[1] == Rect(x=234, y=58, width=268, height=244)


# ---------------------------------------------------------------------------
# CLI 挂载
# ---------------------------------------------------------------------------


def test_dry_run_diagnostics_exclude_chrome_top_and_print_max_score(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    pattern = _make_pattern()
    template_path = _save_template(tmp_path / "action_bar.png", pattern)
    cfg_path = _write_config(tmp_path, template_path)
    # 工具栏只出现在顶部 Chrome 区域（y=10），应被内容区裁剪屏蔽
    frame = _make_frame(pattern, [(100, 10)])
    slept: list[float] = []
    summary = run_google_ai(
        mode="queue",
        queue_file=tmp_path / "queue.json",
        dry_run=True,
        delay_sec=0.25,
        config_path=cfg_path,
        capturer=lambda: frame.copy(),
        sleeper=slept.append,
        safety=SafetyGuard(kill_switch_checker=lambda: False),
    )
    assert summary.status == "dry_run"
    assert "action_bars=0" in summary.detail
    assert "bar_x=-" in summary.detail
    assert "frame=640x360" in summary.detail
    assert "tpl=32x24" in summary.detail
    assert "window=屏幕快照" in summary.detail
    assert abs(sum(slept) - 0.25) < 1e-6
    assert all(0 < step <= 0.1 + 1e-9 for step in slept)
    match = re.search(r"max_score=(\d+\.\d{2})", summary.detail)
    assert match is not None
    assert 0.0 <= float(match.group(1)) <= 1.0


def test_cli_google_ai_dry_run_and_list_tasks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    pattern = _make_pattern()
    _save_template(tmp_path / "targets" / "google_ai" / "templates" / "action_bar.png", pattern)
    frame = _make_frame(pattern, [(100, 200)])
    txt = _write_questions(tmp_path / "questions.txt", ["问题一", "问题二"])

    def fake_build_capturer(
        title: str | None, cfg: dict[str, Any], activate: bool
    ) -> tuple[Any, Any, Rect, str]:
        return (
            (lambda: frame.copy()),
            (lambda: None),
            Rect(x=0, y=0, width=640, height=360),
            "测试浏览器窗口",
        )

    monkeypatch.setattr(google_app, "_build_capturer", fake_build_capturer)
    rc = cli.main(
        [
            "run",
            "--task",
            "google_ai",
            "--mode",
            "queue",
            "--dry-run",
            "--queue-file",
            str(tmp_path / "queue.json"),
            "--import-txt",
            str(txt),
        ]
    )
    captured = capsys.readouterr()
    out = captured.out.strip()
    assert rc == 0
    assert len(out.splitlines()) == 1
    assert len(out.encode("utf-8")) <= 2048
    assert "task=google_ai" in out
    assert "status=dry_run" in out
    assert "action_bars=1" in out
    assert "bar_x=100" in out
    assert "frame=640x360" in out
    assert "tpl=32x24" in out
    assert "max_score=1.00" in out
    assert "window=测试浏览器窗口" in out
    assert "Traceback" not in out
    assert QuestionQueueStore(tmp_path / "queue.json").next_pending() is not None

    rc_list = cli.main(["list-tasks"])
    list_out = capsys.readouterr().out
    assert rc_list == 0
    assert "google_ai" in list_out
    assert "demo_replay" in list_out and "win_snap" in list_out
