"""Slice 6A 测试：模板匹配、Win32 剪贴板与 RapidOCR（全离线，不触碰真实剪贴板）。"""

from __future__ import annotations

import ctypes
import sys
from pathlib import Path
from types import SimpleNamespace
from ctypes import wintypes

import cv2
import numpy as np
import pytest

from capabilities.input_win32 import clipboard
from capabilities.input_win32.clipboard import (
    get_clipboard_text,
    set_clipboard_text,
    wait_clipboard_change,
)
from capabilities.sense_cv import (
    TemplateMatch,
    load_template_bgr,
    match_all_templates,
    match_template,
)
from capabilities.sense_ocr import OcrEngine, OcrLine, OcrUnavailableError
from contracts import Point, Rect
from core.safety import SafetyGuard, SafetyStopError

# ---------------------------------------------------------------------------
# 模板匹配
# ---------------------------------------------------------------------------


def _make_pattern() -> np.ndarray:
    """生成 32x24 平滑随机图案，使相邻像素候选高分并由 NMS 收敛。"""
    rng = np.random.default_rng(7)
    small = rng.integers(0, 256, size=(4, 5, 3), dtype=np.uint8)
    return cv2.resize(small, (32, 24), interpolation=cv2.INTER_CUBIC)


def _make_canvas(pattern: np.ndarray, positions: list[tuple[int, int]]) -> np.ndarray:
    canvas = np.full((240, 360, 3), 255, dtype=np.uint8)
    h, w = pattern.shape[:2]
    for x, y in positions:
        canvas[y : y + h, x : x + w] = pattern
    return canvas


def test_match_all_templates_hits_two_targets_and_nms_dedups() -> None:
    pattern = _make_pattern()
    canvas = _make_canvas(pattern, [(40, 60), (200, 120)])
    raw = cv2.matchTemplate(canvas, pattern, cv2.TM_CCOEFF_NORMED)
    assert int((raw >= 0.85).sum()) > 2  # 原始候选包含相邻像素重复命中

    matches = match_all_templates(canvas, pattern, threshold=0.85)
    assert len(matches) == 2
    assert all(isinstance(match, TemplateMatch) for match in matches)
    assert matches[0].score >= matches[1].score
    assert all(match.score >= 0.85 for match in matches)

    by_pos = sorted((match.bbox for match in matches), key=lambda b: (b.x, b.y))
    expected = sorted(
        (
            Rect(x=x, y=y, width=pattern.shape[1], height=pattern.shape[0])
            for x, y in [(40, 60), (200, 120)]
        ),
        key=lambda b: (b.x, b.y),
    )
    assert len(by_pos) == len(expected)
    for got, want in zip(by_pos, expected):
        assert abs(got.x - want.x) <= 1
        assert abs(got.y - want.y) <= 1
        assert (got.width, got.height) == (want.width, want.height)

    top = matches[0]
    assert top.center == Point(
        x=top.bbox.x + pattern.shape[1] // 2,
        y=top.bbox.y + pattern.shape[0] // 2,
    )

    single = match_template(canvas, pattern, threshold=0.85)
    assert single is not None
    assert single.score == pytest.approx(matches[0].score)


def test_match_all_templates_roi_restores_offsets() -> None:
    pattern = _make_pattern()
    canvas = _make_canvas(pattern, [(40, 60), (200, 120)])
    roi = Rect(x=180, y=100, width=120, height=100)

    matches = match_all_templates(canvas, pattern, threshold=0.85, roi=roi)
    assert len(matches) == 1
    assert abs(matches[0].bbox.x - 200) <= 1
    assert abs(matches[0].bbox.y - 120) <= 1

    single = match_template(canvas, pattern, threshold=0.85, roi=roi)
    assert single is not None
    assert abs(single.bbox.x - 200) <= 1
    assert abs(single.bbox.y - 120) <= 1

    empty = match_all_templates(
        canvas, pattern, threshold=0.85, roi=Rect(x=100, y=0, width=80, height=100)
    )
    assert empty == []


def test_match_all_templates_template_larger_than_image_returns_empty() -> None:
    small_image = np.full((50, 50, 3), 255, dtype=np.uint8)
    big_template = np.full((80, 80, 3), 10, dtype=np.uint8)
    assert match_all_templates(small_image, big_template) == []
    assert match_template(small_image, big_template) is None


def test_load_template_bgr_supports_chinese_path_and_errors(tmp_path: Path) -> None:
    pattern = _make_pattern()
    template_path = tmp_path / "模板_图标.png"
    ok, encoded = cv2.imencode(".png", pattern)
    assert ok
    template_path.write_bytes(encoded.tobytes())

    loaded = load_template_bgr(template_path)
    assert loaded.shape == pattern.shape
    assert np.array_equal(loaded, pattern)

    with pytest.raises(FileNotFoundError):
        load_template_bgr(tmp_path / "不存在的模板.png")
    broken = tmp_path / "损坏的模板.png"
    broken.write_bytes(b"not an image")
    with pytest.raises(ValueError):
        load_template_bgr(broken)


# ---------------------------------------------------------------------------
# Win32 剪贴板（全部使用假 Win32 函数，绝不触碰宿主机真实剪贴板）
# ---------------------------------------------------------------------------


class _FakeFunc:
    def __init__(self, impl: object) -> None:
        self._impl = impl
        self.argtypes = None
        self.restype = None

    def __call__(self, *args: object) -> object:
        return self._impl(*args)  # type: ignore[operator]


class _FakeWin32Clipboard:
    """用 Python 内存模拟 user32/kernel32 剪贴板调用。"""

    def __init__(self) -> None:
        self.has_text = False
        self.current_handle = 0
        self.is_open = False
        self.open_count = 0
        self.close_count = 0
        self.open_failures = 0
        self.set_failures = 0
        self.buffers: dict[int, ctypes.Array[ctypes.c_char]] = {}
        self.allocated: set[int] = set()
        self.freed: list[int] = []
        self.locked: set[int] = set()
        self._next_handle = 1
        self.user32 = SimpleNamespace(
            OpenClipboard=_FakeFunc(self._open),
            CloseClipboard=_FakeFunc(self._close),
            EmptyClipboard=_FakeFunc(self._empty),
            GetClipboardData=_FakeFunc(self._get),
            SetClipboardData=_FakeFunc(self._set),
            IsClipboardFormatAvailable=_FakeFunc(self._available),
        )
        self.kernel32 = SimpleNamespace(
            GlobalAlloc=_FakeFunc(self._alloc),
            GlobalLock=_FakeFunc(self._lock),
            GlobalUnlock=_FakeFunc(self._unlock),
            GlobalFree=_FakeFunc(self._free),
        )

    def _open(self, _hwnd: object) -> int:
        if self.open_failures > 0:
            self.open_failures -= 1
            return 0
        self.is_open = True
        self.open_count += 1
        return 1

    def _close(self) -> int:
        self.is_open = False
        self.close_count += 1
        return 1

    def _empty(self) -> int:
        self.has_text = False
        self.current_handle = 0
        return 1

    def _available(self, fmt: int) -> int:
        return 1 if fmt == clipboard.CF_UNICODETEXT and self.has_text else 0

    def _get(self, fmt: int) -> int:
        if fmt == clipboard.CF_UNICODETEXT and self.has_text:
            return self.current_handle
        return 0

    def _set(self, fmt: int, handle: int) -> int:
        if fmt != clipboard.CF_UNICODETEXT:
            return 0
        if self.set_failures > 0:
            self.set_failures -= 1
            return 0
        raw = bytes(self.buffers[handle])
        decoded = raw.decode("utf-16-le")
        assert decoded.endswith("\0")
        self.current_handle = handle
        self.has_text = True
        self.allocated.discard(handle)  # 所有权移交系统
        return handle

    def _alloc(self, _flags: int, size: int) -> int:
        handle = self._next_handle
        self._next_handle += 1
        self.buffers[handle] = (ctypes.c_char * size)()
        self.allocated.add(handle)
        return handle

    def _lock(self, handle: int) -> int:
        buffer = self.buffers[handle]
        self.locked.add(handle)
        return ctypes.cast(buffer, ctypes.c_void_p).value

    def _unlock(self, handle: int) -> int:
        self.locked.discard(handle)
        return 1

    def _free(self, handle: int) -> int:
        self.freed.append(handle)
        self.allocated.discard(handle)
        self.buffers.pop(handle, None)
        return 0

    def install(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(
            clipboard, "_load_libraries", lambda: (self.user32, self.kernel32)
        )

    def text(self) -> str:
        raw = bytes(self.buffers[self.current_handle])
        return raw.decode("utf-16-le")[:-1]


def test_clipboard_utf16_roundtrip_chinese_newline_and_empty(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = _FakeWin32Clipboard()
    fake.install(monkeypatch)

    assert clipboard.encode_unicode_text("") == b"\x00\x00"
    assert clipboard.encode_unicode_text("中文") == "中文\0".encode("utf-16-le")

    assert get_clipboard_text(retries=1, retry_delay_sec=0) == ""  # 无文本格式

    set_clipboard_text("中文\n第二行", retries=1, retry_delay_sec=0)
    assert fake.text() == "中文\n第二行"
    assert get_clipboard_text(retries=1, retry_delay_sec=0) == "中文\n第二行"
    assert fake.allocated == set()
    assert fake.locked == set()
    assert not fake.is_open
    assert fake.open_count == fake.close_count == 3

    set_clipboard_text("", retries=1, retry_delay_sec=0)
    assert fake.text() == ""
    assert get_clipboard_text(retries=1, retry_delay_sec=0) == ""
    assert fake.allocated == set()


def test_clipboard_retries_transient_lock_and_frees_on_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = _FakeWin32Clipboard()
    fake.install(monkeypatch)
    fake.open_failures = 2
    set_clipboard_text("hello", retries=3, retry_delay_sec=0)
    assert get_clipboard_text(retries=1, retry_delay_sec=0) == "hello"
    assert fake.allocated == set()  # 失败重试路径的 GlobalAlloc 均已释放
    assert len(fake.freed) == 2

    fake2 = _FakeWin32Clipboard()
    fake2.install(monkeypatch)
    fake2.set_failures = 1
    with pytest.raises(OSError):
        set_clipboard_text("x", retries=1, retry_delay_sec=0)
    assert fake2.allocated == set()
    assert len(fake2.freed) == 1
    assert fake2.locked == set()
    assert not fake2.is_open


def test_clipboard_get_retries_and_raises_after_exhausting(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    attempts: list[int] = []

    def flaky_read() -> str:
        attempts.append(1)
        if len(attempts) < 3:
            raise OSError("剪贴板被占用")
        return "ok"

    monkeypatch.setattr(clipboard, "_read_clipboard_text_once", flaky_read)
    assert get_clipboard_text(retries=3, retry_delay_sec=0) == "ok"
    assert len(attempts) == 3

    def always_fail() -> str:
        raise OSError("一直失败")

    monkeypatch.setattr(clipboard, "_read_clipboard_text_once", always_fail)
    with pytest.raises(OSError):
        get_clipboard_text(retries=2, retry_delay_sec=0)


def test_clipboard_win32_signatures_are_64bit_safe() -> None:
    if sys.platform != "win32":
        pytest.skip("仅 Windows 需要校验 Win32 签名")
    user32, kernel32 = clipboard._load_libraries()
    assert user32.OpenClipboard.argtypes == [wintypes.HWND]
    assert user32.GetClipboardData.restype is wintypes.HANDLE
    assert user32.SetClipboardData.argtypes == [wintypes.UINT, wintypes.HANDLE]
    assert kernel32.GlobalAlloc.argtypes == [wintypes.UINT, ctypes.c_size_t]
    assert kernel32.GlobalLock.restype is ctypes.c_void_p
    assert kernel32.GlobalUnlock.argtypes == [wintypes.HANDLE]
    assert kernel32.GlobalFree.argtypes == [wintypes.HANDLE]


def test_wait_clipboard_change_waits_for_new_nonempty_text(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    values = iter(["old", "", "new text"])
    checks: list[int] = []

    class _FakeSafety:
        def check(self) -> None:
            checks.append(1)

    monkeypatch.setattr(clipboard, "get_clipboard_text", lambda: next(values))
    result = wait_clipboard_change(
        "old",
        timeout_sec=1.0,
        poll_interval_sec=0.001,
        safety=_FakeSafety(),  # type: ignore[arg-type]
    )
    assert result == "new text"
    assert len(checks) == 3


def test_wait_clipboard_change_timeout_returns_none(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(clipboard, "get_clipboard_text", lambda: "old")
    assert (
        wait_clipboard_change("old", timeout_sec=0.02, poll_interval_sec=0.005)
        is None
    )


def test_wait_clipboard_change_aborts_on_safety_stop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def must_not_read() -> str:
        raise AssertionError("触发急停时不应再读取剪贴板")

    monkeypatch.setattr(clipboard, "get_clipboard_text", must_not_read)
    safety = SafetyGuard(kill_switch_checker=lambda: True)
    with pytest.raises(SafetyStopError):
        wait_clipboard_change(
            "old",
            timeout_sec=1.0,
            poll_interval_sec=0.001,
            safety=safety,
        )


# ---------------------------------------------------------------------------
# RapidOCR 能力包
# ---------------------------------------------------------------------------


def test_ocr_engine_mock_backend_quad_roi_filter_sort_and_extract() -> None:
    seen_shapes: list[tuple[int, ...]] = []

    def fake_backend(region: np.ndarray) -> tuple[list[object], list[float]]:
        seen_shapes.append(region.shape)
        return (
            [
                [[[10, 50], [60, 50], [60, 70], [10, 70]], "world", 0.90],
                [[[10, 10], [50, 10], [50, 30], [10, 30]], "hello", 0.95],
                [[[80, 10], [120, 10], [120, 30], [80, 30]], "low", 0.20],
                SimpleNamespace(
                    box=[[70, 10], [110, 10], [110, 30], [70, 30]],
                    txt="top",
                    confidence=0.80,
                ),
            ],
            [0.01],
        )

    image = np.full((100, 200, 3), 255, dtype=np.uint8)
    engine = OcrEngine(min_score=0.5, backend=fake_backend)
    lines = engine.recognize(image)
    assert seen_shapes == [(100, 200, 3)]
    assert [line.text for line in lines] == ["hello", "top", "world"]
    assert all(isinstance(line, OcrLine) for line in lines)
    assert lines[0].bbox == Rect(x=10, y=10, width=40, height=20)
    assert lines[1].bbox == Rect(x=70, y=10, width=40, height=20)
    assert lines[2].bbox == Rect(x=10, y=50, width=50, height=20)
    assert [line.score for line in lines] == [0.95, 0.80, 0.90]

    assert engine.extract_text(image, joiner="|") == "hello|top|world"
    assert engine.extract_text(image) == "hello\ntop\nworld"


def test_ocr_engine_roi_crop_and_offset_restore() -> None:
    received: dict[str, object] = {}

    def fake_backend(region: np.ndarray) -> list[list[object]]:
        received["shape"] = region.shape
        received["pixel"] = tuple(int(v) for v in region[0, 0])
        return [[[[5, 6], [25, 6], [25, 16], [5, 16]], "局部", 0.99]]

    image = np.full((120, 200, 3), 255, dtype=np.uint8)
    image[30:80, 40:140] = (10, 20, 30)
    engine = OcrEngine(min_score=0.5, backend=fake_backend)
    lines = engine.recognize(image, roi=Rect(x=40, y=30, width=100, height=50))
    assert received["shape"] == (50, 100, 3)
    assert received["pixel"] == (10, 20, 30)
    assert len(lines) == 1
    assert lines[0].bbox == Rect(x=45, y=36, width=20, height=10)

    def fail_backend(_region: np.ndarray) -> list[object]:
        raise AssertionError("越界 ROI 不应调用后端")

    empty_engine = OcrEngine(backend=fail_backend)
    assert empty_engine.recognize(image, roi=Rect(x=500, y=500, width=10, height=10)) == []


def test_ocr_engine_raises_clear_error_when_rapidocr_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "rapidocr_onnxruntime", None)
    engine = OcrEngine()
    with pytest.raises(OcrUnavailableError) as exc_info:
        engine.recognize(np.zeros((10, 10, 3), dtype=np.uint8))
    message = str(exc_info.value)
    assert "rapidocr-onnxruntime" in message
    assert "pip install" in message


def test_ocr_engine_real_rapidocr_smoke() -> None:
    pytest.importorskip("rapidocr_onnxruntime")
    image = np.full((160, 640, 3), 255, dtype=np.uint8)
    cv2.putText(
        image,
        "TEST 123",
        (40, 110),
        cv2.FONT_HERSHEY_SIMPLEX,
        2.0,
        (0, 0, 0),
        4,
        cv2.LINE_AA,
    )
    engine = OcrEngine(min_score=0.3)
    lines = engine.recognize(image)
    assert lines
    text = engine.extract_text(image)
    assert "TEST" in text.upper()
    assert "123" in text
