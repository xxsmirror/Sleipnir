"""Slice 2A 测试：input_win32 键鼠驱动（注入假 sender，零真实 SendInput）。"""

from __future__ import annotations

from collections.abc import Callable

import pytest

from capabilities.input_win32 import InputEvent, Win32InputPort
from contracts import InputPort, Point, Rect
from core.viewport import Viewport

_VIRTUAL_SCREEN = Rect(x=0, y=0, width=1920, height=1080)


def _scaled_viewport() -> Viewport:
    return Viewport(
        logical_size=(1280, 720),
        physical_rect=Rect(x=100, y=50, width=1920, height=1080),
    )


def _make_port(
    sender: Callable[[InputEvent], None],
    **kwargs: object,
) -> Win32InputPort:
    return Win32InputPort(
        viewport=_scaled_viewport(),
        sender=sender,
        virtual_screen=_VIRTUAL_SCREEN,
        **kwargs,
    )


def test_move_maps_logical_to_physical_and_normalized() -> None:
    events: list[InputEvent] = []
    port = _make_port(events.append)
    assert isinstance(port, InputPort)

    port.move(Point(x=200, y=100))
    assert events == [
        InputEvent(
            kind="mouse_move",
            norm_x=13660,
            norm_y=12147,
            physical_x=400,
            physical_y=200,
        )
    ]


def test_click_emits_move_then_down_up_and_clears_state() -> None:
    events: list[InputEvent] = []
    port = _make_port(events.append)

    port.click(Point(x=200, y=100), button="left")
    assert [(e.kind, e.button, e.pressed) for e in events] == [
        ("mouse_move", None, None),
        ("mouse_button", "left", True),
        ("mouse_button", "left", False),
    ]
    assert (events[0].physical_x, events[0].physical_y) == (400, 200)
    assert (events[0].norm_x, events[0].norm_y) == (13660, 12147)
    assert port.pressed_buttons == frozenset()

    with pytest.raises(ValueError):
        port.click(Point(x=1, y=1), button="side")


def test_swipe_interpolates_steps_with_expected_physical_and_norm() -> None:
    events: list[InputEvent] = []
    port = _make_port(events.append, swipe_steps=4)

    port.swipe(Point(x=200, y=100), Point(x=400, y=200), duration_ms=0)
    assert len(events) == 5
    assert all(e.kind == "mouse_move" for e in events)
    assert [(e.physical_x, e.physical_y) for e in events] == [
        (400, 200),
        (475, 238),
        (550, 275),
        (625, 312),
        (700, 350),
    ]
    assert (events[0].norm_x, events[0].norm_y) == (13660, 12147)
    assert (events[-1].norm_x, events[-1].norm_y) == (23905, 21258)

    with pytest.raises(ValueError):
        port.swipe(Point(x=0, y=0), Point(x=1, y=1), duration_ms=-1)


@pytest.mark.parametrize(
    ("key", "canonical", "vk", "scan_code", "extended"),
    [
        ("space", "space", 0x20, 0x39, False),
        ("Enter", "enter", 0x0D, 0x1C, False),
        ("esc", "esc", 0x1B, 0x01, False),
        ("f12", "f12", 0x7B, 0x58, False),
        ("a", "a", 0x41, 0x1E, False),
        ("up", "up", 0x26, 0x48, True),
        ("right", "right", 0x27, 0x4D, True),
    ],
)
def test_key_press_emits_scancode_down_then_up(
    key: str,
    canonical: str,
    vk: int,
    scan_code: int,
    extended: bool,
) -> None:
    events: list[InputEvent] = []
    port = _make_port(events.append)

    port.key_press(key, hold_ms=0)
    assert events == [
        InputEvent(
            kind="key",
            key=canonical,
            pressed=True,
            vk=vk,
            scan_code=scan_code,
            extended=extended,
        ),
        InputEvent(
            kind="key",
            key=canonical,
            pressed=False,
            vk=vk,
            scan_code=scan_code,
            extended=extended,
        ),
    ]
    assert port.pressed_keys == frozenset()


def test_key_press_rejects_unknown_key() -> None:
    events: list[InputEvent] = []
    port = _make_port(events.append)
    with pytest.raises(ValueError):
        port.key_press("not_a_real_key", hold_ms=0)
    assert events == []


def test_release_all_emits_up_events_after_midway_failure() -> None:
    events: list[InputEvent] = []
    fail = {"mouse_up": True, "key_up": True}

    def flaky_sender(event: InputEvent) -> None:
        if (
            event.kind == "mouse_button"
            and event.pressed is False
            and fail["mouse_up"]
        ):
            raise RuntimeError("模拟鼠标抬起发送失败")
        if event.kind == "key" and event.pressed is False and fail["key_up"]:
            raise RuntimeError("模拟按键抬起发送失败")
        events.append(event)

    port = Win32InputPort(
        viewport=_scaled_viewport(),
        sender=flaky_sender,
        virtual_screen=_VIRTUAL_SCREEN,
    )

    with pytest.raises(RuntimeError):
        port.click(Point(x=200, y=100), button="left")
    with pytest.raises(RuntimeError):
        port.key_press("space", hold_ms=0)
    assert port.pressed_buttons == frozenset({"left"})
    assert port.pressed_keys == frozenset({"space"})
    assert [e.kind for e in events] == ["mouse_move", "mouse_button", "key"]

    fail["mouse_up"] = False
    fail["key_up"] = False
    events.clear()
    port.release_all()
    assert events == [
        InputEvent(kind="mouse_button", button="left", pressed=False),
        InputEvent(
            kind="key",
            key="space",
            pressed=False,
            vk=0x20,
            scan_code=0x39,
        ),
    ]
    assert port.pressed_buttons == frozenset()
    assert port.pressed_keys == frozenset()

    events.clear()
    port.release_all()
    assert events == []


def test_without_viewport_treats_point_as_physical_and_clamps_norm() -> None:
    events: list[InputEvent] = []
    port = Win32InputPort(
        viewport=None, sender=events.append, virtual_screen=_VIRTUAL_SCREEN
    )
    port.move(Point(x=0, y=1080))
    assert (events[0].physical_x, events[0].physical_y) == (0, 1080)
    assert (events[0].norm_x, events[0].norm_y) == (0, 65535)


def test_invalid_constructor_arguments() -> None:
    with pytest.raises(ValueError):
        Win32InputPort(
            swipe_steps=0,
            sender=lambda event: None,
            virtual_screen=_VIRTUAL_SCREEN,
        )
    with pytest.raises(ValueError):
        Win32InputPort(
            sender=lambda event: None,
            virtual_screen=Rect(x=0, y=0, width=0, height=10),
        )
