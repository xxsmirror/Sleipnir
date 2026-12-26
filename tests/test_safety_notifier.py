"""core/safety.py 与 core/notifier.py 单元测试：全离线，注入假时钟/假热键/假端口/假 sender。"""

from __future__ import annotations

import logging
from typing import Any

import pytest

from core.notifier import WebhookNotifier
from core.safety import SafetyGuard, SafetyStopError


class FakeClock:
    def __init__(self) -> None:
        self.now = 100.0

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class FakeInputPort:
    def __init__(self, fail: bool = False) -> None:
        self.release_calls = 0
        self.fail = fail

    def release_all(self) -> None:
        self.release_calls += 1
        if self.fail:
            raise RuntimeError("input driver release failed")


# ---------------------------------------------------------------------------
# SafetyGuard
# ---------------------------------------------------------------------------


def test_kill_switch_triggers_stop_and_releases_inputs() -> None:
    guard = SafetyGuard(kill_switch_checker=lambda: True, clock=FakeClock())
    port = FakeInputPort()

    with pytest.raises(SafetyStopError, match="急停"):
        guard.check(port)

    assert port.release_calls == 1


def test_stuck_timeout_triggers_after_threshold_and_mark_progress_resets() -> None:
    clock = FakeClock()
    guard = SafetyGuard(
        max_stuck_seconds=60.0,
        kill_switch_checker=lambda: False,
        clock=clock,
    )
    port = FakeInputPort()

    clock.advance(59.0)
    guard.check(port)
    assert port.release_calls == 0

    clock.advance(1.0)  # 恰好 60.0 秒，尚未“超过”阈值
    guard.check(port)
    assert port.release_calls == 0

    clock.advance(0.5)  # 60.5 秒，超过阈值
    with pytest.raises(SafetyStopError, match="卡死"):
        guard.check(port)
    assert port.release_calls == 1

    # mark_progress 重新计时
    clock2 = FakeClock()
    guard2 = SafetyGuard(
        max_stuck_seconds=60.0,
        kill_switch_checker=lambda: False,
        clock=clock2,
    )
    port2 = FakeInputPort()
    clock2.advance(50.0)
    guard2.mark_progress()
    clock2.advance(50.0)
    guard2.check(port2)
    assert port2.release_calls == 0


def test_consecutive_errors_trigger_and_reset_errors() -> None:
    clock = FakeClock()
    guard = SafetyGuard(
        max_stuck_seconds=60.0,
        max_consecutive_errors=5,
        kill_switch_checker=lambda: False,
        clock=clock,
    )
    port = FakeInputPort()

    for _ in range(4):
        guard.record_error()
    guard.check(port)
    assert port.release_calls == 0

    guard.record_error()  # 第 5 次连续异常
    assert guard.consecutive_errors == 5
    with pytest.raises(SafetyStopError, match="连续异常"):
        guard.check(port)
    assert port.release_calls == 1

    # reset_errors 清零后重新计数
    guard2 = SafetyGuard(
        max_stuck_seconds=60.0,
        max_consecutive_errors=5,
        kill_switch_checker=lambda: False,
        clock=FakeClock(),
    )
    port2 = FakeInputPort()
    for _ in range(4):
        guard2.record_error()
    guard2.reset_errors()
    for _ in range(4):
        guard2.record_error()
    guard2.check(port2)
    assert port2.release_calls == 0


@pytest.mark.parametrize("trigger", ["kill", "stuck", "errors"])
def test_all_three_triggers_release_all_before_raise(trigger: str) -> None:
    clock = FakeClock()
    guard = SafetyGuard(
        max_stuck_seconds=10.0,
        max_consecutive_errors=2,
        kill_switch_checker=lambda: trigger == "kill",
        clock=clock,
    )
    port = FakeInputPort()
    if trigger == "stuck":
        clock.advance(11.0)
    elif trigger == "errors":
        guard.record_error()
        guard.record_error()

    with pytest.raises(SafetyStopError):
        guard.check(port)

    assert port.release_calls == 1


@pytest.mark.parametrize("trigger", ["kill", "stuck", "errors"])
def test_release_all_failure_does_not_mask_safety_stop(trigger: str) -> None:
    clock = FakeClock()
    guard = SafetyGuard(
        max_stuck_seconds=10.0,
        max_consecutive_errors=2,
        kill_switch_checker=lambda: trigger == "kill",
        clock=clock,
    )
    port = FakeInputPort(fail=True)
    if trigger == "stuck":
        clock.advance(11.0)
    elif trigger == "errors":
        guard.record_error()
        guard.record_error()

    with pytest.raises(SafetyStopError):
        guard.check(port)

    assert port.release_calls == 1


def test_check_without_input_port_still_raises() -> None:
    guard = SafetyGuard(kill_switch_checker=lambda: True, clock=FakeClock())
    with pytest.raises(SafetyStopError):
        guard.check(None)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_stuck_seconds": 0},
        {"max_stuck_seconds": -1.0},
        {"max_consecutive_errors": 0},
        {"max_consecutive_errors": 1.5},
        {"max_consecutive_errors": True},
    ],
)
def test_invalid_guard_params_raise(kwargs: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        SafetyGuard(kill_switch_checker=lambda: False, clock=FakeClock(), **kwargs)


# ---------------------------------------------------------------------------
# WebhookNotifier
# ---------------------------------------------------------------------------


def _fake_sender(
    calls: list[tuple[str, dict[str, Any], float]],
):
    def sender(url: str, payload: dict[str, Any], timeout_sec: float) -> None:
        calls.append((url, payload, timeout_sec))

    return sender


def test_notify_sends_payload_and_returns_true() -> None:
    calls: list[tuple[str, dict[str, Any], float]] = []
    notifier = WebhookNotifier(
        webhook_url="https://example.invalid/hook",
        timeout_sec=2.5,
        sender=_fake_sender(calls),
    )

    ok = notifier.notify("急停", "F12 被按下", {"target": "torchlight2"})

    assert ok is True
    assert calls == [
        (
            "https://example.invalid/hook",
            {"title": "急停", "message": "F12 被按下", "extra": {"target": "torchlight2"}},
            2.5,
        )
    ]


def test_notify_without_extra_omits_extra_field() -> None:
    calls: list[tuple[str, dict[str, Any], float]] = []
    notifier = WebhookNotifier(
        webhook_url="https://example.invalid/hook", sender=_fake_sender(calls)
    )

    assert notifier.notify("标题", "内容") is True
    assert calls[0][1] == {"title": "标题", "message": "内容"}


@pytest.mark.parametrize("url", [None, "", "   "])
def test_notify_without_webhook_url_returns_false_without_sending(url: str | None) -> None:
    calls: list[tuple[str, dict[str, Any], float]] = []
    notifier = WebhookNotifier(webhook_url=url, sender=_fake_sender(calls))

    assert notifier.notify("标题", "内容") is False
    assert calls == []


def test_notify_sender_exception_is_logged_and_swallowed(
    caplog: pytest.LogCaptureFixture,
) -> None:
    def broken_sender(url: str, payload: dict[str, Any], timeout_sec: float) -> None:
        raise OSError("network unreachable")

    notifier = WebhookNotifier(
        webhook_url="https://example.invalid/hook", sender=broken_sender
    )

    with caplog.at_level(logging.WARNING, logger="core.notifier"):
        result = notifier.notify("标题", "内容")

    assert result is False
    assert any("发送失败" in record.getMessage() for record in caplog.records)