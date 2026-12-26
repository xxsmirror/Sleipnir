"""Slice 2B 测试：runner_hybrid 两层调度、优先级抢占、状态切换与安全停机（全离线）。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from capabilities.runner_hybrid import (
    EXIT_COMPLETED,
    EXIT_SAFETY_STOP,
    HybridRunner,
    MacroState,
    PriorityArbiter,
    PriorityRule,
    TickContext,
)
from contracts import Detection, Frame, Point, Rect
from core.blackbox import Blackbox
from core.notifier import WebhookNotifier
from core.safety import SafetyGuard


class _ListFrameSource:
    """确定性帧源：依次吐出给定 frame_id 的帧，耗尽后抛 StopIteration。"""

    def __init__(self, frame_ids: list[int]) -> None:
        self._pending = [self._make_frame(frame_id) for frame_id in frame_ids]
        self.closed = False
        self.grab_count = 0

    @staticmethod
    def _make_frame(frame_id: int) -> Frame:
        return Frame(
            frame_id=frame_id,
            timestamp_ms=frame_id * 10,
            width=64,
            height=48,
            image=np.zeros((48, 64, 3), dtype=np.uint8),
            source="test",
        )

    def grab(self) -> Frame:
        if not self._pending:
            raise StopIteration("测试帧源已耗尽")
        self.grab_count += 1
        return self._pending.pop(0)

    def close(self) -> None:
        self.closed = True


class _RecordingInputPort:
    """离线输入端口：只记录调用次数，绝不触碰真实鼠键。"""

    def __init__(self) -> None:
        self.release_calls = 0
        self.actions: list[str] = []

    def move(self, p: Point) -> None:
        self.actions.append(f"move({p.x},{p.y})")

    def click(self, p: Point, button: str = "left") -> None:
        self.actions.append(f"click({p.x},{p.y},{button})")

    def swipe(self, start: Point, end: Point, duration_ms: int = 200) -> None:
        self.actions.append("swipe")

    def key_press(self, key: str, hold_ms: int = 50) -> None:
        self.actions.append(f"key_press({key})")

    def release_all(self) -> None:
        self.release_calls += 1


class _DoorDetector:
    """仅在 frame_id == 1 时返回一个门检测框的假检测器。"""

    def detect(self, frame: Frame, roi: Rect | None = None) -> list[Detection]:
        if frame.frame_id != 1:
            return []
        return [
            Detection(
                label="door",
                confidence=0.9,
                box=Rect(x=10, y=10, width=20, height=20),
                source="fake",
            )
        ]


def test_priority_arbiter_preempts_low_priority_pathfinding(tmp_path: Path) -> None:
    executed: list[str] = []
    source = _ListFrameSource([1, 2])
    port = _RecordingInputPort()
    blackbox = Blackbox(capacity=4, dump_dir=tmp_path / "dumps")
    safety = SafetyGuard(kill_switch_checker=lambda: False, clock=lambda: 0.0)

    def heal_act(ctx: TickContext) -> str | None:
        executed.append("heal")
        return None

    def pathfind_act(ctx: TickContext) -> str | None:
        executed.append("pathfind")
        return None

    arbiter = PriorityArbiter(
        [
            PriorityRule(
                name="pathfind",
                priority=10,
                when=lambda ctx: True,
                act=pathfind_act,
            ),
            PriorityRule(
                name="heal",
                priority=100,
                when=lambda ctx: ctx.frame.frame_id == 1,
                act=heal_act,
            ),
        ]
    )
    runner = HybridRunner(
        initial_state="combat",
        states={"combat": MacroState(name="combat", arbiter=arbiter)},
        frame_source=source,
        detectors=[_DoorDetector()],
        input_port=port,
        safety=safety,
        blackbox=blackbox,
    )

    # 帧源耗尽触发 StopIteration 属于正常结束
    assert runner.run() == EXIT_COMPLETED
    # 第 1 帧两条规则同时满足，仅高优先级“喝药保命”执行；第 2 帧才轮到“寻路”
    assert executed == ["heal", "pathfind"]
    assert port.release_calls == 1
    assert source.closed is True


def test_priority_arbiter_returns_rule_name_and_target_state(tmp_path: Path) -> None:
    ctx = TickContext(
        frame=Frame(
            frame_id=1,
            timestamp_ms=0,
            width=8,
            height=8,
            image=None,
            source="test",
        ),
        detections=[],
        input_port=_RecordingInputPort(),
        blackbox=Blackbox(capacity=1, dump_dir=tmp_path / "dumps"),
        safety=SafetyGuard(kill_switch_checker=lambda: False),
        state_data={},
        state_name="combat",
    )
    triggered = {"high": False}
    arbiter = PriorityArbiter(
        [
            PriorityRule(
                name="pathfind",
                priority=1,
                when=lambda c: True,
                act=lambda c: "explore",
            ),
            PriorityRule(
                name="escape",
                priority=99,
                when=lambda c: triggered["high"],
                act=lambda c: "stay_alive",
            ),
        ]
    )
    assert arbiter.step(ctx) == ("pathfind", "explore")
    triggered["high"] = True
    assert arbiter.step(ctx) == ("escape", "stay_alive")

    with_duplicate = PriorityArbiter()
    with_duplicate.add_rule(
        PriorityRule(name="heal", priority=1, when=lambda c: True, act=lambda c: None)
    )
    with pytest.raises(ValueError):
        with_duplicate.add_rule(
            PriorityRule(
                name="heal", priority=2, when=lambda c: True, act=lambda c: None
            )
        )


def test_macro_state_transition_runs_exit_and_enter_hooks(tmp_path: Path) -> None:
    trace: list[str] = []
    source = _ListFrameSource([1, 2])
    port = _RecordingInputPort()
    blackbox = Blackbox(capacity=8, dump_dir=tmp_path / "dumps")
    safety = SafetyGuard(kill_switch_checker=lambda: False, clock=lambda: 0.0)

    def enter_dungeon_act(ctx: TickContext) -> str | None:
        trace.append(f"exploring:rule:{ctx.frame.frame_id}")
        return "in_dungeon"

    exploring = MacroState(
        name="exploring",
        on_enter=lambda ctx: trace.append(f"exploring:enter:{ctx.frame.frame_id}"),
        on_exit=lambda ctx: trace.append(f"exploring:exit:{ctx.frame.frame_id}"),
        arbiter=PriorityArbiter(
            [
                PriorityRule(
                    name="enter_dungeon",
                    priority=50,
                    when=lambda ctx: any(
                        det.label == "door" for det in ctx.detections
                    ),
                    act=enter_dungeon_act,
                )
            ]
        ),
    )

    def dungeon_step(ctx: TickContext) -> str | None:
        trace.append(f"in_dungeon:step:{ctx.frame.frame_id}:{ctx.state_name}")
        ctx.state_data["dungeon_ticks"] = ctx.state_data.get("dungeon_ticks", 0) + 1
        return None

    in_dungeon = MacroState(
        name="in_dungeon",
        on_enter=lambda ctx: trace.append(f"in_dungeon:enter:{ctx.frame.frame_id}"),
        on_exit=lambda ctx: trace.append(f"in_dungeon:exit:{ctx.frame.frame_id}"),
        step=dungeon_step,
    )
    runner = HybridRunner(
        initial_state="exploring",
        states={"exploring": exploring, "in_dungeon": in_dungeon},
        frame_source=source,
        detectors=[_DoorDetector()],
        input_port=port,
        safety=safety,
        blackbox=blackbox,
    )

    assert runner.run(max_ticks=2) == EXIT_COMPLETED
    assert trace == [
        "exploring:enter:1",
        "exploring:rule:1",
        "exploring:exit:1",
        "in_dungeon:enter:1",
        # 下一帧进入新宏观状态逻辑
        "in_dungeon:step:2:in_dungeon",
    ]
    assert runner.current_state == "in_dungeon"
    assert runner.state_data["dungeon_ticks"] == 1
    assert source.closed is True
    assert port.release_calls == 1


def test_safety_stop_releases_dumps_and_notifies(tmp_path: Path) -> None:
    source = _ListFrameSource([1, 2, 3])
    port = _RecordingInputPort()
    dump_dir = tmp_path / "dumps"
    blackbox = Blackbox(capacity=5, dump_dir=dump_dir)
    safety = SafetyGuard(kill_switch_checker=lambda: True)
    sent: list[dict[str, Any]] = []

    def fake_sender(url: str, payload: dict[str, Any], timeout_sec: float) -> None:
        sent.append({"url": url, "payload": payload, "timeout_sec": timeout_sec})

    notifier = WebhookNotifier(
        webhook_url="http://127.0.0.1:9/hook",
        sender=fake_sender,
    )

    def pathfind_act(ctx: TickContext) -> str | None:
        return None

    runner = HybridRunner(
        initial_state="exploring",
        states={
            "exploring": MacroState(
                name="exploring",
                arbiter=PriorityArbiter(
                    [
                        PriorityRule(
                            name="pathfind",
                            priority=10,
                            when=lambda ctx: True,
                            act=pathfind_act,
                        )
                    ]
                ),
            )
        },
        frame_source=source,
        detectors=[],
        input_port=port,
        safety=safety,
        blackbox=blackbox,
        notifier=notifier,
    )

    assert runner.run(max_ticks=5) == EXIT_SAFETY_STOP
    # 首帧即触发急停，后续帧不再抓取
    assert source.grab_count == 1
    assert source.closed is True
    # SafetyGuard.check() 触发时释放一次 + runner finally 兜底释放一次
    assert port.release_calls == 2

    dump_dirs = [path for path in dump_dir.iterdir() if path.is_dir()]
    assert len(dump_dirs) == 1
    summary = json.loads(
        (dump_dirs[0] / "summary.json").read_text(encoding="utf-8")
    )
    assert summary["reason"] == "safety_stop"
    assert summary["total_pushed"] == 1
    assert summary["dumped_count"] == 1

    assert len(sent) == 1
    payload = sent[0]["payload"]
    assert "安全停机" in payload["title"]
    assert "急停热键" in payload["message"]
    assert payload["extra"]["state"] == "exploring"
    assert payload["extra"]["ticks"] == 1
