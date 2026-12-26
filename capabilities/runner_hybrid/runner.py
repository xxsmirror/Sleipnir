"""实时 ARPG 混合调度器：外层宏观状态机 + 内层帧级优先级仲裁（纯标准库 + contracts/core）。"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from contracts import ActionRecord, Detection, Detector, Frame, FrameSource, InputPort
from core.blackbox import Blackbox
from core.notifier import WebhookNotifier
from core.safety import SafetyGuard, SafetyStopError

logger = logging.getLogger(__name__)

EXIT_COMPLETED = "completed"
EXIT_SAFETY_STOP = "safety_stop"

FrameAnnotator = Callable[[Frame, list[Detection], list[ActionRecord]], Frame]


@dataclass
class TickContext:
    """单帧决策上下文：由 HybridRunner 每帧构造并传给规则、状态 step 与钩子。"""

    frame: Frame
    detections: list[Detection]
    input_port: InputPort
    blackbox: Blackbox
    safety: SafetyGuard
    state_data: dict[str, Any]
    state_name: str


@dataclass(frozen=True)
class PriorityRule:
    """内层帧级规则：priority 越大越优先，act 返回 None 保持状态或返回目标状态名。"""

    name: str
    priority: int
    when: Callable[[TickContext], bool]
    act: Callable[[TickContext], str | None]

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError(f"规则 name 必须是非空字符串，实际为 {self.name!r}")
        if type(self.priority) is not int:
            raise ValueError(f"规则 {self.name} 的 priority 必须是整数，实际为 {self.priority!r}")
        if not callable(self.when) or not callable(self.act):
            raise ValueError(f"规则 {self.name} 的 when 与 act 必须是可调用对象")


class PriorityArbiter:
    """内层优先级仲裁器：每帧按 priority 降序检查，命中首条满足条件的规则即执行。"""

    def __init__(self, rules: list[PriorityRule] | None = None) -> None:
        self._rules: list[PriorityRule] = []
        for rule in rules or []:
            self.add_rule(rule)

    @property
    def rules(self) -> tuple[PriorityRule, ...]:
        return tuple(self._rules)

    def add_rule(self, rule: PriorityRule) -> None:
        if not isinstance(rule, PriorityRule):
            raise ValueError(f"rule 必须是 PriorityRule，实际为 {type(rule).__name__}")
        if any(existing.name == rule.name for existing in self._rules):
            raise ValueError(f"规则名重复：{rule.name!r}")
        self._rules.append(rule)
        # 稳定排序：仅按 priority 降序，同优先级保持注册顺序
        self._rules.sort(key=lambda item: item.priority, reverse=True)

    def step(self, ctx: TickContext) -> tuple[str | None, str | None]:
        """返回 (命中的规则名, 切换目标状态名)；无规则命中返回 (None, None)。"""
        for rule in self._rules:
            if not rule.when(ctx):
                continue
            target = _validate_target(rule.act(ctx), f"规则 {rule.name} 的 act")
            return rule.name, target
        return None, None


def _validate_target(target: Any, source: str) -> str | None:
    if target is None:
        return None
    if not isinstance(target, str) or not target.strip():
        raise ValueError(f"{source} 必须返回非空状态名字符串或 None，实际为 {target!r}")
    return target


@dataclass
class MacroState:
    """外层宏观状态：arbiter 驱动标准规则流，自定义 step 回调可完全接管每帧决策。"""

    name: str
    on_enter: Callable[[TickContext], None] | None = None
    on_exit: Callable[[TickContext], None] | None = None
    arbiter: PriorityArbiter | None = None
    step: Callable[[TickContext], str | None] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError(f"状态 name 必须是非空字符串，实际为 {self.name!r}")
        for hook_name in ("on_enter", "on_exit", "step"):
            hook = getattr(self, hook_name)
            if hook is not None and not callable(hook):
                raise ValueError(f"状态 {self.name} 的 {hook_name} 必须是可调用对象或 None")
        if self.arbiter is not None and not isinstance(self.arbiter, PriorityArbiter):
            raise ValueError(f"状态 {self.name} 的 arbiter 必须是 PriorityArbiter 或 None")
        if self.arbiter is None and self.step is None:
            raise ValueError(f"状态 {self.name} 必须提供 arbiter 或 step 之一")

    def run_tick(self, ctx: TickContext) -> tuple[str | None, str | None]:
        """执行本帧决策，返回 (命中规则名, 切换目标状态名)。"""
        if self.step is not None:
            target = _validate_target(self.step(ctx), f"状态 {self.name} 的 step")
            return None, target
        assert self.arbiter is not None
        return self.arbiter.step(ctx)


class HybridRunner:
    """混合调度器：grab 帧 → 全量检测 → 宏观状态决策 → 黑匣子 → 安全护栏。"""

    def __init__(
        self,
        initial_state: str,
        states: dict[str, MacroState],
        frame_source: FrameSource,
        detectors: list[Detector],
        input_port: InputPort,
        safety: SafetyGuard,
        blackbox: Blackbox,
        notifier: WebhookNotifier | None = None,
        frame_annotator: FrameAnnotator | None = None,
    ) -> None:
        if not states:
            raise ValueError("states 不能为空")
        for key, state in states.items():
            if not isinstance(state, MacroState):
                raise ValueError(f"states[{key!r}] 必须是 MacroState")
            if key != state.name:
                raise ValueError(
                    f"states 键 {key!r} 与 MacroState.name {state.name!r} 不一致"
                )
        if initial_state not in states:
            raise ValueError(f"initial_state {initial_state!r} 不在 states 中")
        if frame_annotator is not None and not callable(frame_annotator):
            raise ValueError("frame_annotator 必须是可调用对象或 None")
        self.initial_state = initial_state
        self.states = dict(states)
        self.frame_source = frame_source
        self.detectors = list(detectors)
        self.input_port = input_port
        self.safety = safety
        self.blackbox = blackbox
        self.notifier = notifier
        self.frame_annotator = frame_annotator
        self._current_state = initial_state
        self._state_data: dict[str, Any] = {}

    @property
    def current_state(self) -> str:
        return self._current_state

    @property
    def state_data(self) -> dict[str, Any]:
        return self._state_data

    def run(self, max_ticks: int | None = None) -> str:
        """运行主循环并返回退出原因：completed（帧源耗尽或达到 max_ticks）或 safety_stop。

        无论正常结束还是异常退出，finally 均保证调用 input_port.release_all() 与
        frame_source.close()；SafetyStopError 会落盘黑匣子并发送告警。
        """
        if max_ticks is not None and (type(max_ticks) is not int or max_ticks <= 0):
            raise ValueError(f"max_ticks 必须是正整数或 None，实际为 {max_ticks!r}")
        exit_reason = EXIT_COMPLETED
        ticks = 0
        entered = False
        try:
            while max_ticks is None or ticks < max_ticks:
                frame = self.frame_source.grab()
                detections: list[Detection] = []
                for detector in self.detectors:
                    detections.extend(detector.detect(frame))
                ctx = TickContext(
                    frame=frame,
                    detections=detections,
                    input_port=self.input_port,
                    blackbox=self.blackbox,
                    safety=self.safety,
                    state_data=self._state_data,
                    state_name=self._current_state,
                )
                if not entered:
                    self._call_hook(self.states[self._current_state].on_enter, ctx)
                    entered = True
                decision_state = self._current_state
                rule_name, target = self.states[decision_state].run_tick(ctx)
                transitioned: str | None = None
                if target is not None and target != decision_state:
                    transitioned = self._transition(ctx, target)
                self._push_blackbox(
                    frame, detections, decision_state, rule_name, transitioned
                )
                ticks += 1
                self.safety.check(self.input_port)
        except StopIteration:
            logger.info(
                "帧源耗尽，主循环正常结束（ticks=%d，state=%s）",
                ticks,
                self._current_state,
            )
        except SafetyStopError as exc:
            exit_reason = EXIT_SAFETY_STOP
            logger.error(
                "触发安全停机：%s（ticks=%d，state=%s）",
                exc,
                ticks,
                self._current_state,
            )
            self._dump_and_notify(exc, ticks)
        finally:
            try:
                self.input_port.release_all()
            except Exception as release_exc:  # 释放失败只记日志，绝不掩盖主流程结果
                logger.warning("退出时 input_port.release_all() 失败：%s", release_exc)
            try:
                self.frame_source.close()
            except Exception as close_exc:
                logger.warning("退出时 frame_source.close() 失败：%s", close_exc)
        return exit_reason

    def _transition(self, ctx: TickContext, target: str) -> str:
        if target not in self.states:
            raise ValueError(f"规则请求切换到未注册状态：{target!r}")
        old_state = self.states[self._current_state]
        self._call_hook(old_state.on_exit, ctx)
        self._current_state = target
        ctx.state_name = target
        self._call_hook(self.states[target].on_enter, ctx)
        logger.info("宏观状态切换：%s -> %s", old_state.name, target)
        return target

    @staticmethod
    def _call_hook(
        hook: Callable[[TickContext], None] | None, ctx: TickContext
    ) -> None:
        if hook is not None:
            hook(ctx)

    def _push_blackbox(
        self,
        frame: Frame,
        detections: list[Detection],
        state_name: str,
        rule_name: str | None,
        transitioned: str | None,
    ) -> None:
        parts = [f"state={state_name}"]
        if rule_name is not None:
            parts.append(f"rule={rule_name}")
        if transitioned is not None:
            parts.append(f"transition={transitioned}")
        pushed_frame = frame
        if self.frame_annotator is not None:
            try:
                pushed_frame = self.frame_annotator(frame, detections, [])
            except Exception as annotate_exc:  # 标注失败降级为原帧，不影响决策与安全护栏
                logger.warning("frame_annotator 标注失败（降级使用原帧）：%s", annotate_exc)
                pushed_frame = frame
        self.blackbox.push(pushed_frame, detections=detections, note=" ".join(parts))

    def _dump_and_notify(self, exc: SafetyStopError, ticks: int) -> None:
        try:
            dump_path = self.blackbox.dump("safety_stop")
            logger.info("安全停机黑匣子已落盘：%s", dump_path)
        except Exception as dump_exc:
            logger.error("安全停机黑匣子落盘失败：%s", dump_exc)
        if self.notifier is None:
            return
        try:
            self.notifier.notify(
                title="Sleipnir 安全停机",
                message=str(exc),
                extra={"state": self._current_state, "ticks": ticks},
            )
        except Exception as notify_exc:  # notifier 理论上不抛异常，此处兜底不影响退出
            logger.warning("安全停机通知发送失败：%s", notify_exc)
