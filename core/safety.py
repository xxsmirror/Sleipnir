"""全局紧急停止热键、卡死超时看门狗与连续异常熔断（仅标准库与 contracts）。"""

from __future__ import annotations

import ctypes
import logging
import sys
import time
from collections.abc import Callable

from contracts import InputPort

logger = logging.getLogger(__name__)

KILL_SWITCH_VK_F12 = 0x7B
_KEY_DOWN_MASK = 0x8000


class SafetyStopError(RuntimeError):
    """触发急停热键、卡死超时或连续异常超限，必须立即安全停机。"""


def default_kill_switch_checker() -> bool:
    """检测 F12 急停热键是否被按下；非 Windows 平台恒返回 False。"""
    if sys.platform != "win32":
        return False
    try:
        user32 = ctypes.windll.user32
        user32.GetAsyncKeyState.argtypes = [ctypes.c_int]
        user32.GetAsyncKeyState.restype = ctypes.c_short
        state = user32.GetAsyncKeyState(KILL_SWITCH_VK_F12)
    except (AttributeError, OSError, ctypes.ArgumentError):
        return False
    return bool(state & _KEY_DOWN_MASK)


class SafetyGuard:
    """安全护栏：主循环每次调用 check()，触发任一熔断条件即抛 SafetyStopError。"""

    def __init__(
        self,
        max_stuck_seconds: float = 60.0,
        max_consecutive_errors: int = 5,
        kill_switch_checker: Callable[[], bool] | None = None,
        clock: Callable[[], float] | None = None,
    ) -> None:
        if max_stuck_seconds <= 0:
            raise ValueError(
                f"max_stuck_seconds 必须大于 0，实际为 {max_stuck_seconds!r}"
            )
        if type(max_consecutive_errors) is not int or max_consecutive_errors <= 0:
            raise ValueError(
                "max_consecutive_errors 必须是正整数，"
                f"实际为 {max_consecutive_errors!r}"
            )
        self.max_stuck_seconds = float(max_stuck_seconds)
        self.max_consecutive_errors = max_consecutive_errors
        self._kill_switch_checker = kill_switch_checker or default_kill_switch_checker
        self._clock = clock or time.monotonic
        self._last_progress = self._clock()
        self._consecutive_errors = 0

    @property
    def consecutive_errors(self) -> int:
        return self._consecutive_errors

    def mark_progress(self) -> None:
        """主循环确认有实际进展时调用，重置卡死计时。"""
        self._last_progress = self._clock()

    def record_error(self) -> None:
        """记录一次连续异常。"""
        self._consecutive_errors += 1

    def reset_errors(self) -> None:
        """主循环恢复正常时清零连续异常计数。"""
        self._consecutive_errors = 0

    def check(self, input_port: InputPort | None = None) -> None:
        """检查三项熔断条件；触发时先确保 release_all 再抛 SafetyStopError。"""
        reason = self._trigger_reason()
        if reason is None:
            return
        self._release_inputs(input_port, reason)
        logger.error("SafetyGuard 触发安全停机：%s", reason)
        raise SafetyStopError(reason)

    def _trigger_reason(self) -> str | None:
        try:
            if self._kill_switch_checker():
                return "急停热键 F12 被按下"
        except Exception as exc:  # 热键检测失败按已触发处理，保守停机
            logger.warning("急停热键检测异常（%s），按已触发处理以保证安全", exc)
            return f"急停热键检测异常：{exc}"
        elapsed = self._clock() - self._last_progress
        if elapsed > self.max_stuck_seconds:
            return (
                f"画面卡死超时：已 {elapsed:.2f} 秒无进展"
                f"（阈值 {self.max_stuck_seconds:.2f} 秒）"
            )
        if self._consecutive_errors >= self.max_consecutive_errors:
            return (
                f"连续异常超限：已连续 {self._consecutive_errors} 次"
                f"（阈值 {self.max_consecutive_errors} 次）"
            )
        return None

    @staticmethod
    def _release_inputs(input_port: InputPort | None, reason: str) -> None:
        if input_port is None:
            return
        try:
            input_port.release_all()
        except Exception as exc:  # 释放失败只记日志，绝不掩盖停机信号
            logger.warning(
                "安全停机时 input_port.release_all() 失败（原因：%s）：%s",
                reason,
                exc,
            )