"""Windows 键鼠驱动：SendInput 绝对坐标 + 硬件扫描码（纯标准库 ctypes）。"""

from __future__ import annotations

import ctypes
import logging
import sys
import time
from collections.abc import Callable
from ctypes import wintypes
from dataclasses import dataclass

from contracts import Point, Rect
from core.viewport import Viewport, enable_dpi_awareness

logger = logging.getLogger(__name__)

_INPUT_MOUSE = 0
_INPUT_KEYBOARD = 1
_MOUSEEVENTF_MOVE = 0x0001
_MOUSEEVENTF_ABSOLUTE = 0x8000
_MOUSEEVENTF_VIRTUALDESK = 0x4000
_MOUSEEVENTF_WHEEL = 0x0800
_BUTTON_FLAGS: dict[str, tuple[int, int]] = {
    "left": (0x0002, 0x0004),
    "right": (0x0008, 0x0010),
    "middle": (0x0020, 0x0040),
}
_KEYEVENTF_EXTENDEDKEY = 0x0001
_KEYEVENTF_KEYUP = 0x0002
_KEYEVENTF_SCANCODE = 0x0008
_MAPVK_VK_TO_VSC = 0
_SM_XVIRTUALSCREEN = 76
_SM_YVIRTUALSCREEN = 77
_SM_CXVIRTUALSCREEN = 78
_SM_CYVIRTUALSCREEN = 79

_KEY_SPECS: dict[str, tuple[int, bool]] = {
    "space": (0x20, False),
    "enter": (0x0D, False),
    "esc": (0x1B, False),
    "tab": (0x09, False),
    "backspace": (0x08, False),
    "shift": (0x10, False),
    "ctrl": (0x11, False),
    "alt": (0x12, False),
    "delete": (0x2E, True),
    "up": (0x26, True),
    "down": (0x28, True),
    "left": (0x25, True),
    "right": (0x27, True),
}
_KEY_SPECS.update(
    {chr(code).lower(): (code, False) for code in range(ord("A"), ord("Z") + 1)}
)
_KEY_SPECS.update({str(digit): (ord(str(digit)), False) for digit in range(10)})
_KEY_SPECS.update({f"f{index}": (0x6F + index, False) for index in range(1, 13)})
_KEY_ALIASES = {"return": "enter", "escape": "esc", "control": "ctrl"}

_ULONG_PTR = ctypes.c_size_t


class _MOUSEINPUT(ctypes.Structure):
    _fields_ = [
        ("dx", wintypes.LONG),
        ("dy", wintypes.LONG),
        ("mouseData", wintypes.DWORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", _ULONG_PTR),
    ]


class _KEYBDINPUT(ctypes.Structure):
    _fields_ = [
        ("wVk", wintypes.WORD),
        ("wScan", wintypes.WORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", _ULONG_PTR),
    ]


class _HARDWAREINPUT(ctypes.Structure):
    _fields_ = [
        ("uMsg", wintypes.DWORD),
        ("wParamL", wintypes.WORD),
        ("wParamH", wintypes.WORD),
    ]


class _INPUTUNION(ctypes.Union):
    _fields_ = [("mi", _MOUSEINPUT), ("ki", _KEYBDINPUT), ("hi", _HARDWAREINPUT)]


class _INPUT(ctypes.Structure):
    _fields_ = [("type", wintypes.DWORD), ("union", _INPUTUNION)]


@dataclass(frozen=True)
class InputEvent:
    """可注入的结构化底层输入事件，便于离线精确断言。"""

    kind: str  # "mouse_move" | "mouse_button" | "key"
    norm_x: int | None = None
    norm_y: int | None = None
    physical_x: int | None = None
    physical_y: int | None = None
    button: str | None = None
    key: str | None = None
    pressed: bool | None = None
    vk: int | None = None
    scan_code: int | None = None
    extended: bool = False
    wheel_delta: int | None = None


_user32: ctypes.WinDLL | None = None


def _get_user32() -> ctypes.WinDLL:
    global _user32
    if sys.platform != "win32":
        raise RuntimeError("Win32InputPort 仅支持 Windows 平台")
    if _user32 is None:
        user32 = ctypes.WinDLL("user32", use_last_error=True)
        user32.SendInput.argtypes = [wintypes.UINT, ctypes.POINTER(_INPUT), ctypes.c_int]
        user32.SendInput.restype = wintypes.UINT
        user32.MapVirtualKeyW.argtypes = [wintypes.UINT, wintypes.UINT]
        user32.MapVirtualKeyW.restype = wintypes.UINT
        user32.GetSystemMetrics.argtypes = [ctypes.c_int]
        user32.GetSystemMetrics.restype = ctypes.c_int
        _user32 = user32
    return _user32


def _vk_to_scan_code(vk: int) -> int:
    """通过 MapVirtualKeyW 将虚拟键码映射为硬件扫描码。"""
    scan_code = int(_get_user32().MapVirtualKeyW(vk, _MAPVK_VK_TO_VSC))
    if scan_code == 0:
        raise ValueError(f"MapVirtualKeyW 无法映射虚拟键码 0x{vk:02X}")
    return scan_code


def _send_input(inp: _INPUT) -> None:
    sent = _get_user32().SendInput(1, ctypes.byref(inp), ctypes.sizeof(_INPUT))
    if sent != 1:
        raise OSError(f"SendInput 失败，系统错误码：{ctypes.get_last_error()}")


def default_sender(event: InputEvent) -> None:
    """将结构化事件翻译为真实 SendInput 调用（单元测试严禁使用此默认发送器）。"""
    if event.kind == "mouse_move":
        inp = _INPUT(type=_INPUT_MOUSE)
        inp.union.mi = _MOUSEINPUT(
            dx=event.norm_x or 0,
            dy=event.norm_y or 0,
            mouseData=0,
            dwFlags=_MOUSEEVENTF_MOVE | _MOUSEEVENTF_ABSOLUTE | _MOUSEEVENTF_VIRTUALDESK,
            time=0,
            dwExtraInfo=0,
        )
    elif event.kind == "mouse_button":
        if event.button not in _BUTTON_FLAGS:
            raise ValueError(f"未知鼠标按键：{event.button!r}")
        down_flag, up_flag = _BUTTON_FLAGS[event.button]
        inp = _INPUT(type=_INPUT_MOUSE)
        inp.union.mi = _MOUSEINPUT(
            dx=0,
            dy=0,
            mouseData=0,
            dwFlags=down_flag if event.pressed else up_flag,
            time=0,
            dwExtraInfo=0,
        )
    elif event.kind == "mouse_wheel":
        if event.wheel_delta is None or event.wheel_delta == 0:
            raise ValueError(f"鼠标滚轮事件缺少合法 wheel_delta：{event.wheel_delta!r}")
        inp = _INPUT(type=_INPUT_MOUSE)
        inp.union.mi = _MOUSEINPUT(
            dx=0,
            dy=0,
            mouseData=event.wheel_delta & 0xFFFFFFFF,
            dwFlags=_MOUSEEVENTF_WHEEL,
            time=0,
            dwExtraInfo=0,
        )
    elif event.kind == "key":
        flags = _KEYEVENTF_SCANCODE
        if event.extended:
            flags |= _KEYEVENTF_EXTENDEDKEY
        if not event.pressed:
            flags |= _KEYEVENTF_KEYUP
        inp = _INPUT(type=_INPUT_KEYBOARD)
        inp.union.ki = _KEYBDINPUT(
            wVk=0,
            wScan=event.scan_code or 0,
            dwFlags=flags,
            time=0,
            dwExtraInfo=0,
        )
    else:
        raise ValueError(f"未知输入事件类型：{event.kind!r}")
    _send_input(inp)


def _query_virtual_screen() -> Rect:
    user32 = _get_user32()
    x = int(user32.GetSystemMetrics(_SM_XVIRTUALSCREEN))
    y = int(user32.GetSystemMetrics(_SM_YVIRTUALSCREEN))
    width = int(user32.GetSystemMetrics(_SM_CXVIRTUALSCREEN))
    height = int(user32.GetSystemMetrics(_SM_CYVIRTUALSCREEN))
    if width <= 0 or height <= 0:
        raise RuntimeError(f"虚拟桌面尺寸非法：{width}x{height}")
    return Rect(x=x, y=y, width=width, height=height)


def _normalize_axis(value: int, origin: int, extent: int) -> int:
    """物理屏幕坐标 -> [0, 65535] 虚拟桌面归一化绝对值。"""
    if extent <= 1:
        return 0
    normalized = int(round((value - origin) * 65535 / (extent - 1)))
    return max(0, min(65535, normalized))


class Win32InputPort:
    """真实 Windows 键鼠输入端口，实现 InputPort 协议。"""

    def __init__(
        self,
        viewport: Viewport | None = None,
        swipe_steps: int = 12,
        sender: Callable[[InputEvent], None] | None = None,
        virtual_screen: Rect | None = None,
    ) -> None:
        enable_dpi_awareness()
        if type(swipe_steps) is not int or swipe_steps <= 0:
            raise ValueError(f"swipe_steps 必须是正整数，实际为 {swipe_steps!r}")
        self.viewport = viewport
        self.swipe_steps = swipe_steps
        self._sender = sender if sender is not None else default_sender
        if virtual_screen is None:
            if sys.platform != "win32":
                raise RuntimeError("Win32InputPort 仅支持 Windows 平台")
            self._virtual_screen = _query_virtual_screen()
        else:
            if (
                not isinstance(virtual_screen, Rect)
                or virtual_screen.width <= 0
                or virtual_screen.height <= 0
            ):
                raise ValueError(f"virtual_screen 非法：{virtual_screen!r}")
            self._virtual_screen = virtual_screen
        self._pressed_buttons: set[str] = set()
        self._pressed_keys: set[str] = set()

    @property
    def pressed_buttons(self) -> frozenset[str]:
        return frozenset(self._pressed_buttons)

    @property
    def pressed_keys(self) -> frozenset[str]:
        return frozenset(self._pressed_keys)

    def _to_physical(self, p: Point) -> Point:
        if self.viewport is None:
            return Point(x=int(p.x), y=int(p.y))
        return self.viewport.logical_to_physical(p)

    def _emit_move_to(self, p: Point) -> None:
        physical = self._to_physical(p)
        vs = self._virtual_screen
        self._sender(
            InputEvent(
                kind="mouse_move",
                norm_x=_normalize_axis(physical.x, vs.x, vs.width),
                norm_y=_normalize_axis(physical.y, vs.y, vs.height),
                physical_x=physical.x,
                physical_y=physical.y,
            )
        )

    def _emit_button_state(self, button: str, pressed: bool) -> None:
        self._sender(
            InputEvent(kind="mouse_button", button=button, pressed=pressed)
        )
        if pressed:
            self._pressed_buttons.add(button)
        else:
            self._pressed_buttons.discard(button)

    def move(self, p: Point) -> None:
        """移动指针到逻辑画布像素点 p。"""
        self._emit_move_to(p)

    def click(self, p: Point, button: str = "left") -> None:
        """在逻辑画布像素点 p 执行按下并抬起，不移动时保持当前光标。"""
        if button not in _BUTTON_FLAGS:
            raise ValueError(f"不支持的鼠标按键 {button!r}，可选：left/right/middle")
        self._emit_move_to(p)
        self._emit_button_state(button, True)
        self._emit_button_state(button, False)

    def swipe(self, start: Point, end: Point, duration_ms: int = 200) -> None:
        """从 start 均匀滑动到 end，共 swipe_steps 步，总耗时 duration_ms。"""
        if type(duration_ms) is not int or duration_ms < 0:
            raise ValueError(f"duration_ms 必须是非负整数，实际为 {duration_ms!r}")
        self._emit_move_to(start)
        step_delay = duration_ms / 1000.0 / self.swipe_steps
        for index in range(1, self.swipe_steps + 1):
            t = index / self.swipe_steps
            point = Point(
                x=int(round(start.x + (end.x - start.x) * t)),
                y=int(round(start.y + (end.y - start.y) * t)),
            )
            self._emit_move_to(point)
            if step_delay > 0:
                time.sleep(step_delay)

    @staticmethod
    def _resolve_key(key: str) -> tuple[str, int, int, bool]:
        if not isinstance(key, str) or not key.strip():
            raise ValueError(f"key 必须是非空字符串，实际为 {key!r}")
        canonical = key.strip().lower()
        canonical = _KEY_ALIASES.get(canonical, canonical)
        if canonical not in _KEY_SPECS:
            raise ValueError(f"不支持的按键 {key!r}")
        vk, extended = _KEY_SPECS[canonical]
        return canonical, vk, _vk_to_scan_code(vk), extended

    def _emit_key_state(self, key: str, pressed: bool) -> None:
        canonical, vk, scan_code, extended = self._resolve_key(key)
        self._sender(
            InputEvent(
                kind="key",
                key=canonical,
                pressed=pressed,
                vk=vk,
                scan_code=scan_code,
                extended=extended,
            )
        )
        if pressed:
            self._pressed_keys.add(canonical)
        else:
            self._pressed_keys.discard(canonical)

    def key_press(self, key: str, hold_ms: int = 50) -> None:
        """按下按键 key，保持 hold_ms 毫秒后抬起。"""
        if type(hold_ms) is not int or hold_ms < 0:
            raise ValueError(f"hold_ms 必须是非负整数，实际为 {hold_ms!r}")
        self._emit_key_state(key, True)
        try:
            if hold_ms > 0:
                time.sleep(hold_ms / 1000.0)
        finally:
            self._emit_key_state(key, False)

    def hotkey(self, *keys: str) -> None:
        """依次按下组合键（如 ctrl+v），再按相反顺序全部抬起。"""
        if not keys:
            raise ValueError("hotkey 至少需要一个按键")
        resolved: list[str] = []
        for key in keys:
            canonical = self._resolve_key(key)[0]
            if canonical in resolved:
                raise ValueError(f"hotkey 存在重复按键：{key!r}")
            resolved.append(canonical)
        pressed: list[str] = []
        try:
            for canonical in resolved:
                self._emit_key_state(canonical, True)
                pressed.append(canonical)
        finally:
            for canonical in reversed(pressed):
                self._emit_key_state(canonical, False)

    def paste_shortcut(self) -> None:
        """发送 Ctrl+V 粘贴组合键。"""
        self.hotkey("ctrl", "v")

    def scroll(self, delta: int, point: Point | None = None) -> None:
        """发送鼠标滚轮事件；delta 为 Windows 滚轮步长（正向上、负向下）。"""
        if type(delta) is not int or delta == 0:
            raise ValueError(f"delta 必须是非零整数，实际为 {delta!r}")
        if point is not None:
            self._emit_move_to(point)
        self._sender(InputEvent(kind="mouse_wheel", wheel_delta=delta))

    def release_all(self) -> None:
        """向所有仍按下的鼠标键与键盘键补发抬起事件并清空状态，可重复调用。"""
        for button in sorted(self._pressed_buttons):
            try:
                self._sender(
                    InputEvent(kind="mouse_button", button=button, pressed=False)
                )
            except Exception as exc:
                logger.warning("release_all 释放鼠标按键 %s 失败：%s", button, exc)
        self._pressed_buttons.clear()
        for key in sorted(self._pressed_keys):
            try:
                canonical, vk, scan_code, extended = self._resolve_key(key)
                self._sender(
                    InputEvent(
                        kind="key",
                        key=canonical,
                        pressed=False,
                        vk=vk,
                        scan_code=scan_code,
                        extended=extended,
                    )
                )
            except Exception as exc:
                logger.warning("release_all 释放按键 %s 失败：%s", key, exc)
        self._pressed_keys.clear()
