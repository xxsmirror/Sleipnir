"""基于 runner_hybrid 的《火炬之光2》探索决策层：喝药、脱困与寻路规则 + 调试叠加。"""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Any

import cv2
import numpy as np

from capabilities.runner_hybrid import (
    MacroState,
    PriorityArbiter,
    PriorityRule,
    TickContext,
)
from contracts import ActionRecord, Detection, Frame, Point, Rect
from targets.torchlight2.sensors import MinimapAnalyzer, VisitGrid, estimate_hp_ratio


def _init_state_data(data: dict[str, Any], analyzer: MinimapAnalyzer) -> None:
    """补齐首帧必需的 state_data 键，避免规则间互相假设存在。"""
    defaults: dict[str, Any] = {
        "hp_ratio": 0.0, "last_rule": None, "last_sector": None, "target": None,
        "blocked_sectors": {}, "stuck_frames": 0, "has_move_action": False,
        "last_potion_ms": None, "mm": None, "last_actions": [], "dry_run": False,
        "minimap_center": Point(x=analyzer.center[0], y=analyzer.center[1]),
        "minimap_inner_radius": analyzer.inner_radius,
        "minimap_frontier_radius": analyzer.frontier_split_radius,
        "minimap_player_mask_radius": analyzer.player_mask_radius,
        "move_origin": analyzer.move_origin,
    }
    for key, value in defaults.items():
        data.setdefault(key, value)
    if "visit_grid" not in data:
        data["visit_grid"] = VisitGrid(cell_px=analyzer.breadcrumb_cell_px)


def build_explore_states(
    cfg: dict[str, Any],
    analyzer: MinimapAnalyzer,
) -> dict[str, MacroState]:
    """构建单宏观状态 explore 及其三条优先级规则，返回 {state_name: MacroState}。"""
    orb_raw = cfg["hp_orb_roi"]
    orb_roi = Rect(
        x=int(orb_raw[0]),
        y=int(orb_raw[1]),
        width=int(orb_raw[2]),
        height=int(orb_raw[3]),
    )
    hp_threshold = float(cfg["hp_potion_threshold"])
    potion_key = str(cfg["hp_potion_key"])
    cooldown_ms = int(round(float(cfg["hp_potion_cooldown_sec"]) * 1000.0))
    hp_hsv_kwargs: dict[str, int] = {
        "hue_low": int(cfg["hp_hue_low"]),
        "hue_high": int(cfg["hp_hue_high"]),
        "min_saturation": int(cfg["hp_min_saturation"]),
        "min_value": int(cfg["hp_min_value"]),
    }
    stuck_shift_px = float(cfg["stuck_shift_px"])
    stuck_trigger_frames = int(cfg["stuck_trigger_frames"])
    blocked_ttl = int(cfg["blocked_angle_ttl_ticks"])

    def record_action(ctx: TickContext, action: str, params: dict[str, Any]) -> None:
        """记录当帧刚执行的动作，供调试图与黑匣子审计使用。"""
        dry_run = bool(ctx.state_data.get("dry_run", False))
        record = ActionRecord(ctx.frame.timestamp_ms, action, params, dry_run)
        ctx.state_data["last_actions"].append(record)

    def ensure_frame_state(ctx: TickContext) -> None:
        """每帧懒计算一次血量、小地图掩膜、位移与卡墙计数，供本帧各规则共享。"""
        data = ctx.state_data
        _init_state_data(data, analyzer)
        frame_key = (ctx.frame.frame_id, ctx.frame.timestamp_ms)
        if data.get("_frame_key") == frame_key:
            return
        data["_frame_key"] = frame_key
        data["last_actions"] = []
        blocked = data["blocked_sectors"]
        data["blocked_sectors"] = {
            sector: remain - 1 for sector, remain in blocked.items() if remain - 1 > 0
        }
        data["hp_ratio"] = estimate_hp_ratio(ctx.frame, orb_roi, **hp_hsv_kwargs)
        mm = analyzer.crop_minimap(ctx.frame)
        prev_mm = data["mm"]
        if prev_mm is not None and data["has_move_action"]:
            dx, dy = analyzer.measure_shift_vector(prev_mm, mm)
            data["stuck_frames"] = (
                data["stuck_frames"] + 1 if math.hypot(dx, dy) < stuck_shift_px else 0
            )
            data["visit_grid"].update(-dx, -dy)
        else:
            data["stuck_frames"] = 0
        data["mm"] = mm

    def potion_when(ctx: TickContext) -> bool:
        ensure_frame_state(ctx)
        data = ctx.state_data
        last = data["last_potion_ms"]
        return data["hp_ratio"] < hp_threshold and (
            last is None or ctx.frame.timestamp_ms - last >= cooldown_ms
        )

    def potion_act(ctx: TickContext) -> str | None:
        data = ctx.state_data
        ctx.input_port.key_press(potion_key)
        record_action(ctx, "key_press", {"key": potion_key})
        ctx.safety.mark_progress()
        data["last_potion_ms"] = ctx.frame.timestamp_ms
        data["last_rule"] = "low_hp_potion"
        return None

    def escape_when(ctx: TickContext) -> bool:
        ensure_frame_state(ctx)
        data = ctx.state_data
        return data["has_move_action"] and data["stuck_frames"] >= stuck_trigger_frames

    def escape_act(ctx: TickContext) -> str | None:
        data = ctx.state_data
        blocked = data["blocked_sectors"]
        last_sector = data["last_sector"]
        current = 0 if last_sector is None else int(last_sector)
        count = analyzer.sector_count
        for offset in (-1, 0, 1):
            blocked[(current + offset) % count] = blocked_ttl
        sector, point, _ = analyzer.pick_move_target(
            data["mm"], current, blocked, visit_grid=data["visit_grid"]
        )
        ctx.input_port.click(point)
        record_action(ctx, "click", {"x": point.x, "y": point.y, "button": "left"})
        ctx.safety.mark_progress()
        data["stuck_frames"] = 0
        data["last_sector"] = sector
        data["target"] = point
        data["has_move_action"] = True
        data["last_rule"] = "unstuck_escape"
        return None

    def explore_when(ctx: TickContext) -> bool:
        ensure_frame_state(ctx)
        return True

    def explore_act(ctx: TickContext) -> str | None:
        data = ctx.state_data
        sector, point, _ = analyzer.pick_move_target(
            data["mm"], data["last_sector"], data["blocked_sectors"],
            visit_grid=data["visit_grid"],
        )
        ctx.input_port.click(point)
        record_action(ctx, "click", {"x": point.x, "y": point.y, "button": "left"})
        ctx.safety.mark_progress()
        data["last_sector"] = sector
        data["target"] = point
        data["has_move_action"] = True
        data["last_rule"] = "minimap_explore"
        return None

    arbiter = PriorityArbiter(
        [
            PriorityRule(name="low_hp_potion", priority=100, when=potion_when, act=potion_act),
            PriorityRule(name="unstuck_escape", priority=80, when=escape_when, act=escape_act),
            PriorityRule(name="minimap_explore", priority=10, when=explore_when, act=explore_act),
        ]
    )
    return {"explore": MacroState(name="explore", arbiter=arbiter)}


def draw_torchlight_debug(
    frame: Frame,
    detections: list[Detection],
    actions: list[ActionRecord],
    state_data: dict[str, Any],
) -> Frame:
    """在帧副本上绘制血量百分比、小地图圆环、移动方向箭头与命中规则名。"""
    image = frame.image
    if not isinstance(image, np.ndarray) or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("draw_torchlight_debug 需要 shape=(H, W, 3) 的 BGR ndarray")
    canvas = image.copy()
    hp = float(state_data.get("hp_ratio", 0.0))
    rule = state_data.get("last_rule") or "-"
    header = f"HP {hp * 100:5.1f}% rule={rule} actions={len(actions)}"
    cv2.putText(canvas, header, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(canvas, header, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    grid = state_data.get("visit_grid")
    visited_line = f"visited={grid.visited_cells if grid is not None else 0}"
    cv2.putText(canvas, visited_line, (10, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(canvas, visited_line, (10, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    center = state_data.get("minimap_center")
    if center is not None:
        cx, cy = int(center.x), int(center.y)
        inner = state_data.get("minimap_inner_radius")
        if inner is not None:
            cv2.circle(canvas, (cx, cy), int(inner), (0, 255, 255), 1)
        frontier = state_data.get("minimap_frontier_radius")
        if frontier is not None:
            radius = int(frontier)
            for step in range(0, 360, 30):  # 细黄虚线圆环：标出近远圈切分半径
                cv2.ellipse(canvas, (cx, cy), (radius, radius), 0, step, step + 15, (0, 255, 255), 1)
        player = state_data.get("minimap_player_mask_radius")
        if player is not None:
            cv2.circle(canvas, (cx, cy), int(player), (0, 200, 0), 1)
    origin = state_data.get("move_origin")
    target = state_data.get("target")
    if origin is not None and target is not None:
        start = (int(origin.x), int(origin.y))
        end = (int(target.x), int(target.y))
        cv2.arrowedLine(canvas, start, end, (0, 255, 0), 2, cv2.LINE_AA, 0, 0.2)
        cv2.circle(canvas, end, 5, (0, 0, 255), 2)
    for det in detections:
        box = det.box
        cv2.rectangle(
            canvas,
            (int(box.x), int(box.y)),
            (int(box.x + box.width - 1), int(box.y + box.height - 1)),
            (255, 0, 255),
            1,
        )
    return replace(frame, image=canvas)
