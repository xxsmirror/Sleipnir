"""Slice 3B 测试：火炬2 血量感知、小地图寻路、防卡墙与离线干跑（全离线、零真实输入）。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml

from capabilities.input_dryrun import DryRunInputPort, write_image_png
from capabilities.runner_hybrid import TickContext
from contracts import Frame, Point, Rect
from core.blackbox import Blackbox
from core.safety import SafetyGuard
from targets.torchlight2.app import run_torchlight2
from targets.torchlight2.sensors import MinimapAnalyzer, VisitGrid, estimate_hp_ratio
from targets.torchlight2.states import build_explore_states

_TARGET_DIR = Path(__file__).resolve().parents[1] / "targets" / "torchlight2"
_FRAME_W = 1280
_FRAME_H = 720


def _load_cfg() -> dict[str, Any]:
    data = yaml.safe_load((_TARGET_DIR / "config.yaml").read_text(encoding="utf-8"))
    assert isinstance(data, dict)
    return data


def _make_frame(image: np.ndarray, frame_id: int = 1) -> Frame:
    return Frame(
        frame_id=frame_id,
        timestamp_ms=frame_id * 100,
        width=int(image.shape[1]),
        height=int(image.shape[0]),
        image=image,
        source="test",
    )


def _fill_orb_full_hp(frame: np.ndarray, cfg: dict[str, Any]) -> None:
    x, y, width, height = cfg["hp_orb_roi"]
    frame[y : y + height, x : x + width] = (0, 0, 255)


def _make_floor_minimap_frame(
    cfg: dict[str, Any], sectors: tuple[int, ...] = (0,)
) -> np.ndarray:
    """合成指定扇区（默认仅右侧 sector 0）为已探索地板的小地图帧。"""
    frame = np.zeros((_FRAME_H, _FRAME_W, 3), dtype=np.uint8)
    center_x, center_y = cfg["minimap_center"]
    inner = cfg["minimap_inner_radius"]
    player = cfg["minimap_player_mask_radius"]
    ring_margin = cfg["minimap_ring_margin"]
    ys, xs = np.indices((_FRAME_H, _FRAME_W), dtype=np.float32)
    dx = xs - center_x
    dy = ys - center_y
    radius = np.sqrt(dx * dx + dy * dy)
    angle = np.arctan2(dy, dx)
    angle = np.where(angle < 0.0, angle + 2.0 * np.pi, angle)
    sector_ids = np.floor(angle / (2.0 * np.pi / cfg["sector_count"])).astype(int)
    in_annulus = (radius >= player + 1) & (radius <= inner - ring_margin - 1)
    frame[in_annulus & np.isin(sector_ids, list(sectors))] = (150, 150, 150)
    return frame


def _make_healthy_floor_frame(cfg: dict[str, Any]) -> np.ndarray:
    frame = _make_floor_minimap_frame(cfg)
    _fill_orb_full_hp(frame, cfg)
    return frame


def test_estimate_hp_ratio_hand_calculated() -> None:
    cfg = _load_cfg()
    roi = cfg["hp_orb_roi"]
    orb = Rect(x=roi[0], y=roi[1], width=roi[2], height=roi[3])

    full = np.zeros((_FRAME_H, _FRAME_W, 3), dtype=np.uint8)
    _fill_orb_full_hp(full, cfg)
    assert estimate_hp_ratio(_make_frame(full), orb) >= 0.95

    half = np.zeros((_FRAME_H, _FRAME_W, 3), dtype=np.uint8)
    mid_y = orb.y + orb.height // 2
    half[mid_y : orb.y + orb.height, orb.x : orb.x + orb.width] = (0, 0, 255)
    half_ratio = estimate_hp_ratio(_make_frame(half), orb)
    assert 0.45 <= half_ratio <= 0.55

    black = np.zeros((_FRAME_H, _FRAME_W, 3), dtype=np.uint8)
    assert estimate_hp_ratio(_make_frame(black), orb) <= 0.05


def _textured_minimap_frame(cfg: dict[str, Any], shift_x: int = 0) -> np.ndarray:
    center_x, center_y = cfg["minimap_center"]
    inner = cfg["minimap_inner_radius"]
    side = inner * 2
    rng = np.random.default_rng(20261226)
    texture = rng.integers(0, 256, size=(side, side, 3), dtype=np.uint8)
    if shift_x > 0:
        shifted = np.zeros_like(texture)
        shifted[:, shift_x:] = texture[:, :-shift_x]
        texture = shifted
    elif shift_x < 0:
        shifted = np.zeros_like(texture)
        shifted[:, :shift_x] = texture[:, -shift_x:]
        texture = shifted
    frame = np.zeros((_FRAME_H, _FRAME_W, 3), dtype=np.uint8)
    x0 = center_x - inner
    y0 = center_y - inner
    frame[y0 : y0 + side, x0 : x0 + side] = texture
    return frame


def test_minimap_measure_shift_hand_calculated() -> None:
    cfg = _load_cfg()
    analyzer = MinimapAnalyzer(cfg)
    prev_mm = analyzer.crop_minimap(_make_frame(_textured_minimap_frame(cfg, shift_x=0)))
    curr_mm = analyzer.crop_minimap(_make_frame(_textured_minimap_frame(cfg, shift_x=6)))
    shift = analyzer.measure_shift(prev_mm, curr_mm)
    assert 5.0 <= shift <= 7.0

    same_shift = analyzer.measure_shift(prev_mm, prev_mm.copy())
    assert same_shift <= 0.2


def test_measure_shift_vector_sign_convention() -> None:
    cfg = _load_cfg()
    analyzer = MinimapAnalyzer(cfg)
    base_mm = analyzer.crop_minimap(_make_frame(_textured_minimap_frame(cfg, shift_x=0)))
    # 小地图内容右移 6px：角色实际向左走，世界位移 (-dx, -dy) 的 x 应为负
    right_mm = analyzer.crop_minimap(_make_frame(_textured_minimap_frame(cfg, shift_x=6)))
    dx, dy = analyzer.measure_shift_vector(base_mm, right_mm)
    assert 5.0 <= dx <= 7.0
    assert abs(dy) <= 1.0
    assert -7.0 <= -dx <= -5.0
    assert analyzer.measure_shift(base_mm, right_mm) == pytest.approx(float(np.hypot(dx, dy)))
    # 小地图内容左移 4px：角色实际向右走，世界位移 x 应为正
    left_mm = analyzer.crop_minimap(_make_frame(_textured_minimap_frame(cfg, shift_x=-4)))
    dx2, dy2 = analyzer.measure_shift_vector(base_mm, left_mm)
    assert -5.5 <= dx2 <= -2.5
    assert abs(dy2) <= 1.0
    assert 2.5 <= -dx2 <= 5.5


def test_breadcrumb_repels_from_visited_left_side() -> None:
    cfg = _load_cfg()
    analyzer = MinimapAnalyzer(cfg)
    mm = analyzer.crop_minimap(_make_frame(_make_floor_minimap_frame(cfg, sectors=(0, 6))))
    grid = VisitGrid(cell_px=cfg["breadcrumb_cell_px"])
    for cell_x in range(-6, 0):
        for cell_y in range(-4, 5):
            grid.counts[(cell_x, cell_y)] = 3
    assert grid.sample_penalty(np.pi, cfg["probe_distances_px"]) > 0.0
    sector, _target, scores = analyzer.pick_move_target(mm, None, {}, visit_grid=grid)
    assert sector == 0
    assert scores[0] > 0.0


def test_backtrack_penalty_prevents_reversal() -> None:
    cfg = _load_cfg()
    analyzer = MinimapAnalyzer(cfg)
    mm = analyzer.crop_minimap(_make_frame(_make_floor_minimap_frame(cfg, sectors=(0, 6))))
    right_sector, _, _ = analyzer.pick_move_target(mm, last_sector=0, blocked_sectors={})
    assert right_sector == 0
    assert right_sector != 6
    left_sector, _, _ = analyzer.pick_move_target(mm, last_sector=6, blocked_sectors={})
    assert left_sector == 6


def test_pick_right_sector_and_unstuck_escape(tmp_path: Path) -> None:
    cfg = _load_cfg()
    analyzer = MinimapAnalyzer(cfg)
    image = _make_healthy_floor_frame(cfg)
    mm = analyzer.crop_minimap(_make_frame(image.copy()))

    sector, _target, scores = analyzer.pick_move_target(mm, None, {})
    assert sector == 0
    assert scores[0] > 0.0
    assert scores[0] == max(scores)

    states = build_explore_states(cfg, analyzer)
    state = states["explore"]
    port = DryRunInputPort()
    blackbox = Blackbox(capacity=8, dump_dir=tmp_path / "dumps")
    safety = SafetyGuard(kill_switch_checker=lambda: False, clock=lambda: 0.0)
    state_data: dict[str, Any] = {}

    hit_rules: list[str | None] = []
    first_target: Point | None = None
    escape_frame: int | None = None
    for frame_id in range(1, 20):
        frame = _make_frame(image.copy(), frame_id=frame_id)
        ctx = TickContext(
            frame=frame, detections=[], input_port=port, blackbox=blackbox,
            safety=safety, state_data=state_data, state_name="explore",
        )
        rule_name, _ = state.run_tick(ctx)
        hit_rules.append(rule_name)
        if frame_id == 1:
            assert rule_name == "minimap_explore"
            first_target = state_data["target"]
        if rule_name == "unstuck_escape":
            escape_frame = frame_id
            break

    assert escape_frame is not None, f"未触发脱困，规则序列={hit_rules}"
    assert escape_frame == 1 + cfg["stuck_trigger_frames"]
    assert state_data["last_rule"] == "unstuck_escape"
    blocked = state_data["blocked_sectors"]
    assert blocked.get(0, 0) > 0
    assert blocked.get(1, 0) > 0
    assert blocked.get(cfg["sector_count"] - 1, 0) > 0
    assert state_data["target"] != first_target
    assert state_data["last_sector"] != 0
    assert any(record.action == "click" for record in port.all_records)


def _make_frontier_frame(cfg: dict[str, Any]) -> np.ndarray:
    """左扇区近远全亮（旧房间）、右扇区近亮远暗雾（迷雾走廊）、上方扇区全暗（墙）。"""
    frame = np.zeros((_FRAME_H, _FRAME_W, 3), dtype=np.uint8)  # 全黑 = 暗雾/墙
    center_x, center_y = cfg["minimap_center"]
    inner, player = cfg["minimap_inner_radius"], cfg["minimap_player_mask_radius"]
    ring_margin, split = cfg["minimap_ring_margin"], cfg["frontier_split_radius"]
    ys, xs = np.indices((_FRAME_H, _FRAME_W), dtype=np.float32)
    radius = np.sqrt((xs - center_x) ** 2 + (ys - center_y) ** 2)
    angle = np.arctan2(ys - center_y, xs - center_x)
    angle = np.where(angle < 0.0, angle + 2.0 * np.pi, angle)
    sector_ids = np.floor(angle / (2.0 * np.pi / cfg["sector_count"])).astype(int)
    annulus = (radius >= player + 1) & (radius <= inner - ring_margin - 1)
    frame[annulus & (sector_ids == 6)] = (150, 150, 150)
    frame[annulus & (sector_ids == 0) & (radius < split)] = (150, 150, 150)
    return frame


def test_frontier_scoring_prefers_near_bright_far_fog() -> None:
    cfg = _load_cfg()
    analyzer = MinimapAnalyzer(cfg)
    mm = analyzer.crop_minimap(_make_frame(_make_frontier_frame(cfg)))
    scores = analyzer.score_sectors(mm)
    right, left = scores[0], scores[6]
    top = max(scores[8], scores[9], scores[10])
    assert right > left > top
    assert top == 0.0
    assert right > 1.0  # 右侧获得前沿迷雾加分，超过普通已探索扇区
    sector, _target, _scores = analyzer.pick_move_target(mm, None, {})
    assert sector == 0


def _write_synthetic_game_frames(frames_dir: Path, cfg: dict[str, Any], count: int) -> Path:
    frames_dir.mkdir(parents=True, exist_ok=True)
    base = _make_healthy_floor_frame(cfg)
    center_x, center_y = cfg["minimap_center"]
    inner = cfg["minimap_inner_radius"]
    rng = np.random.default_rng(7)
    for index in range(count):
        image = base.copy()
        # 左侧环形暗纹理逐帧变化，给相位相关提供位移信号且不影响地板得分
        patch = rng.integers(0, 60, size=(20, 20, 3), dtype=np.uint8)
        x0 = center_x - inner + 8
        y0 = center_y - 8
        image[y0 : y0 + 20, x0 : x0 + 20] = patch
        write_image_png(image, frames_dir / f"frame_{index + 1:03d}.png")
    return frames_dir


def test_run_torchlight2_dryrun_smoke(tmp_path: Path) -> None:
    cfg = _load_cfg()
    frames_dir = _write_synthetic_game_frames(tmp_path / "frames", cfg, count=6)
    output_dir = tmp_path / "out"
    dump_path = run_torchlight2(mode="dryrun", frames_dir=frames_dir, output_dir=output_dir)
    assert dump_path.is_dir()
    summary = json.loads((dump_path / "summary.json").read_text(encoding="utf-8"))
    assert summary["reason"] == "dryrun_complete"
    assert summary["dumped_count"] == 6
    assert all(record["image_file"] for record in summary["records"])
    assert len(list(dump_path.glob("*.png"))) == 6
    assert not (output_dir / "desktop.lock").exists()
