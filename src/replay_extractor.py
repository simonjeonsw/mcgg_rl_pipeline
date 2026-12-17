"""Offline passive Replay Video & Frame-Sequence Trajectory Extractor for MCGG RL (v2.6.6).

Strict safety boundary:
- Operates strictly offline on recorded replay video files (.mp4/.mkv/.avi) or image directories.
- Enforces `SafetyPolicy(allow_process_memory_read=False, allow_input_automation=False, advisory_only=True)`.
- Reuses `MCGGCVAdapter` + `LiveGameTracker` (`src/cv_adapter.py`) and `encode_observation` /
  `legal_action_mask` (`src/state_schema.py`, `obs_n=1712`, `action_n=65`).
- Exports per-step JSONL traces, a match summary JSON, and optional `.npz` BC training datasets
  `(obs, masks, actions, returns)` compatible with `src/train_ppo.py --bc-replay-npz`.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from src.config_loader import MCGGConfig, load_config, resolve_project_root
from src.cv_stub_and_guard import (
    DEFAULT_SAFETY_POLICY,
    SafetyPolicy,
    assert_advisory_only,
    parse_cv_observation_stub,
)
from src.local_infer_runner import describe_action
from src.state_schema import (
    GameState,
    UnitInstance,
    compute_active_synergies,
    encode_observation,
    get_action_layout,
    get_action_space_size,
    get_observation_size,
    legal_action_mask,
)


def _unit_multiset(units: Sequence[Optional[UnitInstance]]) -> Counter[Tuple[str, int]]:
    cnt: Counter[Tuple[str, int]] = Counter()
    for u in units:
        if u is not None:
            cnt[(u.unit_id, int(u.star))] += 1
    return cnt


def _unit_id_counts(units: Sequence[Optional[UnitInstance]]) -> Counter[str]:
    cnt: Counter[str] = Counter()
    for u in units:
        if u is not None:
            cnt[u.unit_id] += 1
    return cnt


def _find_removed_board_index(board_t: Sequence[UnitInstance], board_t1: Sequence[UnitInstance]) -> int:
    """Return index k in board_t for the unit removed between board_t and board_t1 (or -1)."""
    rem_exact: Counter[Tuple[str, int, int, int]] = Counter(
        (u.unit_id, int(u.star), int(u.row), int(u.col)) for u in board_t1
    )
    for k, u in enumerate(board_t):
        key = (u.unit_id, int(u.star), int(u.row), int(u.col))
        if rem_exact[key] > 0:
            rem_exact[key] -= 1
        else:
            return k

    rem_star: Counter[Tuple[str, int]] = Counter((u.unit_id, int(u.star)) for u in board_t1)
    for k, u in enumerate(board_t):
        key2 = (u.unit_id, int(u.star))
        if rem_star[key2] > 0:
            rem_star[key2] -= 1
        else:
            return k
    return -1


def infer_action_between_states(
    state_t: GameState,
    state_t1: GameState,
    config: MCGGConfig,
    prev_screen_mode: str = "PREP",
    next_screen_mode: str = "PREP",
) -> Optional[Dict[str, Any]]:
    """Infer a single discrete MCGG action (0..64) between two consecutive tracked GameStates.

    Returns a dict with `action_id`, `action_name`, `strictly_legal`, `confidence`, and `reason`,
    or `None` when no discrete player action is detected between `(state_t, state_t1)`.
    """
    layout = get_action_layout(config)
    mask = legal_action_mask(state_t, config)
    gold_delta = int(state_t1.gold) - int(state_t.gold)
    reroll_cost = int(config.economy["reroll_cost"])
    xp_cost = int(config.economy["xp_buy_cost"])

    def _result(act_id: int, confidence: float, reason: str) -> Dict[str, Any]:
        strictly_legal = bool(0 <= act_id < len(mask) and mask[act_id] == 1)
        return {
            "action_id": int(act_id),
            "action_name": describe_action(int(act_id), state_t, config),
            "strictly_legal": strictly_legal,
            "confidence": round(float(confidence), 3),
            "reason": reason,
        }

    # 1. Go Go Card phase resolved or rerolled
    c_off = layout["card_offset"]
    if c_off >= 0 and state_t.card_phase_active:
        if not state_t1.card_phase_active:
            chosen_idx = 0
            conf = 0.75
            if len(state_t.card_offers) >= 2:
                signals = {
                    "economy": gold_delta > 0,
                    "exp_or_capacity": (state_t1.xp > state_t.xp) or (state_t1.level > state_t.level) or (state_t1.bonus_capacity > state_t.bonus_capacity),
                    "equipment": len(state_t1.item_bag) > len(state_t.item_bag),
                    "hero_recruit": (len(state_t1.board) + sum(1 for b in state_t1.bench if b is not None))
                    > (len(state_t.board) + sum(1 for b in state_t.bench if b is not None)),
                }
                m0 = bool(signals.get(state_t.card_offers[0], False))
                m1 = bool(signals.get(state_t.card_offers[1], False))
                if m1 and not m0:
                    chosen_idx = 1
                    conf = 0.90
                elif m0 and not m1:
                    chosen_idx = 0
                    conf = 0.90
            return _result(c_off + chosen_idx, conf, f"card_phase_resolved_slot_{chosen_idx + 1}")
        if state_t.card_offers and state_t1.card_offers and state_t.card_offers != state_t1.card_offers:
            return _result(c_off + 2, 0.92, "card_offers_changed_reroll")

    # 2. Combat transition started (END_PREP)
    if (prev_screen_mode != "COMBAT" and next_screen_mode == "COMBAT") or (
        state_t1.round_num > state_t.round_num and prev_screen_mode != "COMBAT"
    ):
        return _result(0, 0.95, f"combat_transition_{prev_screen_mode}_to_{next_screen_mode}")

    same_round = state_t1.round_num == state_t.round_num

    # 3. Shop slot emptied (BUY_SHOP_SLOT_i)
    shop_n = layout["shop_slots"]
    emptied_slots: List[int] = []
    new_shop_slots = 0
    for i in range(shop_n):
        u_prev = state_t.shop[i] if i < len(state_t.shop) else None
        u_next = state_t1.shop[i] if i < len(state_t1.shop) else None
        if u_prev is not None and u_next is None:
            emptied_slots.append(i)
        elif u_next is not None and u_next != u_prev:
            new_shop_slots += 1

    if same_round and len(emptied_slots) == 1 and new_shop_slots == 0:
        slot_i = emptied_slots[0]
        bought_uid = state_t.shop[slot_i]
        udef = config.unit_by_id.get(bought_uid or "")
        expected_cost = udef.cost if udef is not None else 1
        is_free = state_t.free_shop_buys_left > 0 or (
            slot_i < len(state_t.shop_free_slots) and bool(state_t.shop_free_slots[slot_i])
        )
        if gold_delta < 0 or is_free:
            exact_cost_match = (is_free and gold_delta == 0) or (gold_delta == -expected_cost)
            conf = 0.96 if exact_cost_match else 0.82
            return _result(1 + slot_i, conf, f"shop_slot_{slot_i + 1}_emptied_gold_delta_{gold_delta}")

    # 4. Shop refreshed with gold decrease (~2G) -> REROLL_SHOP
    if same_round and new_shop_slots >= 1 and state_t.shop != state_t1.shop and gold_delta <= -1:
        conf = 0.95 if gold_delta == -reroll_cost else 0.80
        return _result(layout["reroll_idx"], conf, f"shop_refreshed_new_{new_shop_slots}_gold_delta_{gold_delta}")

    # 5. Level / XP increase with gold decrease (~4G) -> BUY_XP
    if same_round and (state_t1.xp > state_t.xp or state_t1.level > state_t.level) and gold_delta <= -2:
        conf = 0.95 if gold_delta == -xp_cost else 0.85
        return _result(layout["xp_idx"], conf, f"xp_or_level_increased_gold_delta_{gold_delta}")

    # 6. Bench slot emptied -> DEPLOY_BENCH_SLOT_j or SELL_BENCH_SLOT_j
    bench_n = layout["bench_size"]
    board_ids_t = _unit_id_counts(state_t.board)
    board_ids_t1 = _unit_id_counts(state_t1.board)
    board_stars_t = sum(u.star for u in state_t.board)
    board_stars_t1 = sum(u.star for u in state_t1.board)

    emptied_bench: List[int] = []
    for j in range(bench_n):
        b_prev = state_t.bench[j] if j < len(state_t.bench) else None
        b_next = state_t1.bench[j] if j < len(state_t1.bench) else None
        if b_prev is not None and b_next is None:
            emptied_bench.append(j)

    if same_round and len(emptied_bench) >= 1:
        j = emptied_bench[0]
        moved_unit = state_t.bench[j]
        assert moved_unit is not None
        board_gained = (
            len(state_t1.board) > len(state_t.board)
            or board_ids_t1[moved_unit.unit_id] > board_ids_t[moved_unit.unit_id]
            or board_stars_t1 > board_stars_t
        )
        if board_gained and gold_delta <= 0:
            return _result(layout["deploy_offset"] + j, 0.93, f"bench_slot_{j + 1}_deployed_to_board")
        if gold_delta > 0 and not board_gained:
            return _result(layout["sell_offset"] + j, 0.92, f"bench_slot_{j + 1}_sold_gold_delta_+{gold_delta}")

    # 7. Board unit removed -> SELL_BOARD_SLOT_k or RECALL_BOARD_SLOT_k
    if same_round and len(state_t1.board) < len(state_t.board):
        k = _find_removed_board_index(state_t.board, state_t1.board)
        if k >= 0:
            bench_gained = _unit_multiset(state_t1.bench) != _unit_multiset(state_t.bench) and (
                sum(1 for b in state_t1.bench if b is not None) > sum(1 for b in state_t.bench if b is not None)
            )
            if gold_delta > 0 and not bench_gained:
                return _result(layout["sell_board_offset"] + k, 0.90, f"board_slot_{k + 1}_sold_gold_delta_+{gold_delta}")
            if bench_gained and gold_delta == 0:
                return _result(layout["recall_board_offset"] + k, 0.88, f"board_slot_{k + 1}_recalled_to_bench")

    # 8. Item equipped or Magic Crystal consumed
    if same_round and layout["item_bag_size"] > 0 and len(state_t1.item_bag) < len(state_t.item_bag):
        return _result(layout["equip_offset"], 0.85, "item_bag_decremented_equip")
    if same_round and layout["crystal_idx"] >= 0 and state_t1.crystal_bag < state_t.crystal_bag:
        return _result(layout["crystal_idx"], 0.85, "crystal_bag_decremented")

    return None


def _estimate_step_proxy_reward(state_t: GameState, state_t1: GameState, config: MCGGConfig) -> float:
    """Compute a lightweight proxy step reward from observed state deltas for offline BC return estimation."""
    rew = 0.0
    rew_cfg = config.rewards
    hp_delta = int(state_t1.hp) - int(state_t.hp)
    if hp_delta < 0:
        rew += float(rew_cfg.get("hp_loss_weight", -0.15)) * float(-hp_delta)

    # Detect observed 2★ / 3★ count gains on board + bench
    def _star_counts(st: GameState) -> Tuple[int, int]:
        all_u = list(st.board) + [b for b in st.bench if b is not None]
        return (sum(1 for u in all_u if u.star == 2), sum(1 for u in all_u if u.star == 3))

    s2_0, s3_0 = _star_counts(state_t)
    s2_1, s3_1 = _star_counts(state_t1)
    if s2_1 > s2_0:
        rew += float(rew_cfg.get("star_2_upgrade_bonus", 0.75)) * float(s2_1 - s2_0)
    if s3_1 > s3_0:
        rew += float(rew_cfg.get("star_3_upgrade_bonus", 4.5)) * float(s3_1 - s3_0)
    if state_t1.round_num > state_t.round_num and hp_delta >= 0:
        rew += float(rew_cfg.get("win_round_bonus", 0.5))
    return rew


def _tracker_to_game_state(tracker: Any, config: MCGGConfig) -> GameState:
    """Convert a LiveGameTracker into a validated, enriched GameState preserving exact bench slots & real card IDs."""
    from src.live_advisory import enrich_cv_game_state

    raw = dict(tracker.to_raw_obs())
    state, _ = enrich_cv_game_state(
        raw,
        config,
        policy=DEFAULT_SAFETY_POLICY,
        roi_cfg=getattr(tracker, "roi_cfg", None),
    )
    return state


def extract_trajectory_from_states(
    state_sequence: Sequence[Tuple[int, float, str, GameState]],
    config: MCGGConfig,
    output_jsonl: Path,
    output_bc_npz: Optional[Path] = None,
    gamma: float = 0.99,
    policy: SafetyPolicy = DEFAULT_SAFETY_POLICY,
) -> Dict[str, Any]:
    """Infer actions across tracked `(frame_idx, timestamp_sec, screen_mode, GameState)` tuples and export artifacts."""
    assert_advisory_only(policy)
    import numpy as np  # type: ignore

    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    traces: List[Dict[str, Any]] = []
    bc_obs: List[Any] = []
    bc_masks: List[Any] = []
    bc_actions: List[int] = []
    bc_rewards: List[float] = []
    action_dist: Counter[str] = Counter()

    for idx in range(len(state_sequence) - 1):
        f_idx, ts_sec, mode_t, st_t = state_sequence[idx]
        _, _, mode_t1, st_t1 = state_sequence[idx + 1]
        inferred = infer_action_between_states(
            st_t,
            st_t1,
            config,
            prev_screen_mode=mode_t,
            next_screen_mode=mode_t1,
        )
        if inferred is None:
            continue

        obs_vec = encode_observation(st_t, config)
        mask = legal_action_mask(st_t, config)
        step_rew = _estimate_step_proxy_reward(st_t, st_t1, config)

        rec = {
            "step_idx": len(traces),
            "frame_idx": int(f_idx),
            "timestamp_sec": round(float(ts_sec), 3),
            "screen_mode": mode_t,
            "next_screen_mode": mode_t1,
            "round_num": int(st_t.round_num),
            "hp": int(st_t.hp),
            "gold": int(st_t.gold),
            "level": int(st_t.level),
            "action_id": int(inferred["action_id"]),
            "action_name": str(inferred["action_name"]),
            "strictly_legal": bool(inferred["strictly_legal"]),
            "confidence": float(inferred["confidence"]),
            "reason": str(inferred["reason"]),
            "legal_action_count": int(sum(mask)),
            "proxy_reward": round(float(step_rew), 4),
        }
        traces.append(rec)
        action_dist[str(inferred["action_name"]).split(" (")[0]] += 1

        if inferred["strictly_legal"]:
            bc_obs.append(np.asarray(obs_vec, dtype=np.float32))
            bc_masks.append(np.asarray(mask, dtype=bool))
            bc_actions.append(int(inferred["action_id"]))
            bc_rewards.append(float(step_rew))

    with output_jsonl.open("w", encoding="utf-8") as f:
        for rec in traces:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    # Compute final match summary from last tracked state
    final_state = state_sequence[-1][3] if state_sequence else None
    if final_state is not None:
        all_final_units = list(final_state.board) + [b for b in final_state.bench if b is not None]
        star_2_cnt = sum(1 for u in all_final_units if u.star == 2)
        star_3_cnt = sum(1 for u in all_final_units if u.star == 3)
        active_syns = compute_active_synergies(final_state.board, config, final_state.match_bonus_synergies)
        est_placement = (
            int(final_state.placement)
            if int(final_state.placement) > 0
            else (1 if final_state.alive_bots_count == 0 else min(8, max(1, int(final_state.alive_bots_count) + 1)))
        )
        final_round = int(final_state.round_num)
        final_hp = int(final_state.hp)
    else:
        star_2_cnt = 0
        star_3_cnt = 0
        active_syns = {}
        est_placement = 8
        final_round = 1
        final_hp = 0

    # Add terminal placement reward to last BC transition and compute discounted returns
    bc_saved_path: Optional[str] = None
    if output_bc_npz is not None:
        output_bc_npz.parent.mkdir(parents=True, exist_ok=True)
        obs_n = get_observation_size(config)
        act_n = get_action_space_size(config)
        if bc_rewards:
            p_rews = config.rewards.get("placement_rewards", {})
            bc_rewards[-1] += float(p_rews.get(str(est_placement), 0.0))
        bc_returns = [0.0] * len(bc_rewards)
        running_g = 0.0
        for t in range(len(bc_rewards) - 1, -1, -1):
            running_g = bc_rewards[t] + float(gamma) * running_g
            bc_returns[t] = running_g

        obs_arr = np.stack(bc_obs, axis=0) if bc_obs else np.zeros((0, obs_n), dtype=np.float32)
        masks_arr = np.stack(bc_masks, axis=0) if bc_masks else np.zeros((0, act_n), dtype=bool)
        actions_arr = np.asarray(bc_actions, dtype=np.int64)
        returns_arr = np.asarray(bc_returns, dtype=np.float32)
        np.savez_compressed(
            str(output_bc_npz),
            obs=obs_arr,
            masks=masks_arr,
            actions=actions_arr,
            returns=returns_arr,
        )
        bc_saved_path = str(output_bc_npz)

    strictly_legal_cnt = sum(1 for r in traces if r["strictly_legal"])
    summary: Dict[str, Any] = {
        "advisory_only": True,
        "schema_version": config.schema_version,
        "obs_n": get_observation_size(config),
        "action_n": get_action_space_size(config),
        "total_frames": len(state_sequence),
        "transitions_extracted": len(traces),
        "strictly_legal_count": strictly_legal_cnt,
        "strictly_legal_rate": round(strictly_legal_cnt / max(1, len(traces)), 4),
        "final_round": final_round,
        "final_hp": final_hp,
        "estimated_placement": est_placement,
        "star_2_count": star_2_cnt,
        "star_3_count": star_3_cnt,
        "active_synergies": active_syns,
        "inferred_action_distribution": dict(sorted(action_dist.items())),
        "output_jsonl": str(output_jsonl),
        "output_bc_npz": bc_saved_path,
        "bc_transitions_exported": len(bc_actions),
    }
    summary_path = output_jsonl.with_name(f"{output_jsonl.stem}_summary.json")
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    summary["summary_path"] = str(summary_path)
    return summary


def extract_from_video(
    project_root: Path,
    video_path: Path,
    sample_fps: float = 2.0,
    output_jsonl: Optional[Path] = None,
    output_bc_npz: Optional[Path] = None,
    commander_id: Optional[str] = None,
    gamma: float = 0.99,
    onnx_path: Optional[Path] = None,
    obs_schema_version: Optional[str] = None,
) -> Dict[str, Any]:
    """Passively sample frames from an offline replay video (.mp4/.mkv/.avi) and extract trajectories."""
    assert_advisory_only(DEFAULT_SAFETY_POLICY)
    import cv2  # type: ignore
    from src.cv_adapter import LiveGameTracker, MCGGCVAdapter
    from src.state_schema import resolve_obs_schema_for_onnx

    if not video_path.exists():
        raise FileNotFoundError(f"Replay video not found: {video_path}")

    config = load_config(project_root / "configs" / "mcgg_config.json")
    if obs_schema_version is not None:
        config.raw["obs_schema_version"] = str(obs_schema_version)
    elif onnx_path is not None:
        resolve_obs_schema_for_onnx(onnx_path, config)
    adapter = MCGGCVAdapter(project_root=project_root, config=config)
    tracker = LiveGameTracker(config=config, roi_cfg=adapter.roi_cfg)
    if commander_id:
        tracker.commander_id = str(commander_id)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open replay video: {video_path}")

    native_fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    stride = max(1, int(round(native_fps / max(0.1, float(sample_fps)))))

    state_seq: List[Tuple[int, float, str, GameState]] = []
    frame_idx = 0
    try:
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            if frame_idx % stride == 0:
                parsed = adapter.parse_frame(bgr)
                tracker.update(parsed)
                st = _tracker_to_game_state(tracker, config)
                state_seq.append((frame_idx, frame_idx / max(1.0, native_fps), parsed.screen_mode, st))
            frame_idx += 1
    finally:
        cap.release()

    out_jsonl = output_jsonl or (project_root / "data" / "replay_traces" / "trace.jsonl")
    return extract_trajectory_from_states(
        state_sequence=state_seq,
        config=config,
        output_jsonl=out_jsonl,
        output_bc_npz=output_bc_npz,
        gamma=gamma,
    )


def extract_from_frames_dir(
    project_root: Path,
    frames_dir: Path,
    sample_fps: float = 2.0,
    output_jsonl: Optional[Path] = None,
    output_bc_npz: Optional[Path] = None,
    commander_id: Optional[str] = None,
    gamma: float = 0.99,
) -> Dict[str, Any]:
    """Passively parse a sorted directory of offline screenshot frames and extract trajectories."""
    assert_advisory_only(DEFAULT_SAFETY_POLICY)
    import cv2  # type: ignore
    import numpy as np  # type: ignore
    from src.cv_adapter import LiveGameTracker, MCGGCVAdapter

    if not frames_dir.exists():
        raise FileNotFoundError(f"Frames directory not found: {frames_dir}")

    exts = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
    img_paths = sorted(p for p in frames_dir.iterdir() if p.is_file() and p.suffix.lower() in exts)

    config = load_config(project_root / "configs" / "mcgg_config.json")
    adapter = MCGGCVAdapter(project_root=project_root, config=config)
    tracker = LiveGameTracker(config=config, roi_cfg=adapter.roi_cfg)
    if commander_id:
        tracker.commander_id = str(commander_id)

    state_seq: List[Tuple[int, float, str, GameState]] = []
    dt = 1.0 / max(0.1, float(sample_fps))
    for i, fp in enumerate(img_paths):
        bgr = cv2.imdecode(np.fromfile(str(fp), dtype=np.uint8), cv2.IMREAD_COLOR)
        if bgr is None:
            continue
        parsed = adapter.parse_frame(bgr)
        tracker.update(parsed)
        st = _tracker_to_game_state(tracker, config)
        state_seq.append((i, i * dt, parsed.screen_mode, st))

    out_jsonl = output_jsonl or (project_root / "data" / "replay_traces" / "trace.jsonl")
    return extract_trajectory_from_states(
        state_sequence=state_seq,
        config=config,
        output_jsonl=out_jsonl,
        output_bc_npz=output_bc_npz,
        gamma=gamma,
    )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Offline passive MCGG replay video / frame-sequence trajectory extractor (advisory-only)."
    )
    parser.add_argument("--project-root", type=str, default=None)
    src_group = parser.add_mutually_exclusive_group(required=True)
    src_group.add_argument("--video", type=str, default=None, help="Path to offline replay video (.mp4/.mkv/.avi).")
    src_group.add_argument("--frames-dir", type=str, default=None, help="Directory of ordered replay frame images.")
    parser.add_argument("--sample-fps", type=float, default=2.0, help="Frame sampling rate in FPS (default 2.0).")
    parser.add_argument(
        "--output-jsonl",
        type=str,
        default="data/replay_traces/trace.jsonl",
        help="Output JSONL trajectory trace path.",
    )
    parser.add_argument(
        "--output-bc-npz",
        type=str,
        default=None,
        help="Optional .npz BC dataset output compatible with train_ppo.py --bc-replay-npz.",
    )
    parser.add_argument("--commander-id", type=str, default=None, help="Optional commander ID override for tracker.")
    parser.add_argument("--gamma", type=float, default=0.99, help="Discount factor for offline BC return estimation.")
    parser.add_argument(
        "--obs-schema-version",
        type=str,
        default=None,
        choices=["2.6.3", "3.0.0"],
        help="Optional observation schema version ('2.6.3'->1712, '3.0.0'->1759).",
    )
    return parser


def main() -> None:
    from src.rl_utils import resolve_commander_pool
    from src.state_schema import get_observation_size

    assert_advisory_only(DEFAULT_SAFETY_POLICY)
    parser = build_arg_parser()
    args = parser.parse_args()
    root = resolve_project_root(args.project_root)

    cfg_preview = load_config(root / "configs" / "mcgg_config.json")
    if args.obs_schema_version is not None:
        cfg_preview.raw["obs_schema_version"] = str(args.obs_schema_version)
    print(
        f"[replay_extractor] obs_schema_version={cfg_preview.obs_schema_version} "
        f"(obs_n={get_observation_size(cfg_preview)}, commanders={len(resolve_commander_pool(cfg_preview))})"
    )

    out_jsonl = Path(args.output_jsonl)
    if not out_jsonl.is_absolute():
        out_jsonl = root / out_jsonl
    out_npz: Optional[Path] = None
    if args.output_bc_npz:
        out_npz = Path(args.output_bc_npz)
        if not out_npz.is_absolute():
            out_npz = root / out_npz

    if args.video:
        summary = extract_from_video(
            project_root=root,
            video_path=Path(args.video),
            sample_fps=args.sample_fps,
            output_jsonl=out_jsonl,
            output_bc_npz=out_npz,
            commander_id=args.commander_id,
            gamma=args.gamma,
            obs_schema_version=args.obs_schema_version,
        )
    else:
        summary = extract_from_frames_dir(
            project_root=root,
            frames_dir=Path(args.frames_dir),
            sample_fps=args.sample_fps,
            output_jsonl=out_jsonl,
            output_bc_npz=out_npz,
            commander_id=args.commander_id,
            gamma=args.gamma,
            obs_schema_version=args.obs_schema_version,
        )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
