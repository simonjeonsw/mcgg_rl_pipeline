"""2-Stage CRN + Tapering Soft-Logit-Bias Parallel Commander x Synergy Experiment Runner.

Measures:
  - Phase 1 (Natural Free-Play Profiling): all 37 canonical v3.0.0 Commanders
    on identical CRN seeds (`base_seed .. base_seed + phase1_episodes - 1`) to profile unconstrained
    Commander rankings, global synergy win/placement statistics, and natural top-3 synergies.
  - Phase 2 (CRN Tapering Soft-Logit-Bias Matrix): active Commanders x 20 Synergies
    (740 cells in canonical v3.0.0) plus unconstrained free anchors on disjoint CRN seeds
    (`base_seed + 10_000 ..`), computing paired placement differences (`d_i = place_free_i - place_syn_i`),
    paired SE, and t-statistics.

Strictly preserves all frozen invariants:
  - Dynamic obs schema parity: `"3.0.0" -> obs_n == 1759` (37 cmds), `action_n == 65`
  - Dynamic action indices via `get_action_layout(config)` (zero hardcoded indices)
  - Never mutates `configs/mcgg_config.json` on disk (overrides `smart_bot_ratio` in-memory only)
  - Windows `spawn`-safe multiprocessing with per-process single-threaded ONNX sessions
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import tempfile
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from src.config_loader import MCGGConfig, load_config, resolve_project_root
from src.sim_env import MCGGSimEnv
from src.state_schema import (
    GameState,
    UnitInstance,
    compute_active_synergies,
    get_action_layout,
    resolve_obs_schema_for_onnx,
)

# Synergy-expanding commander skill types (parameterized via config, never hardcoded IDs)
SYNERGY_EXPANDING_SKILL_TYPES: Set[str] = {
    "active_synergy_shop",
    "active_blessing_grant",
    "active_role_sigil",
}

# Process-local worker cache (populated by `_worker_init` for Windows spawn safety)
_WORKER_CTX: Dict[str, Any] = {}


def _create_single_thread_ort_session(onnx_path: str) -> Tuple[Any, str, str]:
    """Create a CPU-only, single-threaded ONNX Runtime InferenceSession."""
    import onnxruntime as ort  # type: ignore

    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = 1
    sess_opts.inter_op_num_threads = 1
    sess_opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    session = ort.InferenceSession(
        onnx_path,
        sess_options=sess_opts,
        providers=["CPUExecutionProvider"],
    )
    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name
    return session, input_name, output_name


def _preflight_validate_onnx(onnx_path: Path, config: MCGGConfig) -> Tuple[int, int]:
    """Verify ONNX file exists, auto-sync `obs_schema_version`, and validate `(obs_n, action_n)` before spawning workers."""
    if not onnx_path.exists():
        raise FileNotFoundError(f"ONNX policy not found: {onnx_path}")
    session, input_name, output_name = _create_single_thread_ort_session(str(onnx_path))
    resolve_obs_schema_for_onnx(onnx_path, config, onnx_session=session)
    probe_env = MCGGSimEnv(config=config, seed=0, obs_noise_dropout_prob=0.0)
    expected_obs_n = probe_env.obs_n
    expected_action_n = probe_env.action_n

    dummy = np.zeros((1, expected_obs_n), dtype=np.float32)
    out = session.run([output_name], {input_name: dummy})[0]
    if out.ndim != 2 or out.shape != (1, expected_action_n):
        raise ValueError(
            f"ONNX output shape mismatch: expected (1, {expected_action_n}), got {tuple(out.shape)}"
        )
    return expected_obs_n, expected_action_n


def _unit_matches_synergy(
    unit_id: str,
    target_synergy: str,
    state: GameState,
    config: MCGGConfig,
    inst: Optional[UnitInstance] = None,
) -> bool:
    """Return True if unit carries `target_synergy` naturally, via match bonus, crystal, or blessing."""
    udef = config.unit_by_id.get(unit_id)
    if udef is not None and target_synergy in udef.synergies:
        return True
    if target_synergy in state.match_bonus_synergies.get(unit_id, ()):
        return True
    if inst is not None:
        if target_synergy in inst.bonus_synergies:
            return True
        if inst.blessed_synergy == target_synergy:
            return True
    return False


def select_action_with_soft_bias(
    logits: np.ndarray,
    mask: Sequence[int],
    state: GameState,
    config: MCGGConfig,
    layout: Dict[str, int],
    target_synergy: Optional[str] = None,
    logit_bias: float = 0.0,
    commander_skill_types: Optional[Dict[str, str]] = None,
) -> int:
    """Select deterministic masked action with tapering soft-logit bias & buy-sell thrashing guard."""
    adj = np.asarray(logits, dtype=np.float64).copy()

    if target_synergy and logit_bias != 0.0:
        syn_counts = compute_active_synergies(state.board, config, state.match_bonus_synergies)
        cur_cnt = syn_counts.get(target_synergy, 0)
        eff_bias = float(logit_bias) if cur_cnt < 6 else 0.5 * float(logit_bias)

        # 1. Shop Buy (+eff_bias)
        shop_slots = layout["shop_slots"]
        for slot in range(shop_slots):
            act = 1 + slot
            if act < len(mask) and mask[act] == 1 and slot < len(state.shop):
                uid = state.shop[slot]
                if uid is not None and _unit_matches_synergy(uid, target_synergy, state, config):
                    adj[act] += eff_bias

        # 2. Bench Deploy (+0.5 * eff_bias) & Bench Sell thrashing guard (-0.6 * eff_bias)
        bench_size = layout["bench_size"]
        deploy_offset = layout["deploy_offset"]
        sell_offset = layout["sell_offset"]
        for j in range(bench_size):
            if j >= len(state.bench):
                break
            inst = state.bench[j]
            if inst is None:
                continue
            if _unit_matches_synergy(inst.unit_id, target_synergy, state, config, inst=inst):
                d_act = deploy_offset + j
                if d_act < len(mask) and mask[d_act] == 1:
                    adj[d_act] += 0.5 * eff_bias
                s_act = sell_offset + j
                if s_act < len(mask) and mask[s_act] == 1:
                    adj[s_act] -= 0.6 * eff_bias

        # 3. Board Sell thrashing guard (-0.6 * eff_bias)
        sell_board_offset = layout["sell_board_offset"]
        max_board_slots = layout["max_board_slots"]
        for k, inst in enumerate(state.board):
            if k >= max_board_slots:
                break
            sb_act = sell_board_offset + k
            if sb_act < len(mask) and mask[sb_act] == 1:
                if _unit_matches_synergy(inst.unit_id, target_synergy, state, config, inst=inst):
                    adj[sb_act] -= 0.6 * eff_bias

        # 4. Choice Magic Crystal (+0.6)
        crystal_idx = layout.get("crystal_idx", -1)
        if crystal_idx >= 0 and crystal_idx < len(mask) and mask[crystal_idx] == 1:
            adj[crystal_idx] += 0.6

        # 5. Synergy-expanding Commander active skills (Vale, Lunox, Gusion via config skill_type: +0.8)
        cmd_skill_idx = layout.get("cmd_skill_idx", -1)
        if cmd_skill_idx >= 0 and cmd_skill_idx < len(mask) and mask[cmd_skill_idx] == 1:
            if commander_skill_types is None:
                stype = next(
                    (
                        str(c.get("skill_type", ""))
                        for c in config.raw.get("commander_archetypes", [])
                        if str(c.get("id", "")) == state.commander_id
                    ),
                    "",
                )
            else:
                stype = commander_skill_types.get(state.commander_id, "")
            if stype in SYNERGY_EXPANDING_SKILL_TYPES:
                adj[cmd_skill_idx] += 0.8

        # 6. Rare-Synergy Search Upgrade (low-roster <=4 heroes or high-avg-cost >=3.3 synergies):
        #    boost reroll when gold >= 16 and shop has no target unit; boost XP when avg_cost >= 3.3 and level < 8
        syn_units = [u for u in config.units if target_synergy in u.synergies]
        is_rare_roster = len(syn_units) <= 4
        avg_unit_cost = (sum(u.cost for u in syn_units) / float(len(syn_units))) if syn_units else 0.0
        sdef = config.synergy_by_id.get(target_synergy)
        min_threshold = min(sdef.thresholds) if (sdef is not None and sdef.thresholds) else 2
        if (is_rare_roster or avg_unit_cost >= 3.3) and cur_cnt < min_threshold:
            has_target_in_shop = any(
                uid is not None and _unit_matches_synergy(uid, target_synergy, state, config)
                for uid in state.shop
            )
            reroll_idx = layout.get("reroll_idx", -1)
            if (
                reroll_idx >= 0
                and reroll_idx < len(mask)
                and mask[reroll_idx] == 1
                and state.gold >= 16
                and not has_target_in_shop
            ):
                adj[reroll_idx] += 0.55 * eff_bias
            xp_idx = layout.get("xp_idx", -1)
            if (
                avg_unit_cost >= 3.3
                and state.level < 8
                and xp_idx >= 0
                and xp_idx < len(mask)
                and mask[xp_idx] == 1
            ):
                adj[xp_idx] += 0.45 * eff_bias

    mask_arr = np.asarray(mask, dtype=np.int8)
    adj[mask_arr == 0] = -1e18
    best_act = int(np.argmax(adj))
    if mask[best_act] == 0:
        return 0
    return best_act


def _worker_init(config_path: str, onnx_path: str, smart_bot_ratio: float) -> None:
    """Initialize per-process config (in-memory bot ratio override) and single-threaded ONNX session."""
    cfg = load_config(Path(config_path))
    cfg.raw.setdefault("lobby_bots", {})["smart_bot_ratio"] = float(smart_bot_ratio)
    session, input_name, output_name = _create_single_thread_ort_session(onnx_path)
    resolve_obs_schema_for_onnx(onnx_path, cfg, onnx_session=session)
    layout = get_action_layout(cfg)
    cmd_skill_types = {
        str(c["id"]): str(c.get("skill_type", ""))
        for c in cfg.raw.get("commander_archetypes", [])
        if isinstance(c, dict) and c.get("id")
    }
    syn_min_thresh = {
        s.id: (min(s.thresholds) if s.thresholds else 2) for s in cfg.synergies
    }
    syn_high_thresh = {
        s.id: (s.thresholds[1] if len(s.thresholds) >= 2 else (s.thresholds[0] if s.thresholds else 4))
        for s in cfg.synergies
    }
    _WORKER_CTX.clear()
    _WORKER_CTX.update(
        {
            "config": cfg,
            "session": session,
            "input_name": input_name,
            "output_name": output_name,
            "layout": layout,
            "cmd_skill_types": cmd_skill_types,
            "syn_min_thresh": syn_min_thresh,
            "syn_high_thresh": syn_high_thresh,
        }
    )


def _run_episode(
    commander_id: str,
    ep_seed: int,
    target_synergy: Optional[str] = None,
    logit_bias: float = 0.0,
) -> Dict[str, Any]:
    """Run one deterministic episode inside the initialized worker context."""
    cfg: MCGGConfig = _WORKER_CTX["config"]
    session = _WORKER_CTX["session"]
    input_name: str = _WORKER_CTX["input_name"]
    output_name: str = _WORKER_CTX["output_name"]
    layout: Dict[str, int] = _WORKER_CTX["layout"]
    cmd_skill_types: Dict[str, str] = _WORKER_CTX["cmd_skill_types"]
    cmd_skill_idx = layout.get("cmd_skill_idx", -1)

    env = MCGGSimEnv(config=cfg, seed=ep_seed, obs_noise_dropout_prob=0.0)
    obs, info = env.reset(seed=ep_seed, options={"commander_id": commander_id})

    ep_reward = 0.0
    skill_uses = 0
    done = False
    while not done:
        mask = info["action_mask"]
        obs_batch = np.asarray(obs, dtype=np.float32)[None, :]
        logits = session.run([output_name], {input_name: obs_batch})[0][0]
        action = select_action_with_soft_bias(
            logits=logits,
            mask=mask,
            state=env.state,
            config=cfg,
            layout=layout,
            target_synergy=target_synergy,
            logit_bias=logit_bias,
            commander_skill_types=cmd_skill_types,
        )
        if cmd_skill_idx >= 0 and action == cmd_skill_idx:
            skill_uses += 1
        obs, r, terminated, truncated, info = env.step(action)
        ep_reward += float(r)
        done = bool(terminated or truncated)

    st = env.state
    syn_counts = compute_active_synergies(st.board, cfg, st.match_bonus_synergies)
    return {
        "placement": int(st.placement),
        "reward": float(ep_reward),
        "rounds": int(st.round_num),
        "star_2": int(st.star_2_upgrades),
        "star_3": int(st.star_3_upgrades),
        "skill_uses": int(skill_uses),
        "syn_counts": syn_counts,
    }


def _run_phase1_commander_task(args: Tuple[str, int, int]) -> Dict[str, Any]:
    """Top-level picklable worker task for Phase 1 (one Commander across N CRN episodes)."""
    commander_id, episodes, base_seed = args
    syn_min_thresh: Dict[str, int] = _WORKER_CTX["syn_min_thresh"]

    placements: List[int] = []
    rewards: List[float] = []
    rounds_list: List[int] = []
    star2_list: List[int] = []
    star3_list: List[int] = []
    skill_list: List[int] = []

    # Per-synergy natural stats observed for this commander
    syn_stats: Dict[str, Dict[str, Any]] = {}

    for ep_i in range(episodes):
        ep_res = _run_episode(
            commander_id=commander_id,
            ep_seed=base_seed + ep_i,
            target_synergy=None,
            logit_bias=0.0,
        )
        p = ep_res["placement"]
        rew = ep_res["reward"]
        placements.append(p)
        rewards.append(rew)
        rounds_list.append(ep_res["rounds"])
        star2_list.append(ep_res["star_2"])
        star3_list.append(ep_res["star_3"])
        skill_list.append(ep_res["skill_uses"])

        syn_counts: Dict[str, int] = ep_res["syn_counts"]
        for sid, min_t in syn_min_thresh.items():
            cnt = int(syn_counts.get(sid, 0))
            if cnt >= min_t:
                rec = syn_stats.setdefault(
                    sid,
                    {
                        "appearances": 0,
                        "sum_placement": 0,
                        "top4_hits": 0,
                        "win1_hits": 0,
                        "sum_reward": 0.0,
                        "sum_count": 0,
                    },
                )
                rec["appearances"] += 1
                rec["sum_placement"] += p
                rec["top4_hits"] += 1 if p <= 4 else 0
                rec["win1_hits"] += 1 if p == 1 else 0
                rec["sum_reward"] += rew
                rec["sum_count"] += cnt

    n = max(1, len(placements))
    return {
        "commander_id": commander_id,
        "episodes": len(placements),
        "avg_placement": round(sum(placements) / n, 4),
        "top4_rate": round(sum(1 for p in placements if p <= 4) / n, 4),
        "win1_rate": round(sum(1 for p in placements if p == 1) / n, 4),
        "avg_reward": round(sum(rewards) / n, 4),
        "avg_2star": round(sum(star2_list) / n, 4),
        "avg_3star": round(sum(star3_list) / n, 4),
        "avg_rounds": round(sum(rounds_list) / n, 4),
        "avg_skill_uses": round(sum(skill_list) / n, 4),
        "syn_stats": syn_stats,
    }


def _run_phase2_cell_task(
    args: Tuple[str, Optional[str], int, int, float],
) -> Dict[str, Any]:
    """Top-level picklable worker task for Phase 2 (free anchor if target_synergy is None, else steered cell)."""
    commander_id, target_synergy, episodes, p2_base_seed, logit_bias = args
    syn_min_thresh: Dict[str, int] = _WORKER_CTX["syn_min_thresh"]
    syn_high_thresh: Dict[str, int] = _WORKER_CTX["syn_high_thresh"]

    placements: List[int] = []
    rewards: List[float] = []
    rounds_list: List[int] = []
    star2_list: List[int] = []
    star3_list: List[int] = []
    target_counts: List[int] = []
    target_active_hits = 0
    target_high_hits = 0

    min_t = syn_min_thresh.get(target_synergy, 2) if target_synergy else 0
    high_t = syn_high_thresh.get(target_synergy, 4) if target_synergy else 0

    for ep_i in range(episodes):
        ep_res = _run_episode(
            commander_id=commander_id,
            ep_seed=p2_base_seed + ep_i,
            target_synergy=target_synergy,
            logit_bias=(logit_bias if target_synergy else 0.0),
        )
        placements.append(ep_res["placement"])
        rewards.append(ep_res["reward"])
        rounds_list.append(ep_res["rounds"])
        star2_list.append(ep_res["star_2"])
        star3_list.append(ep_res["star_3"])
        if target_synergy:
            cnt = int(ep_res["syn_counts"].get(target_synergy, 0))
            target_counts.append(cnt)
            if cnt >= min_t:
                target_active_hits += 1
            if cnt >= high_t:
                target_high_hits += 1

    n = max(1, len(placements))
    res: Dict[str, Any] = {
        "commander_id": commander_id,
        "target_synergy": target_synergy,
        "episodes": len(placements),
        "avg_placement": round(sum(placements) / n, 4),
        "top4_rate": round(sum(1 for p in placements if p <= 4) / n, 4),
        "win1_rate": round(sum(1 for p in placements if p == 1) / n, 4),
        "avg_reward": round(sum(rewards) / n, 4),
        "avg_2star": round(sum(star2_list) / n, 4),
        "avg_3star": round(sum(star3_list) / n, 4),
        "avg_rounds": round(sum(rounds_list) / n, 4),
        "placements": placements,
    }
    if target_synergy:
        res["target_active_rate"] = round(target_active_hits / n, 4)
        res["target_high_tier_rate"] = round(target_high_hits / n, 4)
        res["avg_target_count"] = round(sum(target_counts) / n, 4)
    return res


def _compute_paired_stats(
    free_placements: Sequence[int],
    syn_placements: Sequence[int],
) -> Tuple[float, float, float]:
    """Compute paired CRN (delta_vs_free, se_delta_vs_free, t_stat_vs_free).

    Positive `delta_vs_free` means synergy steering improved (lowered) average placement:
    `d_i = place_free_i - place_syn_i`.
    """
    n = min(len(free_placements), len(syn_placements))
    if n == 0:
        return 0.0, 0.0, 0.0
    diffs = np.asarray(
        [float(free_placements[i]) - float(syn_placements[i]) for i in range(n)],
        dtype=np.float64,
    )
    mean_d = float(np.mean(diffs))
    if n <= 1:
        return round(mean_d, 4), 0.0, 0.0
    std_d = float(np.std(diffs, ddof=1))
    se = std_d / math.sqrt(float(n))
    t_stat = (mean_d / se) if se > 1e-12 else 0.0
    return round(mean_d, 4), round(se, 4), round(t_stat, 4)


def _format_eta(seconds: float) -> str:
    sec = max(0, int(round(seconds)))
    m, s = divmod(sec, 60)
    h, m = divmod(m, 60)
    if h > 0:
        return f"{h:d}h{m:02d}m{s:02d}s"
    return f"{m:d}m{s:02d}s"


def _print_console_summary(report: Dict[str, Any]) -> None:
    """Print readable summary tables to stdout."""
    print("\n" + "=" * 92)
    print(
        f"MCGG 2-Stage CRN Synergy Experiment Summary | "
        f"smart_bot_ratio={report['smart_bot_ratio']} | logit_bias={report['logit_bias']} | "
        f"elapsed={_format_eta(report['elapsed_seconds'])}"
    )
    print("=" * 92)

    print("\n[Phase 1] Commander Free-Play Leaderboard (Top 10)")
    print(f"{'Rank':>4}  {'Commander':<14} {'AvgPlc':>7} {'Top4%':>7} {'Win1%':>7} {'AvgRew':>8} {'Avg2★':>6} {'Avg3★':>6} {'Skill':>6}")
    for idx, row in enumerate(report["phase1_commander_leaderboard"][:10], start=1):
        print(
            f"{idx:4d}  {row['commander_name']:<14} "
            f"{row['avg_placement']:7.3f} {row['top4_rate']*100:6.1f}% {row['win1_rate']*100:6.1f}% "
            f"{row['avg_reward']:8.2f} {row['avg_2star']:6.2f} {row['avg_3star']:6.2f} {row['avg_skill_uses']:6.2f}"
        )

    print("\n[Phase 1] Global Natural Synergy Ranking (Top 10)")
    print(f"{'Rank':>4}  {'Synergy':<16} {'Appear':>6} {'Pick%':>7} {'AvgPlc':>7} {'Top4%':>7} {'Win1%':>7} {'AvgCnt':>6}")
    for idx, row in enumerate(report["phase1_global_synergy_ranking"][:10], start=1):
        print(
            f"{idx:4d}  {row['synergy_name']:<16} {row['appearances']:6d} {row['pick_rate']*100:6.1f}% "
            f"{row['avg_placement']:7.3f} {row['top4_rate']*100:6.1f}% {row['win1_rate']*100:6.1f}% "
            f"{row['avg_count_when_active']:6.2f}"
        )

    print("\n[Phase 2] Best Overall Commander x Synergy Combos (Top 15)")
    print(
        f"{'Rank':>4}  {'Commander':<12} {'Synergy':<15} {'AvgPlc':>7} {'FreePlc':>7} "
        f"{'Delta':>7} {'SE':>6} {'t-stat':>7} {'Top4%':>7} {'Actv%':>6}"
    )
    for idx, row in enumerate(report["phase2_best_overall_combos_top25"][:15], start=1):
        print(
            f"{idx:4d}  {row['commander_name']:<12} {row['synergy_name']:<15} "
            f"{row['avg_placement']:7.3f} {row['free_avg_placement']:7.3f} "
            f"{row['delta_vs_free']:+7.3f} {row['se_delta_vs_free']:6.3f} {row['t_stat_vs_free']:+7.2f} "
            f"{row['top4_rate']*100:6.1f}% {row['target_active_rate']*100:5.1f}%"
        )

    print("\n[Phase 2] Top CRN Uplift Combos vs. Free Anchor (Top 15)")
    print(
        f"{'Rank':>4}  {'Commander':<12} {'Synergy':<15} {'Delta':>7} {'SE':>6} {'t-stat':>7} "
        f"{'AvgPlc':>7} {'FreePlc':>7} {'Actv%':>6}"
    )
    for idx, row in enumerate(report["phase2_top_uplift_combos_top25"][:15], start=1):
        print(
            f"{idx:4d}  {row['commander_name']:<12} {row['synergy_name']:<15} "
            f"{row['delta_vs_free']:+7.3f} {row['se_delta_vs_free']:6.3f} {row['t_stat_vs_free']:+7.2f} "
            f"{row['avg_placement']:7.3f} {row['free_avg_placement']:7.3f} {row['target_active_rate']*100:5.1f}%"
        )
    print("=" * 92 + "\n")



SYNERGY_EXPERIMENT_PRESETS: Dict[str, Dict[str, int]] = {
    "fast": {"phase1_episodes": 20, "phase2_episodes": 10, "top_k_synergies": 6},
    "balanced": {"phase1_episodes": 40, "phase2_episodes": 16, "top_k_synergies": 8},
    "full": {"phase1_episodes": 80, "phase2_episodes": 30, "top_k_synergies": 0},
}


def resolve_synergy_experiment_preset(
    preset: Optional[str] = None,
    phase1_episodes: Optional[int] = None,
    phase2_episodes: Optional[int] = None,
    top_k_synergies: Optional[int] = None,
) -> Tuple[str, int, int, int]:
    """Resolve preset defaults while allowing explicit CLI/API overrides."""
    preset_key = str(preset or "full").strip().lower()
    if preset_key not in SYNERGY_EXPERIMENT_PRESETS:
        raise ValueError(f"Unsupported preset={preset!r}; expected one of {sorted(SYNERGY_EXPERIMENT_PRESETS.keys())}")
    defaults = SYNERGY_EXPERIMENT_PRESETS[preset_key]
    p1 = int(phase1_episodes) if phase1_episodes is not None else int(defaults["phase1_episodes"])
    p2 = int(phase2_episodes) if phase2_episodes is not None else int(defaults["phase2_episodes"])
    topk = int(top_k_synergies) if top_k_synergies is not None else int(defaults["top_k_synergies"])
    return preset_key, max(1, p1), max(1, p2), max(0, topk)


def _select_phase2_synergies_for_commander(
    p1_rec: Dict[str, Any],
    all_syn_ids: List[str],
    top_k_synergies: int,
    forced_synergies: Optional[Sequence[str]] = None,
) -> List[str]:
    """Select Top-K synergies from Phase 1 per commander (+ forced synergies) to prune low-signal cells."""
    if int(top_k_synergies) <= 0 or int(top_k_synergies) >= len(all_syn_ids):
        return list(all_syn_ids)
    allowed = set(all_syn_ids)
    syn_stats = p1_rec.get("syn_stats", {}) if isinstance(p1_rec, dict) else {}
    scored: List[Tuple[float, float, str]] = []
    for sid in all_syn_ids:
        st = syn_stats.get(sid, {})
        cnt = int(st.get("count", 0))
        avg_pl = (float(st.get("sum_place", 0.0)) / cnt) if cnt > 0 else 9.0
        score = float(cnt) * 0.15 + max(0.0, 5.0 - avg_pl) if cnt > 0 else -1.0
        scored.append((-score, avg_pl, sid))
    scored.sort()
    chosen: List[str] = [sid for _, _, sid in scored[: int(top_k_synergies)]]
    if forced_synergies:
        for fsid in forced_synergies:
            if fsid in allowed and fsid not in chosen:
                chosen.append(fsid)
    return chosen


def _atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    """Atomically write JSON via local staging (avoiding Google Drive partial/slow writes)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, ensure_ascii=False)
    is_drive = "/content/drive/" in str(path).replace("\\", "/")
    if is_drive:
        tmp_dir = Path(tempfile.gettempdir()) / "mcgg_synergy_stage"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        staged = tmp_dir / f"{path.name}.{os.getpid()}.tmp"
        staged.write_text(text, encoding="utf-8")
        tmp_dst = path.with_suffix(path.suffix + ".tmp")
        shutil.copy2(str(staged), str(tmp_dst))
        os.replace(str(tmp_dst), str(path))
        try:
            staged.unlink(missing_ok=True)
        except Exception:
            pass
    else:
        tmp_dst = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
        tmp_dst.write_text(text, encoding="utf-8")
        os.replace(str(tmp_dst), str(path))


def _file_sha256_upper(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest().upper()


def _resolve_git_commit_short(project_root: Path) -> str:
    try:
        import subprocess as _sp
        return _sp.check_output(["git", "rev-parse", "HEAD"], cwd=str(project_root), stderr=_sp.DEVNULL, text=True).strip()
    except Exception:
        return "unknown"

def run_synergy_experiment(
    project_root: Path,
    onnx_path: Path,
    phase1_episodes: int = 80,
    phase2_episodes: int = 30,
    logit_bias: float = 1.8,
    smart_bot_ratio: float = 0.85,
    workers: int = 0,
    base_seed: int = 7000,
    output_path: Optional[Path] = None,
    commander_filter: Optional[List[str]] = None,
    synergy_filter: Optional[List[str]] = None,
    obs_schema_version: Optional[str] = None,
    summary_min_active: float = 0.40,
    summary_min_tstat: float = 0.0,
    summary_min_tstat_uplift: float = 1.50,
    preset: Optional[str] = None,
    top_k_synergies: int = 0,
    resume_state_path: Optional[Path] = None,
    checkpoint_interval: int = 20,
) -> Dict[str, Any]:
    """Execute full 2-Stage CRN Commander x Synergy parallel experiment and write JSON report."""
    from src.rl_utils import resolve_commander_pool

    t0 = time.perf_counter()
    config_path = project_root / "configs" / "mcgg_config.json"
    config = load_config(config_path)
    if obs_schema_version is not None:
        config.raw["obs_schema_version"] = str(obs_schema_version)

    # Pre-flight validate ONNX model dimensions in main process before spawning workers
    obs_n, action_n = _preflight_validate_onnx(onnx_path, config)

    cmd_defs = [c for c in config.raw.get("commander_archetypes", []) if isinstance(c, dict) and c.get("id")]
    cmd_name_map = {str(c["id"]): str(c.get("name", c["id"])) for c in cmd_defs}
    all_cmd_ids = resolve_commander_pool(config) or [str(c["id"]) for c in cmd_defs]

    raw_syn_names = {
        str(s["id"]): str(s.get("name", str(s["id"]).replace("_", " ").title()))
        for s in config.raw.get("synergies", [])
        if isinstance(s, dict) and s.get("id")
    }
    syn_name_map = {s.id: raw_syn_names.get(s.id, s.id.replace("_", " ").title()) for s in config.synergies}
    all_syn_ids = [s.id for s in config.synergies]

    if commander_filter:
        unknown = [c for c in commander_filter if c not in cmd_name_map]
        if unknown:
            raise ValueError(f"Unknown commander IDs: {unknown}. Valid: {sorted(cmd_name_map.keys())}")
        cmd_ids = list(commander_filter)
    else:
        cmd_ids = all_cmd_ids

    if synergy_filter:
        unknown_s = [s for s in synergy_filter if s not in syn_name_map]
        if unknown_s:
            raise ValueError(f"Unknown synergy IDs: {unknown_s}. Valid: {sorted(syn_name_map.keys())}")
        syn_ids = list(synergy_filter)
    else:
        syn_ids = all_syn_ids

    if workers <= 0:
        workers = max(1, min(12, (os.cpu_count() or 4) - 1))

    p2_base_seed = int(base_seed) + 10_000
    print(
        f"[synergy_experiment] Preflight OK (obs_schema_version={config.obs_schema_version}, obs_n={obs_n}, action_n={action_n}) | "
        f"commanders={len(cmd_ids)}, synergies={len(syn_ids)}, workers={workers}, "
        f"smart_bot_ratio={smart_bot_ratio}, logit_bias={logit_bias}"
    )
    print(
        f"[synergy_experiment] Phase 1: {len(cmd_ids)} commanders x {phase1_episodes} eps "
        f"(seeds {base_seed}..{base_seed + phase1_episodes - 1})"
    )
    print(
        f"[synergy_experiment] Phase 2: {len(cmd_ids)} anchors + {len(cmd_ids) * len(syn_ids)} cells "
        f"x {phase2_episodes} eps (seeds {p2_base_seed}..{p2_base_seed + phase2_episodes - 1})"
    )

    onnx_sha256 = _file_sha256_upper(onnx_path)
    eff_preset = str(preset or ("full" if int(top_k_synergies) == 0 and int(phase1_episodes) == 80 and int(phase2_episodes) == 30 else "custom"))
    ckpt_every = max(1, int(checkpoint_interval))
    resume_sig = {
        "onnx_sha256": onnx_sha256,
        "obs_schema_version": str(config.obs_schema_version),
        "phase1_episodes": int(phase1_episodes),
        "phase2_episodes": int(phase2_episodes),
        "top_k_synergies": int(top_k_synergies),
        "base_seed": int(base_seed),
        "logit_bias": float(logit_bias),
        "smart_bot_ratio": float(smart_bot_ratio),
    }

    p1_results: Dict[str, Dict[str, Any]] = {}
    p2_anchors_raw: Dict[str, Dict[str, Any]] = {}
    p2_cells_by_key: Dict[str, Dict[str, Any]] = {}

    if resume_state_path is not None and Path(resume_state_path).exists():
        try:
            saved_state = json.loads(Path(resume_state_path).read_text(encoding="utf-8"))
            if saved_state.get("signature") == resume_sig:
                p1_results = dict(saved_state.get("p1_results", {}))
                p2_anchors_raw = dict(saved_state.get("p2_anchors_raw", {}))
                p2_cells_by_key = dict(saved_state.get("p2_cells_by_key", {}))
                print(
                    f"[synergy_experiment] Resumed from {resume_state_path}: "
                    f"p1={len(p1_results)}/{len(cmd_ids)}, anchors={len(p2_anchors_raw)}, cells={len(p2_cells_by_key)}",
                    flush=True,
                )
            else:
                print(f"[synergy_experiment] Ignoring stale resume state {resume_state_path} (signature mismatch).", flush=True)
        except Exception as exc:
            print(f"[synergy_experiment] Warning: failed to read resume state {resume_state_path}: {exc}", flush=True)

    def _save_resume_checkpoint() -> None:
        if resume_state_path is None:
            return
        _atomic_write_json(
            Path(resume_state_path),
            {
                "signature": resume_sig,
                "saved_at_utc": datetime.now(timezone.utc).isoformat(),
                "p1_results": p1_results,
                "p2_anchors_raw": p2_anchors_raw,
                "p2_cells_by_key": p2_cells_by_key,
            },
        )

    forced_syns_cfg = config.raw.get("synergy_experiment", {}).get("forced_synergies", []) if isinstance(config.raw.get("synergy_experiment"), dict) else []

    with ProcessPoolExecutor(
        max_workers=workers,
        initializer=_worker_init,
        initargs=(str(config_path), str(onnx_path), float(smart_bot_ratio)),
    ) as pool:
        # ---- PHASE 1 ----
        p1_start = time.perf_counter()
        p1_tasks = [(cid, int(phase1_episodes), int(base_seed)) for cid in cmd_ids if cid not in p1_results]
        p1_futures = [pool.submit(_run_phase1_commander_task, t) for t in p1_tasks]
        p1_total = len(cmd_ids)
        p1_done = len(cmd_ids) - len(p1_tasks)
        p1_new = 0
        next_p1_pct = max(10, int(((p1_done * 100) // max(1, p1_total) // 10) * 10 + 10))

        for fut in as_completed(p1_futures):
            res = fut.result()
            p1_results[res["commander_id"]] = res
            p1_done += 1
            p1_new += 1
            if resume_state_path is not None and (p1_new % ckpt_every == 0 or p1_done == p1_total):
                _save_resume_checkpoint()
            pct = int((p1_done * 100) // max(1, p1_total))
            if pct >= next_p1_pct or p1_done == p1_total:
                el = time.perf_counter() - p1_start
                rem = p1_total - p1_done
                eta = (el / max(1, p1_new)) * rem if p1_new > 0 else 0.0
                print(
                    f"  [Phase 1] {p1_done:3d}/{p1_total} ({pct:3d}%) | "
                    f"elapsed={_format_eta(el)} | ETA={_format_eta(eta)}",
                    flush=True,
                )
                while next_p1_pct <= pct:
                    next_p1_pct += 10

        # ---- PHASE 2 (Anchors + Top-K Pruned or Full Steered Cells) ----
        p2_start = time.perf_counter()
        p2_all_tasks: List[Tuple[str, Optional[str], int, int, float]] = []
        selected_syns_by_cmd: Dict[str, List[str]] = {}
        for cid in cmd_ids:
            p2_all_tasks.append((cid, None, int(phase2_episodes), p2_base_seed, 0.0))
        for cid in cmd_ids:
            chosen_syns = _select_phase2_synergies_for_commander(
                p1_results.get(cid, {}),
                syn_ids,
                int(top_k_synergies),
                forced_synergies=forced_syns_cfg,
            )
            selected_syns_by_cmd[cid] = chosen_syns
            for sid in chosen_syns:
                p2_all_tasks.append((cid, sid, int(phase2_episodes), p2_base_seed, float(logit_bias)))

        p2_pending: List[Tuple[str, Optional[str], int, int, float]] = []
        for t in p2_all_tasks:
            t_cid, t_sid = t[0], t[1]
            if t_sid is None:
                if t_cid not in p2_anchors_raw:
                    p2_pending.append(t)
            else:
                if f"{t_cid}::{t_sid}" not in p2_cells_by_key:
                    p2_pending.append(t)

        print(
            f"[synergy_experiment] Phase 2 scheduled: {len(p2_all_tasks)} total tasks "
            f"({len(p2_pending)} pending, top_k_synergies={int(top_k_synergies)})",
            flush=True,
        )
        p2_futures = [pool.submit(_run_phase2_cell_task, t) for t in p2_pending]
        p2_total = len(p2_all_tasks)
        p2_done = p2_total - len(p2_pending)
        p2_new = 0
        next_p2_pct = max(10, int(((p2_done * 100) // max(1, p2_total) // 10) * 10 + 10))

        for fut in as_completed(p2_futures):
            res = fut.result()
            if res["target_synergy"] is None:
                p2_anchors_raw[res["commander_id"]] = res
            else:
                p2_cells_by_key[f"{res['commander_id']}::{res['target_synergy']}"] = res
            p2_done += 1
            p2_new += 1
            if resume_state_path is not None and (p2_new % ckpt_every == 0 or p2_done == p2_total):
                _save_resume_checkpoint()
            pct = int((p2_done * 100) // max(1, p2_total))
            if pct >= next_p2_pct or p2_done == p2_total:
                el = time.perf_counter() - p2_start
                rem = p2_total - p2_done
                eta = (el / max(1, p2_new)) * rem if p2_new > 0 else 0.0
                print(
                    f"  [Phase 2] {p2_done:3d}/{p2_total} ({pct:3d}%) | "
                    f"elapsed={_format_eta(el)} | ETA={_format_eta(eta)}",
                    flush=True,
                )
                while next_p2_pct <= pct:
                    next_p2_pct += 10

    p2_cells_raw = [
        p2_cells_by_key[k]
        for k in sorted(p2_cells_by_key.keys())
        if p2_cells_by_key[k]["commander_id"] in set(cmd_ids)
    ]

    # ---- Aggregate Phase 1 ----
    phase1_commander_leaderboard: List[Dict[str, Any]] = []
    global_syn_acc: Dict[str, Dict[str, Any]] = {
        sid: {
            "appearances": 0,
            "sum_placement": 0,
            "top4_hits": 0,
            "win1_hits": 0,
            "sum_reward": 0.0,
            "sum_count": 0,
        }
        for sid in syn_ids
    }
    phase1_commander_natural_top3: Dict[str, List[Dict[str, Any]]] = {}

    total_p1_eps = max(1, len(cmd_ids) * int(phase1_episodes))
    for cid in cmd_ids:
        rec = p1_results[cid]
        phase1_commander_leaderboard.append(
            {
                "commander_id": cid,
                "commander_name": cmd_name_map.get(cid, cid),
                "episodes": rec["episodes"],
                "avg_placement": rec["avg_placement"],
                "top4_rate": rec["top4_rate"],
                "win1_rate": rec["win1_rate"],
                "avg_reward": rec["avg_reward"],
                "avg_2star": rec["avg_2star"],
                "avg_3star": rec["avg_3star"],
                "avg_rounds": rec["avg_rounds"],
                "avg_skill_uses": rec["avg_skill_uses"],
            }
        )

        # Commander natural top-3 synergies
        nat_rows: List[Dict[str, Any]] = []
        for sid, srec in rec["syn_stats"].items():
            if sid in global_syn_acc:
                g = global_syn_acc[sid]
                g["appearances"] += srec["appearances"]
                g["sum_placement"] += srec["sum_placement"]
                g["top4_hits"] += srec["top4_hits"]
                g["win1_hits"] += srec["win1_hits"]
                g["sum_reward"] += srec["sum_reward"]
                g["sum_count"] += srec["sum_count"]
            app = int(srec["appearances"])
            if app > 0:
                nat_rows.append(
                    {
                        "synergy_id": sid,
                        "synergy_name": syn_name_map.get(sid, sid),
                        "appearances": app,
                        "pick_rate": round(app / max(1, rec["episodes"]), 4),
                        "avg_placement": round(srec["sum_placement"] / app, 4),
                        "top4_rate": round(srec["top4_hits"] / app, 4),
                        "win1_rate": round(srec["win1_hits"] / app, 4),
                        "avg_reward": round(srec["sum_reward"] / app, 4),
                        "avg_count_when_active": round(srec["sum_count"] / app, 4),
                    }
                )
        min_app_pref = max(2, int(round(0.05 * rec["episodes"])))
        filtered_nat = [r for r in nat_rows if r["appearances"] >= min_app_pref] or nat_rows
        filtered_nat.sort(key=lambda r: (r["avg_placement"], -r["appearances"], -r["avg_reward"]))
        phase1_commander_natural_top3[cid] = filtered_nat[:3]

    phase1_commander_leaderboard.sort(key=lambda r: (r["avg_placement"], -r["avg_reward"]))

    phase1_global_synergy_ranking: List[Dict[str, Any]] = []
    for sid in syn_ids:
        g = global_syn_acc[sid]
        app = int(g["appearances"])
        if app > 0:
            phase1_global_synergy_ranking.append(
                {
                    "synergy_id": sid,
                    "synergy_name": syn_name_map.get(sid, sid),
                    "appearances": app,
                    "pick_rate": round(app / total_p1_eps, 4),
                    "avg_placement": round(g["sum_placement"] / app, 4),
                    "top4_rate": round(g["top4_hits"] / app, 4),
                    "win1_rate": round(g["win1_hits"] / app, 4),
                    "avg_reward": round(g["sum_reward"] / app, 4),
                    "avg_count_when_active": round(g["sum_count"] / app, 4),
                }
            )
        else:
            phase1_global_synergy_ranking.append(
                {
                    "synergy_id": sid,
                    "synergy_name": syn_name_map.get(sid, sid),
                    "appearances": 0,
                    "pick_rate": 0.0,
                    "avg_placement": 9.0,
                    "top4_rate": 0.0,
                    "win1_rate": 0.0,
                    "avg_reward": 0.0,
                    "avg_count_when_active": 0.0,
                }
            )
    phase1_global_synergy_ranking.sort(
        key=lambda r: (0 if r["appearances"] > 0 else 1, r["avg_placement"], -r["top4_rate"], -r["appearances"])
    )

    # ---- Aggregate Phase 2 with Paired CRN Statistics ----
    phase2_free_anchors: Dict[str, Dict[str, Any]] = {}
    for cid in cmd_ids:
        a = p2_anchors_raw[cid]
        phase2_free_anchors[cid] = {
            "commander_id": cid,
            "commander_name": cmd_name_map.get(cid, cid),
            "episodes": a["episodes"],
            "avg_placement": a["avg_placement"],
            "top4_rate": a["top4_rate"],
            "win1_rate": a["win1_rate"],
            "avg_reward": a["avg_reward"],
            "avg_2star": a["avg_2star"],
            "avg_3star": a["avg_3star"],
            "avg_rounds": a["avg_rounds"],
        }

    phase2_full_matrix: List[Dict[str, Any]] = []
    for cell in p2_cells_raw:
        cid = str(cell["commander_id"])
        sid = str(cell["target_synergy"])
        anchor = p2_anchors_raw[cid]
        delta, se, t_stat = _compute_paired_stats(anchor["placements"], cell["placements"])
        phase2_full_matrix.append(
            {
                "commander_id": cid,
                "commander_name": cmd_name_map.get(cid, cid),
                "target_synergy": sid,
                "synergy_name": syn_name_map.get(sid, sid),
                "episodes": cell["episodes"],
                "avg_placement": cell["avg_placement"],
                "free_avg_placement": anchor["avg_placement"],
                "delta_vs_free": delta,
                "se_delta_vs_free": se,
                "t_stat_vs_free": t_stat,
                "top4_rate": cell["top4_rate"],
                "win1_rate": cell["win1_rate"],
                "avg_reward": cell["avg_reward"],
                "avg_2star": cell["avg_2star"],
                "avg_3star": cell["avg_3star"],
                "avg_rounds": cell["avg_rounds"],
                "target_active_rate": cell["target_active_rate"],
                "target_high_tier_rate": cell["target_high_tier_rate"],
                "avg_target_count": cell["avg_target_count"],
            }
        )

    phase2_full_matrix.sort(key=lambda r: (r["commander_id"], r["avg_placement"], -r["delta_vs_free"]))

    summary_tables = build_phase2_summary_tables(
        phase2_full_matrix,
        cmd_ids=cmd_ids,
        syn_ids=syn_ids,
        summary_min_active=summary_min_active,
        summary_min_tstat=summary_min_tstat,
        summary_min_tstat_uplift=summary_min_tstat_uplift,
    )
    phase2_best_overall_combos_top25 = summary_tables["phase2_best_overall_combos_top25"]
    phase2_top_uplift_combos_top25 = summary_tables["phase2_top_uplift_combos_top25"]
    phase2_commander_best_synergies_top3 = summary_tables["phase2_commander_best_synergies_top3"]

    phase2_synergy_best_commanders_top3: Dict[str, List[Dict[str, Any]]] = {}
    for sid in syn_ids:
        rows = [r for r in phase2_full_matrix if r["target_synergy"] == sid]
        rows.sort(key=lambda r: (r["avg_placement"], -r["delta_vs_free"], -r["avg_reward"]))
        phase2_synergy_best_commanders_top3[sid] = rows[:3]

    elapsed = round(time.perf_counter() - t0, 2)
    report: Dict[str, Any] = {
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "schema_version": config.schema_version,
        "obs_schema_version": str(config.obs_schema_version),
        "git_commit": _resolve_git_commit_short(project_root),
        "onnx_path": str(onnx_path),
        "onnx_sha256": onnx_sha256,
        "preset": eff_preset,
        "top_k_synergies": int(top_k_synergies),
        "phase2_selected_synergies_by_commander": selected_syns_by_cmd,
        "smart_bot_ratio": float(smart_bot_ratio),
        "logit_bias": float(logit_bias),
        "summary_min_active": float(summary_min_active),
        "summary_min_tstat": float(summary_min_tstat),
        "summary_min_tstat_uplift": float(summary_min_tstat_uplift),
        "base_seed": int(base_seed),
        "phase2_base_seed": int(p2_base_seed),
        "phase1_episodes_per_commander": int(phase1_episodes),
        "phase2_episodes_per_cell": int(phase2_episodes),
        "elapsed_seconds": elapsed,
        "phase1_commander_leaderboard": phase1_commander_leaderboard,
        "phase1_global_synergy_ranking": phase1_global_synergy_ranking,
        "phase1_commander_natural_top3": phase1_commander_natural_top3,
        "phase2_free_anchors": phase2_free_anchors,
        "phase2_best_overall_combos_top25": phase2_best_overall_combos_top25,
        "phase2_top_uplift_combos_top25": phase2_top_uplift_combos_top25,
        "phase2_commander_best_synergies_top3": phase2_commander_best_synergies_top3,
        "phase2_synergy_best_commanders_top3": phase2_synergy_best_commanders_top3,
        "phase2_full_matrix": phase2_full_matrix,
    }

    out_file = output_path or (project_root / "checkpoints" / "synergy_experiment.json")
    _atomic_write_json(out_file, report)
    _print_console_summary(report)
    print(f"[synergy_experiment] Saved JSON report -> {out_file}")
    return report


def build_phase2_summary_tables(
    phase2_full_matrix: List[Dict[str, Any]],
    cmd_ids: List[str],
    syn_ids: List[str],
    summary_min_active: float = 0.40,
    summary_min_tstat: float = 0.0,
    summary_min_tstat_uplift: float = 1.50,
) -> Dict[str, Any]:
    """Filter Phase 2 summary tables while leaving `phase2_full_matrix` untouched.

    If a commander has 0 qualifying cells, falls back gracefully to all rows for that
    commander marked with `unfiltered_fallback=True`.
    """
    min_act = float(summary_min_active)
    min_t = float(summary_min_tstat)
    min_t_up = float(summary_min_tstat_uplift)

    def _qualifies(r: Dict[str, Any], t_thresh: float) -> bool:
        return float(r.get("target_active_rate", 0.0)) >= min_act and float(r.get("t_stat_vs_free", 0.0)) >= t_thresh

    qual_overall = [dict(r, unfiltered_fallback=False) for r in phase2_full_matrix if _qualifies(r, min_t)]
    overall_source = qual_overall if qual_overall else [dict(r, unfiltered_fallback=True) for r in phase2_full_matrix]
    best_overall_top25 = sorted(
        overall_source,
        key=lambda r: (r["avg_placement"], -r["delta_vs_free"], -r["avg_reward"]),
    )[:25]

    qual_uplift = [dict(r, unfiltered_fallback=False) for r in phase2_full_matrix if _qualifies(r, min_t_up)]
    uplift_source = qual_uplift if qual_uplift else [dict(r, unfiltered_fallback=True) for r in phase2_full_matrix]
    top_uplift_top25 = sorted(
        uplift_source,
        key=lambda r: (-r["delta_vs_free"], -r["t_stat_vs_free"], r["avg_placement"]),
    )[:25]

    cmd_best_top3: Dict[str, List[Dict[str, Any]]] = {}
    for cid in cmd_ids:
        all_rows = [r for r in phase2_full_matrix if r["commander_id"] == cid]
        qual_rows = [dict(r, unfiltered_fallback=False) for r in all_rows if _qualifies(r, min_t)]
        if qual_rows:
            chosen = qual_rows
        else:
            chosen = [dict(r, unfiltered_fallback=True) for r in all_rows]
        chosen.sort(key=lambda r: (r["avg_placement"], -r["delta_vs_free"], -r["avg_reward"]))
        cmd_best_top3[cid] = chosen[:3]

    return {
        "phase2_best_overall_combos_top25": best_overall_top25,
        "phase2_top_uplift_combos_top25": top_uplift_top25,
        "phase2_commander_best_synergies_top3": cmd_best_top3,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="MCGG 2-Stage CRN + Tapering Soft-Logit-Bias Parallel Commander x Synergy Experiment"
    )
    parser.add_argument("--project-root", type=str, default=None, help="Path to mcgg_rl_pipeline root.")
    parser.add_argument(
        "--onnx",
        type=str,
        default=None,
        help="Path to trained ONNX policy (default: auto-resolved via resolve_default_onnx_path).",
    )
    parser.add_argument(
        "--prefer-best-model",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="When --onnx is omitted, prefer checkpoints/best/ppo_mcgg_best.onnx over checkpoints/ppo_mcgg.onnx (default: True).",
    )
    parser.add_argument(
        "--summary-min-active",
        type=float,
        default=0.40,
        help="Minimum target_active_rate filter for Phase 2 summary tables (default: 0.40).",
    )
    parser.add_argument(
        "--summary-min-tstat",
        type=float,
        default=0.0,
        help="Minimum t_stat_vs_free filter for best-overall and per-commander top-3 summaries (default: 0.0).",
    )
    parser.add_argument(
        "--summary-min-tstat-uplift",
        type=float,
        default=1.50,
        help="Minimum t_stat_vs_free filter for phase2_top_uplift_combos_top25 (default: 1.50).",
    )
    parser.add_argument(
        "--preset",
        type=str,
        default="balanced",
        choices=["fast", "balanced", "full"],
        help="Speed/accuracy preset: fast (20/10, top6), balanced (40/16, top8, default), full (80/30, all 20).",
    )
    parser.add_argument("--phase1-episodes", type=int, default=None, help="Override Phase 1 CRN episodes per Commander.")
    parser.add_argument("--phase2-episodes", type=int, default=None, help="Override Phase 2 CRN episodes per cell.")
    parser.add_argument(
        "--top-k-synergies",
        type=int,
        default=None,
        help="Per-commander Top-K synergies from Phase 1 to test in Phase 2 (0 = all synergies).",
    )
    parser.add_argument(
        "--resume-state",
        type=str,
        default=None,
        help="Optional atomic checkpoint JSON path to resume interrupted runs safely.",
    )
    parser.add_argument(
        "--checkpoint-interval",
        type=int,
        default=20,
        help="Persist resume checkpoint every N completed tasks (default: 20).",
    )
    parser.add_argument("--logit-bias", type=float, default=1.8, help="Base soft-logit bias for Phase 2 steering.")
    parser.add_argument(
        "--smart-bot-ratio",
        type=float,
        default=0.85,
        help="In-memory override for lobby_bots.smart_bot_ratio (never modifies config on disk).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=0,
        help="Number of CPU worker processes (0 = auto: max(1, min(12, cpu_count - 1))).",
    )
    parser.add_argument("--base-seed", type=int, default=7000, help="Base CRN seed for Phase 1 (Phase 2 uses base_seed + 10000).")
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output JSON path (default: <project_root>/checkpoints/synergy_experiment.json).",
    )
    parser.add_argument(
        "--commanders",
        type=str,
        default=None,
        help="Optional comma-separated subset of commander IDs (default: all 21).",
    )
    parser.add_argument(
        "--synergies",
        type=str,
        default=None,
        help="Optional comma-separated subset of synergy IDs (default: all 20).",
    )
    parser.add_argument(
        "--obs-schema-version",
        type=str,
        default=None,
        choices=["3.0.0"],
        help="Canonical observation schema version ('3.0.0'->1759); non-1759 ONNX models fail fast.",
    )
    return parser


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()
    project_root = resolve_project_root(args.project_root)
    from src.rl_utils import resolve_default_onnx_path

    onnx_path = resolve_default_onnx_path(
        project_root,
        explicit_onnx=args.onnx,
        prefer_best=bool(args.prefer_best_model),
    )
    out_path = Path(args.output) if args.output else (project_root / "checkpoints" / "synergy_experiment.json")
    if not out_path.is_absolute():
        out_path = project_root / out_path

    cmd_filter = [x.strip() for x in args.commanders.split(",") if x.strip()] if args.commanders else None
    syn_filter = [x.strip() for x in args.synergies.split(",") if x.strip()] if args.synergies else None

    preset_key, p1_eps, p2_eps, top_k_syns = resolve_synergy_experiment_preset(
        preset=args.preset,
        phase1_episodes=args.phase1_episodes,
        phase2_episodes=args.phase2_episodes,
        top_k_synergies=args.top_k_synergies,
    )
    resume_p = Path(args.resume_state) if args.resume_state else None
    run_synergy_experiment(
        project_root=project_root,
        onnx_path=onnx_path,
        phase1_episodes=p1_eps,
        phase2_episodes=p2_eps,
        logit_bias=args.logit_bias,
        smart_bot_ratio=args.smart_bot_ratio,
        workers=args.workers,
        base_seed=args.base_seed,
        output_path=out_path,
        commander_filter=cmd_filter,
        synergy_filter=syn_filter,
        obs_schema_version=args.obs_schema_version,
        summary_min_active=args.summary_min_active,
        summary_min_tstat=args.summary_min_tstat,
        summary_min_tstat_uplift=args.summary_min_tstat_uplift,
        preset=preset_key,
        top_k_synergies=top_k_syns,
        resume_state_path=resume_p,
        checkpoint_interval=args.checkpoint_interval,
    )


if __name__ == "__main__":
    main()
