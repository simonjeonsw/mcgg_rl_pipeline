"""Shared verification helpers, assertions, pool accounting, and cross-version shims."""

from __future__ import annotations

import os
import random
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.local_infer_runner import _heuristic_fallback_action, smart_reroll_merge_action
from src.sim_env import MCGGSimEnv


def ensure_project_on_syspath(project_root: Path) -> None:
    """Ensure `project_root` is importable in both main and spawned worker processes."""
    root_str = str(project_root.resolve())
    if root_str not in sys.path:
        sys.path.insert(0, root_str)


def resolve_screenshot_dir(project_root: Path) -> Optional[Path]:
    """Locate optional live-screenshot fixtures via env var `MCGG_SCREENSHOT_DIR` or relative data dir."""
    cands: List[Path] = []
    env_dir = os.environ.get("MCGG_SCREENSHOT_DIR", "").strip()
    if env_dir:
        cands.append(Path(env_dir))
    cands.append(project_root / "data" / "In_game_Screen")
    return next((d for d in cands if d.exists()), None)


def _attach_callback_env(cb_obj: Any, env_obj: Any) -> None:
    """Attach a mock VecEnv to an SB3 callback safely across SB3 <2.9 and >=2.9 (read-only property)."""
    cb_obj._training_env = env_obj
    cb_obj.model = type("_DummyCallbackModel", (), {"get_env": staticmethod(lambda e=env_obj: e)})()
    try:
        cb_obj.training_env = env_obj
    except AttributeError:
        pass


def _assert(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


def _total_pool_copies_accounted(env: MCGGSimEnv) -> int:
    """Count `sum(pool_remaining) + held_copies - minted_clone_copies` and assert pool bounds [0, max_pool]."""
    assert env.state is not None
    for u in env.config.units:
        rem = int(env.state.pool_remaining.get(u.id, 0))
        max_p = int(env.config.pool_sizes_by_cost.get(u.cost, 999))
        _assert(0 <= rem <= max_p, f"Pool bounds violated for {u.id}: rem={rem}, max_pool={max_p}")
    total = sum(env.state.pool_remaining.values())
    for uid in env.state.shop:
        if uid is not None:
            total += 1
    for inst in env.state.board:
        mc = env._merge_count_for_unit(inst.unit_id)
        total += (mc ** (inst.star - 1)) + inst.alice_stacks
    for inst in env.state.bench:
        if inst is not None:
            mc = env._merge_count_for_unit(inst.unit_id)
            total += (mc ** (inst.star - 1)) + inst.alice_stacks
    total -= int(getattr(env.state, "minted_clone_copies", 0))
    if env.lobby is not None:
        total += env.lobby.total_units_held_copies()
        total -= env.lobby.total_minted_clone_copies()
    return total


def _run_baseline(
    cfg: Any,
    mode: str,
    episodes: int = 30,
    base_seed: int = 1000,
) -> Dict[str, float]:
    """Run a deterministic baseline policy ('random', 'greedy_economy', 'smart_reroll') over N episodes."""
    env = MCGGSimEnv(config=cfg, seed=base_seed)
    rng = random.Random(777)
    tot_rew = 0.0
    tot_round = 0
    tot_wins = 0
    tot_placement = 0
    top4_cnt = 0
    win1_cnt = 0
    tot_2star = 0
    tot_3star = 0
    for ep in range(episodes):
        _, inf = env.reset(seed=base_seed + ep)
        done_ep = False
        steps_ep = 0
        while not done_ep and steps_ep < 800:
            mask = inf["action_mask"]
            if mode == "random":
                legal = [i for i, m in enumerate(mask) if m == 1]
                act = rng.choice(legal)
            elif mode in ("greedy", "greedy_economy"):
                act = _heuristic_fallback_action(env.state, mask, cfg)
            else:
                act = smart_reroll_merge_action(env.state, mask, cfg)
            _, r, term, trunc, inf = env.step(act)
            tot_rew += float(r)
            done_ep = term or trunc
            steps_ep += 1
        rank = int(inf.get("placement", 0)) or 8
        tot_placement += rank
        if rank <= 4:
            top4_cnt += 1
        if rank == 1:
            win1_cnt += 1
        tot_2star += int(inf.get("star_2_upgrades", 0))
        tot_3star += int(inf.get("star_3_upgrades", 0))
        tot_round += int(inf.get("round", 1))
        tot_wins += int(inf.get("wins", 0))
    return {
        "avg_placement": round(tot_placement / episodes, 3),
        "top4_rate": round(top4_cnt / episodes, 4),
        "win1_rate": round(win1_cnt / episodes, 4),
        "avg_3star_per_game": round(tot_3star / episodes, 3),
        "avg_3star_units_per_game": round(tot_3star / episodes, 3),
        "avg_2star_per_game": round(tot_2star / episodes, 3),
        "avg_round": round(tot_round / episodes, 2),
        "avg_wins": round(tot_wins / episodes, 2),
        "avg_reward": round(tot_rew / episodes, 3),
    }
