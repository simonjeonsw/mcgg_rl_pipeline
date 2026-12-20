"""Domain 5 (`benchmarks`, tier=`stress`): Sharded exhaustive 37-commander 914-pool stress & 3x30ep baseline benchmarks.

Runs under `--profile full` or `--domains benchmarks`. Manages its own ProcessPoolExecutor
fan-out cleanly from the main process (`parallel_safe=False` at top-level to prevent nested pools).
"""

from __future__ import annotations

import concurrent.futures
import math
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from src.config_loader import load_config
from src.local_infer_runner import meta_hybrid_action
from src.rl_utils import resolve_commander_pool, resolve_max_episode_steps
from src.sim_env import MCGGSimEnv
from verification.common import _assert, _run_baseline, _total_pool_copies_accounted
from verification.registry import register_suite, resolve_worker_count


def _worker_pool914_shard(
    project_root_str: str,
    commander_slice: List[Tuple[int, str]],
    base_seed: int,
) -> int:
    """Top-level picklable shard worker for exhaustive step-by-step 914 pool conservation."""
    for env_k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(env_k, "1")
    root = Path(project_root_str).resolve()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

    cfg = load_config(root / "configs" / "mcgg_config.json")
    cfg.raw["obs_schema_version"] = "3.0.0"
    expected_pool = sum(int(cfg.pool_sizes_by_cost.get(u.cost, 10)) for u in cfg.units)
    _assert(expected_pool == 914, f"Expected 914 shared pool, got {expected_pool}")
    max_ep_steps = resolve_max_episode_steps(cfg)

    env = MCGGSimEnv(config=cfg, seed=base_seed)
    total_steps = 0
    for idx_c, cid in commander_slice:
        _, s_info = env.reset(seed=base_seed + idx_c, options={"commander_id": cid})
        done_s = False
        steps_s = 0
        while not done_s and steps_s < max_ep_steps:
            assert env.state is not None
            acct = _total_pool_copies_accounted(env)
            _assert(acct == 914, f"Pool conservation violated for cmd={cid} step={steps_s}: {acct} != 914")
            for u in cfg.units:
                rem = int(env.state.pool_remaining.get(u.id, 0))
                cap = int(cfg.pool_sizes_by_cost.get(u.cost, 10))
                _assert(0 <= rem <= cap, f"Pool bounds violated for {u.id}: {rem} not in [0, {cap}]")
            act_s = meta_hybrid_action(env.state, s_info["action_mask"], cfg)
            _, _, term_s, trunc_s, s_info = env.step(int(act_s))
            done_s = term_s or trunc_s
            steps_s += 1
            total_steps += 1
        _assert(done_s, f"37-cmd pool stress ep for {cid} hit step cap {max_ep_steps}")
        _assert(_total_pool_copies_accounted(env) == 914, f"End-of-episode pool != 914 for cmd={cid}")
    return total_steps


def _worker_baseline_mode(
    project_root_str: str,
    mode: str,
    episodes: int,
    base_seed: int,
) -> Tuple[str, Dict[str, float]]:
    """Top-level picklable worker executing a single baseline policy benchmark."""
    for env_k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(env_k, "1")
    root = Path(project_root_str).resolve()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    cfg = load_config(root / "configs" / "mcgg_config.json")
    return mode, _run_baseline(cfg, mode, episodes=episodes, base_seed=base_seed)


@register_suite(
    name="pool914_37cmd_exhaustive_stress",
    domain="benchmarks",
    tier="stress",
    parallel_safe=False,
    description="Consolidated sharded exhaustive 37-commander step-by-step 914 shared-pool conservation stress test.",
)
def verify_pool914_37cmd_exhaustive_stress(
    project_root: Path,
    options: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Exhaustive 37-commander v3.0.0 step-by-step 914-pool conservation stress (sharded across CPU workers)."""
    opts = options or {}
    workers = resolve_worker_count(opts.get("workers", "auto"))
    base_seed = int(opts.get("pool_stress_seed", 28200))

    cfg = load_config(project_root / "configs" / "mcgg_config.json")
    cfg.raw["obs_schema_version"] = "3.0.0"
    pool_v3 = resolve_commander_pool(cfg)
    _assert(len(pool_v3) == 37, f"Expected 37 canonical commanders, got {len(pool_v3)}")

    indexed_cmds: List[Tuple[int, str]] = list(enumerate(pool_v3))
    n_shards = min(workers, len(indexed_cmds))

    if n_shards <= 1:
        total_steps = _worker_pool914_shard(str(project_root.resolve()), indexed_cmds, base_seed)
    else:
        shards: List[List[Tuple[int, str]]] = [indexed_cmds[i::n_shards] for i in range(n_shards)]
        total_steps = 0
        with concurrent.futures.ProcessPoolExecutor(max_workers=n_shards) as pool:
            futs = [
                pool.submit(_worker_pool914_shard, str(project_root.resolve()), shard, base_seed)
                for shard in shards
            ]
            for fut in concurrent.futures.as_completed(futs):
                total_steps += int(fut.result())

    return {
        "status": "passed",
        "commanders_verified": len(pool_v3),
        "shared_pool_invariant": 914,
        "total_steps_verified": total_steps,
        "shards_used": n_shards,
    }


@register_suite(
    name="baseline_benchmark_suite",
    domain="benchmarks",
    tier="stress",
    parallel_safe=False,
    description="Parallelized 3-policy baseline benchmark (random, greedy_economy, smart_reroll).",
)
def verify_baseline_benchmark_suite(
    project_root: Path,
    options: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Run deterministic baseline policies in parallel over `--baseline-episodes` (default 30)."""
    opts = options or {}
    episodes = max(1, int(opts.get("baseline_episodes", 30)))
    workers = resolve_worker_count(opts.get("workers", "auto"))
    base_seed = int(opts.get("baseline_seed", 1000))
    modes = ("random", "greedy_economy", "smart_reroll")

    stats_by_mode: Dict[str, Dict[str, float]] = {}
    if workers <= 1:
        cfg = load_config(project_root / "configs" / "mcgg_config.json")
        for m in modes:
            stats_by_mode[m] = _run_baseline(cfg, m, episodes=episodes, base_seed=base_seed)
    else:
        with concurrent.futures.ProcessPoolExecutor(max_workers=min(workers, len(modes))) as pool:
            futs = [
                pool.submit(_worker_baseline_mode, str(project_root.resolve()), m, episodes, base_seed)
                for m in modes
            ]
            for fut in concurrent.futures.as_completed(futs):
                m_name, m_stats = fut.result()
                stats_by_mode[m_name] = m_stats

    random_stats = stats_by_mode["random"]
    greedy_stats = stats_by_mode["greedy_economy"]
    smart_stats = stats_by_mode["smart_reroll"]

    _assert(
        math.isfinite(random_stats["avg_reward"])
        and math.isfinite(greedy_stats["avg_reward"])
        and math.isfinite(smart_stats["avg_reward"]),
        "Non-finite benchmark reward",
    )
    if episodes >= 10:
        _assert(
            smart_stats["avg_3star_per_game"] > 0.2,
            f"Expected SmartRerollMergeBaseline avg_3star_per_game > 0.2, got {smart_stats['avg_3star_per_game']}",
        )

    return {
        "status": "passed",
        "episodes_per_policy": episodes,
        "workers_used": min(workers, len(modes)),
        "benchmarks": {
            "RandomMaskedPolicy": random_stats,
            "GreedyEconomyMergeBaseline": greedy_stats,
            "SmartRerollMergeBaseline": smart_stats,
        },
    }
