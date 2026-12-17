"""Offline statistical calibration for fast analytic bot-vs-bot combat vs exact spatial combat.

Runs N same-seed, commander-stratified episodes per mode (`exact` vs `fast`) using
`MetaHybridBaseline` and evaluates:
  (a) Agent placement difference (mean diff + 95% CI),
  (b) Per-bot elimination round distribution across all 7*N lobby bots (mean diff + 95% CI + 2-sample KS stat),
  (c) Average episode round difference (mean diff + 95% CI),
  (d) Wall-clock throughput speedup.

Pass/fail thresholds are loaded strictly from `configs/mcgg_config.json["lobby_bots"]["fast_combat"]["calibration"]`.
Does NOT modify `fast_bot_vs_bot_combat` default (`false`) on disk.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.config_loader import MCGGConfig, load_config, resolve_project_root
from src.local_infer_runner import meta_hybrid_action
from src.rl_utils import (
    SUPPORTED_OBS_SCHEMAS,
    compute_fast_combat_config_fingerprint,
    get_git_commit_hash,
    get_project_version,
    resolve_commander_pool,
    resolve_max_episode_steps,
)
from src.sim_env import MCGGSimEnv


def _mean_and_ci95(values: List[float]) -> Tuple[float, float, float]:
    n = len(values)
    if n == 0:
        return 0.0, 0.0, 0.0
    mean = sum(values) / n
    if n < 2:
        return mean, mean, mean
    var = sum((x - mean) ** 2 for x in values) / (n - 1)
    half = 1.96 * math.sqrt(var / n)
    return mean, mean - half, mean + half


def _two_sample_mean_diff_ci95(a: List[float], b: List[float]) -> Dict[str, float]:
    """Welch 95% CI for mean(b) - mean(a) (fast - exact)."""
    na, nb = len(a), len(b)
    ma = sum(a) / max(1, na)
    mb = sum(b) / max(1, nb)
    va = sum((x - ma) ** 2 for x in a) / max(1, na - 1) if na > 1 else 0.0
    vb = sum((x - mb) ** 2 for x in b) / max(1, nb - 1) if nb > 1 else 0.0
    se = math.sqrt((va / max(1, na)) + (vb / max(1, nb)))
    diff = mb - ma
    half = 1.96 * se
    return {
        "exact_mean": round(ma, 4),
        "fast_mean": round(mb, 4),
        "diff_fast_minus_exact": round(diff, 4),
        "se": round(se, 4),
        "ci95_low": round(diff - half, 4),
        "ci95_high": round(diff + half, 4),
    }


def _ks_2samp_stat(a: List[float], b: List[float]) -> Dict[str, float]:
    """Compute exact two-sample Kolmogorov-Smirnov D statistic and asymptotic p-value."""
    if not a or not b:
        return {"ks_stat": 0.0, "p_value_asymp": 1.0}
    sa = sorted(a)
    sb = sorted(b)
    na, nb = len(sa), len(sb)
    ia = ib = 0
    d_max = 0.0
    while ia < na and ib < nb:
        if sa[ia] < sb[ib]:
            val = sa[ia]
            while ia < na and sa[ia] == val:
                ia += 1
        elif sb[ib] < sa[ia]:
            val = sb[ib]
            while ib < nb and sb[ib] == val:
                ib += 1
        else:
            val = sa[ia]
            while ia < na and sa[ia] == val:
                ia += 1
            while ib < nb and sb[ib] == val:
                ib += 1
        d = abs((ia / na) - (ib / nb))
        if d > d_max:
            d_max = d
    # Asymptotic Kolmogorov distribution survival function
    en = math.sqrt((na * nb) / (na + nb))
    lam = (en + 0.12 + 0.11 / max(1e-8, en)) * d_max
    if lam <= 0.0:
        p_val = 1.0
    else:
        s = 0.0
        for k in range(1, 20):
            s += ((-1) ** (k - 1)) * math.exp(-2.0 * (k * lam) ** 2)
        p_val = max(0.0, min(1.0, 2.0 * s))
    return {"ks_stat": round(d_max, 5), "p_value_asymp": round(p_val, 5)}


def _run_mode(
    config: MCGGConfig,
    fast_mode: bool,
    episodes: int,
    base_seed: int,
) -> Dict[str, Any]:
    cfg = copy.deepcopy(config)
    cfg.raw.setdefault("lobby_bots", {})["fast_bot_vs_bot_combat"] = bool(fast_mode)
    env = MCGGSimEnv(config=cfg, seed=base_seed, obs_noise_dropout_prob=0.0, structured_obs_dropout=0.0)
    cmd_pool = resolve_commander_pool(cfg) if cfg.feature_flags.use_commanders else []
    max_steps = resolve_max_episode_steps(cfg)

    placements: List[float] = []
    rounds: List[float] = []
    elim_rounds_all: List[float] = []
    elim_rounds_eliminated_only: List[float] = []
    total_steps = 0
    cap_hits = 0

    t0 = time.perf_counter()
    for ep in range(episodes):
        reset_opts = {"commander_id": cmd_pool[ep % len(cmd_pool)]} if cmd_pool else None
        _, info = env.reset(seed=base_seed + ep, options=reset_opts)
        num_bots = len(env.lobby.bots) if env.lobby is not None else 0
        bot_elim: List[int] = [-1] * num_bots
        done = False
        steps = 0
        while not done and steps < max_steps:
            act = meta_hybrid_action(env.state, info["action_mask"], cfg)
            _, _, term, trunc, info = env.step(int(act))
            done = term or trunc
            steps += 1
            total_steps += 1
            if env.lobby is not None and env.state is not None:
                cur_rnd = int(env.state.round_num)
                for bi, bot in enumerate(env.lobby.bots):
                    if bot_elim[bi] < 0 and not bot.alive:
                        bot_elim[bi] = cur_rnd
        if not done:
            cap_hits += 1
        final_rnd = int(info.get("round", 1))
        rank = int(info.get("placement", 0)) or 8
        placements.append(float(rank))
        rounds.append(float(final_rnd))
        for er in bot_elim:
            if er > 0:
                elim_rounds_eliminated_only.append(float(er))
                elim_rounds_all.append(float(er))
            else:
                elim_rounds_all.append(float(final_rnd + 1))

    elapsed = max(1e-6, time.perf_counter() - t0)
    return {
        "fast_mode": bool(fast_mode),
        "episodes": episodes,
        "total_steps": total_steps,
        "elapsed_sec": round(elapsed, 3),
        "steps_per_sec": round(total_steps / elapsed, 2),
        "cap_hits": cap_hits,
        "placements": placements,
        "rounds": rounds,
        "elim_rounds_all": elim_rounds_all,
        "elim_rounds_eliminated_only": elim_rounds_eliminated_only,
    }


def calibrate_fast_combat(
    project_root: Path,
    episodes: int = 300,
    base_seed: int = 9000,
    obs_schema_version: str = "3.0.0",
    output_path: Path | None = None,
) -> Dict[str, Any]:
    config = load_config(project_root / "configs" / "mcgg_config.json")
    config.raw["obs_schema_version"] = str(obs_schema_version)
    cal_cfg = config.raw["lobby_bots"]["fast_combat"]["calibration"]
    max_place_diff = float(cal_cfg["max_agent_placement_diff"])
    max_round_diff = float(cal_cfg["max_avg_round_diff"])
    max_elim_ks = float(cal_cfg["max_elim_round_ks"])
    min_speedup = float(cal_cfg["min_speedup"])
    config_fingerprint = compute_fast_combat_config_fingerprint(config, config.obs_schema_version)

    print(
        f"[calibrate_fast_combat] Starting N={episodes} eps/mode "
        f"(seed={base_seed}, obs_schema={obs_schema_version}, commanders={len(resolve_commander_pool(config))})..."
    )
    exact_res = _run_mode(config, fast_mode=False, episodes=episodes, base_seed=base_seed)
    print(
        f"  Exact spatial: avg_place={sum(exact_res['placements'])/episodes:.3f}, "
        f"avg_round={sum(exact_res['rounds'])/episodes:.2f}, "
        f"speed={exact_res['steps_per_sec']:.1f} steps/s ({exact_res['elapsed_sec']:.1f}s)"
    )
    fast_res = _run_mode(config, fast_mode=True, episodes=episodes, base_seed=base_seed)
    print(
        f"  Fast analytic: avg_place={sum(fast_res['placements'])/episodes:.3f}, "
        f"avg_round={sum(fast_res['rounds'])/episodes:.2f}, "
        f"speed={fast_res['steps_per_sec']:.1f} steps/s ({fast_res['elapsed_sec']:.1f}s)"
    )

    place_cmp = _two_sample_mean_diff_ci95(exact_res["placements"], fast_res["placements"])
    round_cmp = _two_sample_mean_diff_ci95(exact_res["rounds"], fast_res["rounds"])
    elim_all_cmp = _two_sample_mean_diff_ci95(exact_res["elim_rounds_all"], fast_res["elim_rounds_all"])
    elim_only_cmp = _two_sample_mean_diff_ci95(
        exact_res["elim_rounds_eliminated_only"], fast_res["elim_rounds_eliminated_only"]
    )
    ks_all = _ks_2samp_stat(exact_res["elim_rounds_all"], fast_res["elim_rounds_all"])
    ks_elim_only = _ks_2samp_stat(
        exact_res["elim_rounds_eliminated_only"], fast_res["elim_rounds_eliminated_only"]
    )

    speedup = round(fast_res["steps_per_sec"] / max(1e-6, exact_res["steps_per_sec"]), 3)
    checks = {
        "agent_placement_diff_ok": abs(place_cmp["diff_fast_minus_exact"]) <= max_place_diff,
        "avg_round_diff_ok": abs(round_cmp["diff_fast_minus_exact"]) <= max_round_diff,
        "bot_elim_round_ks_ok": ks_all["ks_stat"] <= max_elim_ks,
        "speedup_ok": bool(speedup >= min_speedup),
    }
    passed = all(checks.values())

    report: Dict[str, Any] = {
        "calibrated_at_utc": datetime.now(timezone.utc).isoformat(),
        "project_version": get_project_version(config),
        "git_commit": get_git_commit_hash(project_root),
        "obs_schema_version": config.obs_schema_version,
        "config_fingerprint": config_fingerprint,
        "episodes_per_mode": int(episodes),
        "base_seed": int(base_seed),
        "thresholds": {
            "max_agent_placement_diff": max_place_diff,
            "max_avg_round_diff": max_round_diff,
            "max_elim_round_ks": max_elim_ks,
            "min_speedup": min_speedup,
        },
        "throughput": {
            "exact_steps_per_sec": exact_res["steps_per_sec"],
            "fast_steps_per_sec": fast_res["steps_per_sec"],
            "exact_elapsed_sec": exact_res["elapsed_sec"],
            "fast_elapsed_sec": fast_res["elapsed_sec"],
            "speedup_ratio": speedup,
            "exact_cap_hits": exact_res["cap_hits"],
            "fast_cap_hits": fast_res["cap_hits"],
        },
        "agent_placement": place_cmp,
        "avg_round": round_cmp,
        "bot_elim_round_all_bots": {
            "n_exact_bots": len(exact_res["elim_rounds_all"]),
            "n_fast_bots": len(fast_res["elim_rounds_all"]),
            **elim_all_cmp,
            **ks_all,
        },
        "bot_elim_round_eliminated_only": {
            "n_exact_bots": len(exact_res["elim_rounds_eliminated_only"]),
            "n_fast_bots": len(fast_res["elim_rounds_eliminated_only"]),
            **elim_only_cmp,
            **ks_elim_only,
        },
        "checks": checks,
        "passed": passed,
    }

    out = output_path if output_path is not None else (project_root / "checkpoints" / "fast_combat_calibration.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[calibrate_fast_combat] Saved report -> {out}")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Offline calibration of fast analytic vs exact spatial bot combat.")
    parser.add_argument("--project-root", type=str, default=None)
    parser.add_argument("--episodes", type=int, default=300, help="Episodes per mode (default 300).")
    parser.add_argument("--base-seed", type=int, default=9000, help="Base seed (default 9000).")
    parser.add_argument(
        "--obs-schema-version",
        type=str,
        default="3.0.0",
        choices=list(SUPPORTED_OBS_SCHEMAS),
        help="Observation schema version (default 3.0.0 for all 37 commanders).",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output JSON path (default checkpoints/fast_combat_calibration.json).",
    )
    args = parser.parse_args()
    root = resolve_project_root(args.project_root)
    out = Path(args.output) if args.output else None
    if out is not None and not out.is_absolute():
        out = root / out
    calibrate_fast_combat(
        project_root=root,
        episodes=args.episodes,
        base_seed=args.base_seed,
        obs_schema_version=args.obs_schema_version,
        output_path=out,
    )


if __name__ == "__main__":
    main()
