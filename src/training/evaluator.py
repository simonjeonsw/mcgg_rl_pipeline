"""3-Track evaluator (Heuristic, Frozen AI League, CV-Occluded) & model selection scoring.

Extracted from `src/train_ppo.py` as real implementations (re-exported by `src.train_ppo`
for 100% backward compatibility).
"""

from __future__ import annotations

import copy
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.config_loader import MCGGConfig
from src.rl_utils import (
    compute_commander_uncertainty_stats,
    resolve_commander_pool,
    resolve_max_episode_steps,
)
from src.sim_env import MCGGSimEnv

logger = logging.getLogger(__name__)


def compute_model_selection_score(
    heuristic_res: Dict[str, Any],
    league_res: Optional[Dict[str, Any]] = None,
    metric: str = "heuristic",
) -> float:
    """Lower-is-better score for best-model arbitration across heuristic/league/composite tracks."""
    m = str(metric or "heuristic").strip().lower()
    h_p = float(heuristic_res.get("avg_placement", float("inf")))
    if m == "heuristic":
        return h_p
    if m not in ("league", "composite"):
        raise ValueError(f"Unsupported best_selection_metric={metric!r}; expected one of ('heuristic', 'league', 'composite').")
    if league_res is None or league_res.get("avg_placement") is None:
        logger.warning(
            "best_selection_metric=%r requested without league evaluation result; falling back to heuristic avg_placement=%.3f",
            m,
            h_p,
        )
        return h_p
    l_p = float(league_res["avg_placement"])
    if m == "league":
        return l_p
    return 0.5 * h_p + 0.5 * l_p


def _compute_best_selection_score(
    metric: str,
    heuristic_eval: Dict[str, Any],
    league_eval: Optional[Dict[str, Any]] = None,
) -> float:
    """Backward-compatible wrapper around compute_model_selection_score()."""
    return compute_model_selection_score(heuristic_eval, league_eval, metric=metric)


def _normalize_eval_summary(stats: Optional[Dict[str, Any]], track_name: str) -> Optional[Dict[str, Any]]:
    """Build compact normalized evaluation summary without dropping legacy keys."""
    if not stats:
        return None
    return {
        "track": track_name,
        "episodes": int(stats.get("episodes", 0)),
        "avg_placement": stats.get("avg_placement"),
        "avg_reward": stats.get("avg_reward"),
        "top4_rate": stats.get("top4_rate"),
        "win_rate": stats.get("win_rate", stats.get("win1_rate")),
        "win1_rate": stats.get("win1_rate", stats.get("win_rate")),
        "avg_round": stats.get("avg_round"),
        "worst_commander_id": stats.get("worst_commander_id"),
        "worst_commander_avg_place": stats.get("worst_commander_avg_place"),
        "eval_cap_hits": int(stats.get("eval_cap_hits", 0)),
    }


def _evaluate_policy(
    model: Any,
    config: MCGGConfig,
    episodes: int = 50,
    base_seed: int = 5000,
    stratify_commanders: bool = True,
    opponent_onnx_path: Optional[str] = None,
    opponent_ratio: float = 0.0,
    cv_occluded_mode: bool = False,
) -> Dict[str, Any]:
    import numpy as np  # type: ignore

    # Always evaluate against exact spatial bot combat; toggle opponent league or CV-occluded track via args
    eval_cfg = copy.deepcopy(config)
    eval_cfg.raw.setdefault("lobby_bots", {})["fast_bot_vs_bot_combat"] = False
    env = MCGGSimEnv(
        config=eval_cfg,
        seed=base_seed,
        obs_noise_dropout_prob=0.0,
        structured_obs_dropout=0.0,
        cv_episode_dropout_prob=0.0,
    )
    if opponent_onnx_path and opponent_ratio > 0.0:
        opp_p = Path(opponent_onnx_path)
        if not opp_p.exists():
            raise FileNotFoundError(
                f"Track-2 frozen AI league opponent ONNX not found: {opp_p}"
            )
        try:
            from src.local_infer_runner import OnnxPolicyRunner

            sp_runner = OnnxPolicyRunner(
                opp_p,
                expected_obs_dim=env.obs_n,
                expected_action_dim=env.action_n,
                deterministic=True,
                seed=int(base_seed) + 7777,
            )
            env.set_self_play_policy(
                sp_runner.predict_action,
                ratio=float(opponent_ratio),
                batch_policy_fn=sp_runner.predict_actions_batch,
            )
        except Exception as exc:
            raise RuntimeError(
                f"Track-2 frozen AI league opponent ONNX load/bind failed for {opp_p}: {exc}"
            ) from exc
    cmd_pool = resolve_commander_pool(eval_cfg) if (stratify_commanders and eval_cfg.feature_flags.use_commanders) else []
    max_steps = resolve_max_episode_steps(eval_cfg)

    tot_rew = 0.0
    tot_round = 0
    tot_wins = 0
    tot_placement = 0
    top4_count = 0
    win1_count = 0
    tot_2star = 0
    tot_3star = 0
    eval_cap_hits = 0
    cmd_places: Dict[str, List[int]] = {}
    assigned_commanders: List[str] = []

    for ep in range(episodes):
        reset_opts: Dict[str, Any] = {}
        if cmd_pool:
            reset_opts["commander_id"] = cmd_pool[ep % len(cmd_pool)]
        if cv_occluded_mode:
            reset_opts["cv_occluded"] = True
        reset_opts_arg = reset_opts if reset_opts else None
        obs, info = env.reset(seed=base_seed + ep, options=reset_opts_arg)
        ep_cmd = str(env.state.commander_id) if env.state is not None else ""
        assigned_commanders.append(ep_cmd)
        done = False
        steps = 0
        while not done and steps < max_steps:
            mask = np.asarray(info["action_mask"], dtype=bool)
            action, _ = model.predict(
                np.asarray(obs, dtype=np.float32),
                action_masks=mask,
                deterministic=True,
            )
            obs, r, term, trunc, info = env.step(int(action))
            tot_rew += float(r)
            done = term or trunc
            steps += 1
        if not done:
            eval_cap_hits += 1
            print(
                f"[train_ppo] WARNING: eval episode {ep} (seed={base_seed + ep}, cmd={ep_cmd}) "
                f"hit step cap {max_steps} without terminating."
            )
        rank = int(info.get("placement", 0)) or 8
        tot_placement += rank
        if ep_cmd:
            cmd_places.setdefault(ep_cmd, []).append(rank)
        if rank <= 4:
            top4_count += 1
        if rank == 1:
            win1_count += 1
        tot_2star += int(info.get("star_2_upgrades", 0))
        tot_3star += int(info.get("star_3_upgrades", 0))
        tot_round += int(info.get("round", 1))
        tot_wins += int(info.get("wins", 0))

    per_cmd_avg = {cid: round(sum(ps) / len(ps), 3) for cid, ps in sorted(cmd_places.items())}
    worst_cmd_id = max(per_cmd_avg, key=lambda k: per_cmd_avg[k]) if per_cmd_avg else None
    worst_cmd_avg = per_cmd_avg[worst_cmd_id] if worst_cmd_id is not None else None
    cmd_unc = compute_commander_uncertainty_stats(cmd_places)

    return {
        "episodes": episodes,
        "stratified_commanders": bool(cmd_pool),
        "unique_commanders_evaluated": len(per_cmd_avg),
        "avg_placement": round(tot_placement / episodes, 3),
        "top4_rate": round(top4_count / episodes, 4),
        "win1_rate": round(win1_count / episodes, 4),
        "avg_3star_units_per_game": round(tot_3star / episodes, 3),
        "avg_2star_units_per_game": round(tot_2star / episodes, 3),
        "avg_round": round(tot_round / episodes, 2),
        "avg_wins": round(tot_wins / episodes, 2),
        "avg_reward": round(tot_rew / episodes, 3),
        "eval_cap_hits": eval_cap_hits,
        "worst_commander_id": worst_cmd_id,
        "worst_commander_avg_place": worst_cmd_avg,
        "worst_commander_noise_floor": cmd_unc["worst_commander_noise_floor"],
        "per_commander_avg_placement": per_cmd_avg,
        "per_commander_n": cmd_unc["per_commander_n"],
        "per_commander_se": cmd_unc["per_commander_se"],
    }


def _greedy_economy_merge_action(state: Any, mask: List[int], config: MCGGConfig) -> int:
    """Single-source-of-truth alias delegating to `_heuristic_fallback_action` in `src/local_infer_runner.py`."""
    from src.local_infer_runner import _heuristic_fallback_action

    return int(_heuristic_fallback_action(state, mask, config))


def _evaluate_baselines(
    config: MCGGConfig,
    episodes: int = 50,
    base_seed: int = 5000,
    stratify_commanders: bool = True,
) -> Dict[str, Dict[str, Any]]:
    """Evaluate MetaHybridBaseline, GreedyEconomyMergeBaseline, & SmartRerollMergeBaseline on exact same seeds/commanders as PPO."""
    from src.local_infer_runner import meta_hybrid_action, smart_reroll_merge_action

    eval_cfg = copy.deepcopy(config)
    eval_cfg.raw.setdefault("lobby_bots", {})["fast_bot_vs_bot_combat"] = False
    cmd_pool = resolve_commander_pool(eval_cfg) if (stratify_commanders and eval_cfg.feature_flags.use_commanders) else []
    max_steps = resolve_max_episode_steps(eval_cfg)

    results: Dict[str, Dict[str, Any]] = {}
    policies = {
        "MetaHybridBaseline": meta_hybrid_action,
        "GreedyEconomyMergeBaseline": _greedy_economy_merge_action,
        "SmartRerollMergeBaseline": smart_reroll_merge_action,
    }
    for name, fn in policies.items():
        env = MCGGSimEnv(config=eval_cfg, seed=base_seed, obs_noise_dropout_prob=0.0, structured_obs_dropout=0.0)
        tot_rew = 0.0
        tot_round = 0
        tot_wins = 0
        tot_placement = 0
        top4_count = 0
        win1_count = 0
        tot_2star = 0
        tot_3star = 0
        eval_cap_hits = 0
        cmd_places: Dict[str, List[int]] = {}
        for ep in range(episodes):
            reset_opts = {"commander_id": cmd_pool[ep % len(cmd_pool)]} if cmd_pool else None
            _, info = env.reset(seed=base_seed + ep, options=reset_opts)
            ep_cmd = str(env.state.commander_id) if env.state is not None else ""
            done = False
            steps = 0
            while not done and steps < max_steps:
                act = fn(env.state, info["action_mask"], eval_cfg)
                _, r, term, trunc, info = env.step(int(act))
                tot_rew += float(r)
                done = term or trunc
                steps += 1
            if not done:
                eval_cap_hits += 1
                print(
                    f"[train_ppo] WARNING: baseline {name} ep {ep} (seed={base_seed + ep}, cmd={ep_cmd}) "
                    f"hit step cap {max_steps} without terminating."
                )
            rank = int(info.get("placement", 0)) or 8
            tot_placement += rank
            if ep_cmd:
                cmd_places.setdefault(ep_cmd, []).append(rank)
            if rank <= 4:
                top4_count += 1
            if rank == 1:
                win1_count += 1
            tot_2star += int(info.get("star_2_upgrades", 0))
            tot_3star += int(info.get("star_3_upgrades", 0))
            tot_round += int(info.get("round", 1))
            tot_wins += int(info.get("wins", 0))
        per_cmd_avg = {cid: round(sum(ps) / len(ps), 3) for cid, ps in sorted(cmd_places.items())}
        worst_cmd_id = max(per_cmd_avg, key=lambda k: per_cmd_avg[k]) if per_cmd_avg else None
        worst_cmd_avg = per_cmd_avg[worst_cmd_id] if worst_cmd_id is not None else None
        cmd_unc = compute_commander_uncertainty_stats(cmd_places)
        results[name] = {
            "episodes": episodes,
            "stratified_commanders": bool(cmd_pool),
            "unique_commanders_evaluated": len(per_cmd_avg),
            "avg_placement": round(tot_placement / episodes, 3),
            "top4_rate": round(top4_count / episodes, 4),
            "win1_rate": round(win1_count / episodes, 4),
            "avg_3star_units_per_game": round(tot_3star / episodes, 3),
            "avg_2star_units_per_game": round(tot_2star / episodes, 3),
            "avg_round": round(tot_round / episodes, 2),
            "avg_wins": round(tot_wins / episodes, 2),
            "avg_reward": round(tot_rew / episodes, 3),
            "eval_cap_hits": eval_cap_hits,
            "worst_commander_id": worst_cmd_id,
            "worst_commander_avg_place": worst_cmd_avg,
            "worst_commander_noise_floor": cmd_unc["worst_commander_noise_floor"],
            "per_commander_avg_placement": per_cmd_avg,
            "per_commander_n": cmd_unc["per_commander_n"],
            "per_commander_se": cmd_unc["per_commander_se"],
        }
    return results


__all__ = [
    "compute_model_selection_score",
    "_compute_best_selection_score",
    "_normalize_eval_summary",
    "_greedy_economy_merge_action",
    "_evaluate_policy",
    "_evaluate_baselines",
]
