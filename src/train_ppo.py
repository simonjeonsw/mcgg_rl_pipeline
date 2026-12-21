"""MaskablePPO training script (v2.7.1) for MCGGSimEnv with Occupancy-Masked LayerNorm+ReLU Slot-Shared Extractor, Decoupled Critic Extractor (Single-Branch Safe Extraction), MetaHybridBaseline Teacher, Episode-Split AdamW BC + Quality Gates & Same-Seed 50-Ep Best Arbitration.

Loads all balance parameters from `configs/mcgg_config.json` via `config_loader`,
trains using `sb3_contrib.MaskablePPO` with `ActionMasker` invalid-action masking
and `SlotSharedMCGGExtractor` (shared slot encoders across shop, bench, and board slots),
supports `SubprocVecEnv`, `--resume` (with explicit `--resume-checkpoint` and `best/`
preservation across stages), `--eval-only` checkpoint recovery/export, multi-teacher
Behavior Cloning (`mixed_best`, `smart_reroll`, `greedy_economy`) with cosine LR,
optional offline replay `.npz` fusion (`--bc-replay-npz`), frozen-extractor critic warm-up
(`--bc-critic-epochs`), on-policy `ActorFreezeWarmupCallback` (`--actor-freeze-steps`),
Self-Play Quality Gate (`--self-play-min-avg-place`), L4/A100/T4 `--auto-hw` tuning
(respecting explicit `--n-epochs` override), 50-episode same-seed placement/3-star
evaluation into `checkpoints/train_metrics.json`, and atomic submodule-only ONNX export.
"""

from __future__ import annotations

import argparse
import copy
import inspect
from collections import deque
import json
import logging

logger = logging.getLogger(__name__)
import math
import os
import re
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

from src.config_loader import MCGGConfig, load_config, resolve_project_root
from src.rl_utils import (
    SUPPORTED_OBS_SCHEMAS,
    SelfPlayLeagueManager,
    _atomic_copy_file,
    _arbitrate_final_best,
    _build_lr_schedule,
    _check_bc_quality_gate,
    _check_self_play_quality_gate,
    _load_bc_replay_npz,
    _should_skip_periodic_eval,
    _split_bc_train_val_indices,
    assert_fast_combat_calibrated,
    compute_baseline_cache_key,
    compute_commander_uncertainty_stats,
    get_git_commit_hash,
    get_project_version,
    inspect_teacher_privileged_step,
    parse_gate_spec,
    resolve_baseline_relative_gate,
    resolve_commander_pool,
    resolve_max_episode_steps,
)
from src.sim_env import MCGGSimEnv
from src.state_schema import get_action_layout, get_observation_layout


try:
    import torch  # type: ignore
    import torch.nn as nn  # type: ignore
    from stable_baselines3.common.torch_layers import BaseFeaturesExtractor  # type: ignore

    class SlotSharedMCGGExtractor(BaseFeaturesExtractor):
        """Slot-shared feature extractor sharing weights across shop, bench, and board slots.

        Each slot group (Shop 5x, Bench 8x, Board 14x) is encoded with a shared MLP,
        aggregated via mean + max pooling for permutation-invariant set context AND
        compact per-slot projections so the actor retains exact slot-index identity
        for discrete slot actions (BUY_SHOP_SLOT_i, DEPLOY_BENCH_j, SELL_BOARD_k, etc.).
        """

        def __init__(
            self,
            observation_space: Any,
            features_dim: int = 256,
            base_dim: int = 7,
            shop_offset: int = 7,
            shop_slots: int = 5,
            shop_slot_dim: int = 58,
            bench_offset: int = 297,
            bench_size: int = 8,
            bench_slot_dim: int = 58,
            board_offset: int = 761,
            max_board_slots: int = 14,
            board_slot_dim: int = 60,
            tail_offset: int = 1601,
            tail_dim: int = 90,
            slot_hidden: int = 64,
            slot_proj_dims: Optional[Dict[str, int]] = None,
            use_layer_norm: bool = True,
            mask_empty_slots: bool = True,
        ) -> None:
            super().__init__(observation_space, features_dim=features_dim)
            self.base_dim = base_dim
            self.shop_offset = shop_offset
            self.shop_slots = shop_slots
            self.shop_slot_dim = shop_slot_dim
            self.bench_offset = bench_offset
            self.bench_size = bench_size
            self.bench_slot_dim = bench_slot_dim
            self.board_offset = board_offset
            self.max_board_slots = max_board_slots
            self.board_slot_dim = board_slot_dim
            self.tail_offset = tail_offset
            self.tail_dim = tail_dim
            self.use_layer_norm = bool(use_layer_norm)
            self.mask_empty_slots = bool(mask_empty_slots)

            def _make_slot_enc(in_dim: int) -> nn.Sequential:
                layers: List[nn.Module] = [nn.Linear(in_dim, slot_hidden)]
                if self.use_layer_norm:
                    layers.append(nn.LayerNorm(slot_hidden))
                layers.append(nn.ReLU())
                layers.append(nn.Linear(slot_hidden, slot_hidden))
                if self.use_layer_norm:
                    layers.append(nn.LayerNorm(slot_hidden))
                layers.append(nn.ReLU())
                return nn.Sequential(*layers)

            _proj = slot_proj_dims or {"shop": 16, "bench": 12, "board": 8}
            self.shop_proj_dim = int(_proj.get("shop", 16))
            self.bench_proj_dim = int(_proj.get("bench", 12))
            self.board_proj_dim = int(_proj.get("board", 8))
            self.shop_enc = _make_slot_enc(shop_slot_dim)
            self.shop_slot_proj = nn.Linear(slot_hidden, self.shop_proj_dim)

            self.bench_enc = _make_slot_enc(bench_slot_dim)
            self.bench_slot_proj = nn.Linear(slot_hidden, self.bench_proj_dim)

            self.board_enc = _make_slot_enc(board_slot_dim)
            self.board_slot_proj = nn.Linear(slot_hidden, self.board_proj_dim)

            global_in = base_dim + max(0, tail_dim)
            global_layers: List[nn.Module] = [nn.Linear(global_in, 128)]
            if self.use_layer_norm:
                global_layers.append(nn.LayerNorm(128))
            global_layers.append(nn.ReLU())
            self.global_enc = nn.Sequential(*global_layers)

            fused_dim = (
                (slot_hidden * 2 + shop_slots * self.shop_proj_dim)
                + (slot_hidden * 2 + bench_size * self.bench_proj_dim)
                + (slot_hidden * 2 + max_board_slots * self.board_proj_dim)
                + 128
            )
            fusion_layers: List[nn.Module] = [nn.Linear(fused_dim, features_dim)]
            if self.use_layer_norm:
                fusion_layers.append(nn.LayerNorm(features_dim))
            fusion_layers.append(nn.ReLU())
            self.fusion = nn.Sequential(*fusion_layers)

        def forward(self, observations: "torch.Tensor") -> "torch.Tensor":
            batch_n = observations.shape[0]
            base = observations[:, : self.base_dim]
            shop = observations[:, self.shop_offset : self.shop_offset + self.shop_slots * self.shop_slot_dim]
            bench = observations[:, self.bench_offset : self.bench_offset + self.bench_size * self.bench_slot_dim]
            board = observations[:, self.board_offset : self.board_offset + self.max_board_slots * self.board_slot_dim]
            tail = observations[:, self.tail_offset : self.tail_offset + self.tail_dim]

            def _encode_slot_group(
                raw_flat: "torch.Tensor",
                n_slots: int,
                slot_dim: int,
                enc: nn.Module,
                proj: nn.Module,
                proj_dim: int,
            ) -> "torch.Tensor":
                raw = raw_flat.reshape(batch_n, n_slots, slot_dim)
                h = enc(raw)
                if self.mask_empty_slots:
                    occ = (raw[:, :, :1] > 0.5).to(h.dtype)
                    h_masked = h * occ
                    s_mean = h_masked.sum(dim=1) / occ.sum(dim=1).clamp_min(1.0)
                    neg_inf = torch.full_like(h, -1e9)
                    s_max = torch.where(occ > 0.5, h, neg_inf).amax(dim=1).clamp_min(0.0)
                    s_proj = proj(h_masked) * occ
                else:
                    s_mean = h.mean(dim=1)
                    s_max = h.amax(dim=1)
                    s_proj = proj(h)
                return torch.cat([s_mean, s_max, s_proj.reshape(batch_n, n_slots * proj_dim)], dim=1)

            shop_feat = _encode_slot_group(shop, self.shop_slots, self.shop_slot_dim, self.shop_enc, self.shop_slot_proj, self.shop_proj_dim)
            bench_feat = _encode_slot_group(bench, self.bench_size, self.bench_slot_dim, self.bench_enc, self.bench_slot_proj, self.bench_proj_dim)
            board_feat = _encode_slot_group(board, self.max_board_slots, self.board_slot_dim, self.board_enc, self.board_slot_proj, self.board_proj_dim)

            glob_in = torch.cat([base, tail], dim=1) if self.tail_dim > 0 else base
            glob_feat = self.global_enc(glob_in)
            return self.fusion(torch.cat([shop_feat, bench_feat, board_feat, glob_feat], dim=1))

except ImportError:
    SlotSharedMCGGExtractor = None  # type: ignore

try:
    from stable_baselines3.common.callbacks import BaseCallback as _SB3BaseCallback  # type: ignore
except ImportError:
    class _SB3BaseCallback:  # type: ignore
        """Minimal fallback BaseCallback when stable_baselines3 is unavailable locally."""

        def __init__(self, verbose: int = 0) -> None:
            self.verbose = verbose
            self.model: Any = None
            self.num_timesteps: int = 0


from src.training.callbacks import (
    ActorFreezeWarmupCallback,
    AuxRewardAnnealCallback,
)





from src.training.buffers import (
    HAS_SB3_MASKABLE_BUFFER,
    RoundAwareMaskableRolloutBuffer,
    compute_round_aware_gae,
    resolve_round_ended_flags,
)


def build_round_aware_rollout_buffer_cls(
    round_gamma: float = 0.96,
    prep_gamma: float = 1.0,
) -> Optional[type]:
    """Return top-level picklable `RoundAwareMaskableRolloutBuffer` when `sb3_contrib` is installed."""
    _ = (round_gamma, prep_gamma)
    if not HAS_SB3_MASKABLE_BUFFER:
        return None
    return RoundAwareMaskableRolloutBuffer


def _build_load_custom_objects(
    discount_mode: Optional[str] = None,
    round_gamma: Optional[float] = None,
    prep_gamma: Optional[float] = None,
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Provide safe custom class bindings for `MaskablePPO.load()` across architectures & buffers.

    Never unconditionally overrides `rollout_buffer_class` with `RoundAwareMaskableRolloutBuffer`.
    Only binds `RoundAwareMaskableRolloutBuffer` (and `rollout_buffer_kwargs`) when
    `discount_mode == "round_boundary"`. When `discount_mode == "step"`, explicitly binds
    standard `MaskableRolloutBuffer` when available so resumed step-mode runs preserve `gamma`.
    """
    custom: Dict[str, Any] = {}
    eff_mode = str(discount_mode).strip().lower() if discount_mode is not None else None
    if eff_mode == "round_boundary":
        if HAS_SB3_MASKABLE_BUFFER:
            custom["rollout_buffer_class"] = RoundAwareMaskableRolloutBuffer
            buf_kwargs: Dict[str, Any] = {}
            if round_gamma is not None:
                buf_kwargs["round_gamma"] = float(round_gamma)
            if prep_gamma is not None:
                buf_kwargs["prep_gamma"] = float(prep_gamma)
            if buf_kwargs:
                custom["rollout_buffer_kwargs"] = buf_kwargs
    elif eff_mode == "step":
        try:
            from sb3_contrib.common.maskable.buffers import MaskableRolloutBuffer as _StdMaskableRolloutBuffer  # type: ignore

            custom["rollout_buffer_class"] = _StdMaskableRolloutBuffer
            custom["rollout_buffer_kwargs"] = {}
        except ImportError:
            pass
    try:
        from src.models import (
            EntityPointerMaskablePolicy,
            EntityTransformerExtractor,
            SlotSharedMCGGExtractor,
        )

        if EntityPointerMaskablePolicy is not None:
            custom["EntityPointerMaskablePolicy"] = EntityPointerMaskablePolicy
        if EntityTransformerExtractor is not None:
            custom["EntityTransformerExtractor"] = EntityTransformerExtractor
        if SlotSharedMCGGExtractor is not None:
            custom["SlotSharedMCGGExtractor"] = SlotSharedMCGGExtractor
    except Exception as load_exc:
        logger.debug("Optional model class binding skipped for load custom_objects: %s", load_exc)
    if extra:
        custom.update(extra)
    return custom


def _load_maskable_ppo(
    checkpoint_path: Any,
    *,
    device: Any,
    env: Any = None,
    discount_mode: Optional[str] = None,
    round_gamma: Optional[float] = None,
    prep_gamma: Optional[float] = None,
    extra_custom_objects: Optional[Dict[str, Any]] = None,
) -> Any:
    """Unified `MaskablePPO.load()` wrapper binding architecture classes and discount-mode buffer safely."""
    from sb3_contrib import MaskablePPO  # type: ignore

    custom_objs = _build_load_custom_objects(
        discount_mode=discount_mode,
        round_gamma=round_gamma,
        prep_gamma=prep_gamma,
        extra=extra_custom_objects,
    )
    load_kwargs: Dict[str, Any] = {"device": device, "custom_objects": custom_objs}
    if env is not None:
        load_kwargs["env"] = env
    return MaskablePPO.load(str(checkpoint_path), **load_kwargs)


from src.training.evaluator import (
    _compute_best_selection_score,
    compute_model_selection_score,
)


def _resolve_anchor_onnx_path(
    ckpt_dir: Path,
    best_dir: Path,
    sp_pool_dir: Optional[Path] = None,
    explicit_self_play_model: Optional[str] = None,
    *,
    explicit_priority: bool = False,
) -> Optional[str]:
    """Resolve frozen anchor ONNX path for Track 2 AI-league evaluation.

    When `explicit_priority=True` (e.g. `--eval-only --self-play-model <anchor.onnx>`),
    the caller-provided path is checked first so it is never shadowed by `self_play_pool/`
    or `best/ppo_mcgg_best.onnx`.
    """
    candidates: List[Path] = []
    explicit_cand: Optional[Path] = None
    if explicit_self_play_model:
        sp_p = Path(explicit_self_play_model)
        explicit_cand = sp_p if sp_p.suffix.lower() == ".onnx" else sp_p.with_suffix(".onnx")
    if explicit_priority and explicit_cand is not None:
        candidates.append(explicit_cand)
    if sp_pool_dir is not None:
        candidates.append(sp_pool_dir / "self_play_best_anchor.onnx")
    candidates.append(best_dir / "ppo_mcgg_best.onnx")
    if (not explicit_priority) and explicit_cand is not None:
        candidates.append(explicit_cand)
    candidates.append(ckpt_dir / "self_play_opponent.onnx")
    for cand in candidates:
        if cand.exists():
            return str(cand)
    return None


def _select_best_arbitration_candidate(
    candidates: Sequence[Dict[str, Any]],
    metric: str = "heuristic",
) -> Dict[str, Any]:
    """Select the lowest-score winning candidate from same-seed arbitration records.

    Each record must contain `eval_stats` (dict with `avg_placement`, `avg_reward`) and
    optional `league_eval` (dict or None). Ties within `1e-6` break by higher `avg_reward`.
    """
    if not candidates:
        raise ValueError("Cannot arbitrate empty candidate list.")
    best_rec: Optional[Dict[str, Any]] = None
    best_score = float("inf")
    best_rew = float("-inf")
    for rec in candidates:
        ev = rec["eval_stats"]
        lg = rec.get("league_eval")
        score = float(compute_model_selection_score(ev, lg, metric=metric))
        rew = float(ev.get("avg_reward", float("-inf")))
        rec["selection_score"] = round(score, 4)
        if (best_rec is None) or (score < best_score - 1e-6) or (abs(score - best_score) <= 1e-6 and rew > best_rew):
            best_rec = rec
            best_score = score
            best_rew = rew
    assert best_rec is not None
    return best_rec


from src.training.evaluator import _normalize_eval_summary

from src.training.callbacks import (
    AdaptiveCommanderCurriculumCallback,
    should_refresh_self_play_pool,
)


from src.training.onnx_exporter import (
    _export_policy_to_onnx,
    _extract_branch_features,
    _policy_uses_pointer_head,
    forward_actor_logits,
    forward_critic_values,
    get_actor_modules,
    get_critic_modules,
)


def _load_existing_best_state(
    ckpt_dir: Path,
    best_dir: Path,
    obs_n: int,
    action_n: int,
) -> Dict[str, Any]:
    """Load prior best checkpoint placement/reward from checkpoints/train_metrics.json if dimensions match."""
    default_state: Dict[str, Any] = {
        "best_avg_placement": float("inf"),
        "best_selection_score": float("inf"),
        "best_selection_metric": None,
        "best_avg_reward": float("-inf"),
        "best_model_path": None,
        "best_onnx_path": None,
    }
    metrics_path = ckpt_dir / "train_metrics.json"
    if not metrics_path.exists():
        return default_state
    try:
        data = json.loads(metrics_path.read_text(encoding="utf-8"))
    except Exception:
        return default_state
    if int(data.get("obs_n", -1)) != int(obs_n) or int(data.get("action_n", -1)) != int(action_n):
        return default_state
    best_p = data.get("best_eval_avg_placement")
    if best_p is None:
        return default_state
    try:
        best_p_f = float(best_p)
    except (TypeError, ValueError):
        return default_state
    if not (best_p_f < float("inf")):
        return default_state

    best_zip = best_dir / "ppo_mcgg_best.zip"
    best_onnx = best_dir / "ppo_mcgg_best.onnx"
    if not (best_zip.exists() or best_onnx.exists()):
        return default_state

    best_r_val = data.get("best_eval_avg_reward")
    if best_r_val is None:
        post_ev = data.get("post_train_eval_50_episodes") or {}
        if post_ev and abs(float(post_ev.get("avg_placement", float("inf"))) - best_p_f) < 1e-6:
            best_r_val = post_ev.get("avg_reward")
    best_r_f = float(best_r_val) if best_r_val is not None else float("-inf")

    best_sel_val = data.get("best_selection_score")
    try:
        best_sel_f = float(best_sel_val) if best_sel_val is not None else best_p_f
    except (TypeError, ValueError):
        best_sel_f = best_p_f
    return {
        "best_avg_placement": best_p_f,
        "best_selection_score": best_sel_f,
        "best_selection_metric": data.get("best_selection_metric"),
        "best_avg_reward": best_r_f,
        "best_model_path": str(best_zip) if best_zip.exists() else data.get("best_model_path"),
        "best_onnx_path": str(best_onnx) if best_onnx.exists() else data.get("best_onnx_path"),
    }


def _maybe_unassign_colab(auto_unassign: bool, reason: str = "completed") -> bool:
    """Release Colab GPU runtime safely when `--auto-unassign` is enabled (both on completion and early gate abort)."""
    if not auto_unassign:
        return False
    try:
        from google.colab import runtime  # type: ignore

        print(f"[train_ppo] --auto-unassign enabled ({reason}): releasing Colab runtime.")
        runtime.unassign()
        return True
    except Exception as exc:
        print(f"[train_ppo] --auto-unassign skipped ({reason}, non-Colab or unavailable: {exc.__class__.__name__}).")
        return False


def _apply_resume_hyperparams(
    model: Any,
    learning_rate: float,
    ent_coef: float,
    target_kl: Optional[float],
    lr_schedule_type: str = "constant",
    clip_range: Optional[float] = None,
    freeze_frac: float = 0.0,
    resume_start_frac: float = 0.0,
) -> None:
    """Explicitly apply CLI hyperparameters (including stage-local cosine/freeze schedule) onto a resumed MaskablePPO model."""
    lr_fn = _build_lr_schedule(
        float(learning_rate),
        lr_schedule_type,
        freeze_frac=freeze_frac,
        resume_start_frac=resume_start_frac,
    )
    model.ent_coef = float(ent_coef)
    model.target_kl = target_kl
    model.learning_rate = float(learning_rate)
    model.lr_schedule = lr_fn
    if clip_range is not None:
        cr_f = float(clip_range)
        model.clip_range = lambda _progress_remaining: cr_f


def _find_latest_checkpoint(ckpt_dir: Path) -> Optional[Path]:
    """Locate latest periodic `maskable_ppo_mcgg_*_steps.zip` or `ppo_mcgg.zip`."""
    periodic_dir = ckpt_dir / "periodic"
    if periodic_dir.exists():
        pattern = re.compile(r"maskable_ppo_mcgg_(\d+)_steps\.zip$")
        candidates = []
        for p in periodic_dir.glob("maskable_ppo_mcgg_*_steps.zip"):
            m = pattern.search(p.name)
            step_num = int(m.group(1)) if m else 0
            candidates.append((step_num, p.stat().st_mtime, p))
        if candidates:
            candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)
            return candidates[0][2]

    final_ckpt = ckpt_dir / "ppo_mcgg.zip"
    if final_ckpt.exists():
        return final_ckpt
    return None


def _make_masked_env(
    config: MCGGConfig,
    seed: int,
    monitor_file: Optional[str] = None,
    self_play_model_path: Optional[str] = None,
    self_play_ratio: float = 0.5,
    obs_noise_dropout_prob: float = 0.0,
    structured_obs_dropout: float = 0.0,
    cv_episode_dropout_prob: Optional[float] = None,
    aux_reward_scale: float = 1.0,
    self_play_pool_dir: Optional[str] = None,
    self_play_pool_size: int = 4,
) -> Callable[[], Any]:
    def _init() -> Any:
        import numpy as np  # type: ignore
        from sb3_contrib.common.wrappers import ActionMasker  # type: ignore
        from stable_baselines3.common.monitor import Monitor  # type: ignore

        def mask_fn(env: Any) -> "np.ndarray":
            return np.asarray(env.unwrapped.current_action_mask(), dtype=bool)

        eff_cv_drop = (
            float(cv_episode_dropout_prob)
            if cv_episode_dropout_prob is not None
            else float(config.raw.get("training", {}).get("cv_episode_dropout_prob", 0.0))
        )
        base_env = MCGGSimEnv(
            config=config,
            seed=seed,
            obs_noise_dropout_prob=obs_noise_dropout_prob,
            structured_obs_dropout=structured_obs_dropout,
            cv_episode_dropout_prob=eff_cv_drop,
            aux_reward_scale=aux_reward_scale,
        )
        reload_hook: Optional[Callable[[], None]] = None
        if self_play_model_path and base_env.lobby is not None:
            base_env.lobby.self_play_bot_ratio = max(0.0, min(1.0, float(self_play_ratio)))
            sp_path = Path(self_play_model_path)
            onnx_cand = sp_path if sp_path.suffix.lower() == ".onnx" else sp_path.with_suffix(".onnx")
            pool_dir_p = Path(self_play_pool_dir) if self_play_pool_dir else None
            pool_cap = max(1, int(self_play_pool_size))
            used_onnx = False
            if onnx_cand.exists():
                try:
                    import onnxruntime as ort  # type: ignore

                    def _load_ort_session(p: Path) -> Any:
                        so = ort.SessionOptions()
                        so.intra_op_num_threads = 1
                        so.inter_op_num_threads = 1
                        return ort.InferenceSession(str(p), sess_options=so, providers=["CPUExecutionProvider"])

                    sess = _load_ort_session(onnx_cand)
                    in_dim = sess.get_inputs()[0].shape[-1]
                    out_dim = sess.get_outputs()[0].shape[-1]
                    if in_dim == base_env.obs_n and out_dim == base_env.action_n:
                        sp_rng = np.random.default_rng(seed + 9999)
                        sp_state: Dict[str, Any] = {
                            "sess": sess,
                            "mtime": float(onnx_cand.stat().st_mtime),
                            "pool_cache": {str(onnx_cand): (float(onnx_cand.stat().st_mtime), sess)},
                        }

                        def _get_or_load_cached_session(cand_p: Path) -> Any:
                            c_key = str(cand_p)
                            cur_mt = float(cand_p.stat().st_mtime)
                            cached = sp_state["pool_cache"].get(c_key)
                            if cached is None or cur_mt > cached[0]:
                                new_s = _load_ort_session(cand_p)
                                sp_state["pool_cache"][c_key] = (cur_mt, new_s)
                            return sp_state["pool_cache"][c_key][1]

                        def _prune_stale_pool_cache(allowed_paths: Optional[set] = None) -> None:
                            cache = sp_state.get("pool_cache")
                            if not isinstance(cache, dict):
                                return
                            for ck in list(cache.keys()):
                                cp = Path(ck)
                                if (not cp.exists()) or (allowed_paths is not None and ck not in allowed_paths):
                                    cache.pop(ck, None)

                        def _maybe_reload_onnx() -> None:
                            try:
                                _prune_stale_pool_cache()
                                chosen_path: Optional[Path] = None
                                allowed_keys: Optional[set] = None
                                if pool_dir_p is not None and pool_dir_p.exists() and pool_cap > 1:
                                    manifest_p = pool_dir_p / "league_manifest.json"
                                    if manifest_p.is_file():
                                        league_cfg = config.raw.get("training", {}).get("self_play_league", {})
                                        lm = SelfPlayLeagueManager(
                                            pool_dir=pool_dir_p,
                                            max_historical=int(league_cfg.get("max_historical", max(1, pool_cap - 1))),
                                            max_regression_margin=float(league_cfg.get("max_regression_margin", 0.15)),
                                            anchor_prob=float(league_cfg.get("anchor_prob", 0.35)),
                                            latest_prob=float(league_cfg.get("latest_prob", 0.35)),
                                            historical_prob=float(league_cfg.get("historical_prob", 0.30)),
                                            read_only=True,
                                        )
                                        allowed_keys = {str(onnx_cand)} | lm.get_active_paths()
                                        selected_p = lm.select_opponent_path(rng=sp_rng)
                                        if selected_p is not None and selected_p.exists():
                                            chosen_path = selected_p
                                            if allowed_keys is not None:
                                                allowed_keys.add(str(selected_p))
                                    _prune_stale_pool_cache(allowed_paths=allowed_keys)

                                if chosen_path is not None:
                                    sp_state["sess"] = _get_or_load_cached_session(chosen_path)
                                    sp_state["session_failures"] = 0
                                else:
                                    candidates: List[Path] = []
                                    if onnx_cand.exists():
                                        candidates.append(onnx_cand)
                                    if pool_dir_p is not None and pool_dir_p.exists() and pool_cap > 1:
                                        anchor_p = pool_dir_p / "self_play_best_anchor.onnx"
                                        if anchor_p.exists():
                                            candidates.append(anchor_p)
                                        snaps = sorted(
                                            pool_dir_p.glob("self_play_snap_*.onnx"),
                                            key=lambda fp: fp.stat().st_mtime,
                                            reverse=True,
                                        )[: max(0, pool_cap - 1)]
                                        candidates.extend(snaps)
                                    _prune_stale_pool_cache(allowed_paths={str(cp) for cp in candidates})
                                    valid_sessions = [_get_or_load_cached_session(cp) for cp in candidates]
                                    if valid_sessions:
                                        chosen_i = int(sp_rng.integers(0, len(valid_sessions)))
                                        sp_state["sess"] = valid_sessions[chosen_i]
                                        sp_state["session_failures"] = 0
                            except Exception as sp_exc:
                                sp_state["session_failures"] = int(sp_state.get("session_failures", 0)) + 1
                                max_sp_fail = int(config.raw.get("training", {}).get("callback_ipc_max_failures", 3))
                                logger.warning("Self-play ONNX session reload failed (%d/%d): %s", sp_state["session_failures"], max_sp_fail, sp_exc)
                                if sp_state["session_failures"] >= max_sp_fail:
                                    raise RuntimeError(f"Self-play session failed {sp_state['session_failures']} consecutive times: {sp_exc}") from sp_exc

                        def _sample_action_from_logits(logits: Any, mask: Any) -> int:
                            mask_b = np.asarray(mask, dtype=bool)
                            if not mask_b.any():
                                return 0
                            masked = np.where(mask_b, logits, -1e9)
                            shifted = masked - float(masked.max())
                            exps = np.where(mask_b, np.exp(np.clip(shifted, -50.0, 0.0)), 0.0)
                            denom = float(exps.sum())
                            if denom <= 0.0:
                                return int(np.argmax(masked))
                            probs = exps / denom
                            return int(sp_rng.choice(len(probs), p=probs))

                        def _onnx_self_play_fn(obs_vec: List[float], mask: List[int]) -> int:
                            logits = sp_state["sess"].run(
                                ["action_logits"], {"obs": np.asarray([obs_vec], dtype=np.float32)}
                            )[0][0]
                            return _sample_action_from_logits(logits, mask)

                        def _onnx_self_play_batch_fn(obs_batch: Any, mask_batch: Any) -> List[int]:
                            obs_arr = np.asarray(obs_batch, dtype=np.float32)
                            if obs_arr.ndim == 1:
                                obs_arr = obs_arr[None, :]
                            if obs_arr.shape[0] == 0:
                                return []
                            logits_batch = sp_state["sess"].run(["action_logits"], {"obs": obs_arr})[0]
                            return [
                                _sample_action_from_logits(logits_batch[i], mask_batch[i])
                                for i in range(int(obs_arr.shape[0]))
                            ]

                        base_env.set_self_play_policy(
                            _onnx_self_play_fn,
                            ratio=float(self_play_ratio),
                            batch_policy_fn=_onnx_self_play_batch_fn,
                        )
                        reload_hook = _maybe_reload_onnx
                        used_onnx = True
                except Exception:
                    used_onnx = False

            if not used_onnx:
                sp_model = _load_maskable_ppo(sp_path, device="cpu")

                def _self_play_policy_fn(obs_vec: List[float], mask: List[int]) -> int:
                    act, _ = sp_model.predict(
                        np.asarray(obs_vec, dtype=np.float32),
                        action_masks=np.asarray(mask, dtype=bool),
                        deterministic=False,
                    )
                    return int(act)

                base_env.set_self_play_policy(_self_play_policy_fn, ratio=float(self_play_ratio))

        wrapped_env: Any = base_env
        if reload_hook is not None:
            import gymnasium as gym  # type: ignore

            class _SelfPlayReloadWrapper(gym.Wrapper):
                def reset(self, **kwargs: Any) -> Any:
                    reload_hook()
                    return self.env.reset(**kwargs)

            wrapped_env = _SelfPlayReloadWrapper(base_env)

        monitored = Monitor(wrapped_env, filename=monitor_file) if monitor_file else Monitor(wrapped_env)
        return ActionMasker(monitored, mask_fn)

    return _init


from src.training.evaluator import (
    _evaluate_baselines,
    _evaluate_policy,
    _greedy_economy_merge_action,
)




def _get_or_compute_baseline_eval(
    config: MCGGConfig,
    ckpt_dir: Path,
    episodes: int,
    base_seed: int,
    stratify_commanders: bool = True,
) -> Tuple[Dict[str, Dict[str, Any]], bool]:
    """Load cached baseline eval from `checkpoints/baseline_cache.json` or compute and save it.

    Returns `(baselines_dict, cache_hit)`.
    """
    cache_path = ckpt_dir / "baseline_cache.json"
    cache_key = compute_baseline_cache_key(
        config=config,
        base_seed=base_seed,
        episodes=episodes,
        stratify_commanders=stratify_commanders,
    )
    cache_data: Dict[str, Any] = {}
    if cache_path.exists():
        try:
            loaded = json.loads(cache_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                cache_data = loaded
                entry = cache_data.get(cache_key)
                if isinstance(entry, dict) and isinstance(entry.get("baselines"), dict):
                    print(f"[train_ppo] Loaded cached baseline eval ({episodes} eps, seed={base_seed}) from {cache_path}")
                    return entry["baselines"], True
        except Exception:
            cache_data = {}

    print(f"[train_ppo] Computing exact-spatial baseline eval ({episodes} eps, seed={base_seed}, stratified={stratify_commanders})...")
    baselines = _evaluate_baselines(
        config=config,
        episodes=episodes,
        base_seed=base_seed,
        stratify_commanders=stratify_commanders,
    )
    cache_data[cache_key] = {
        "cached_at_utc": datetime.now(timezone.utc).isoformat(),
        "episodes": int(episodes),
        "base_seed": int(base_seed),
        "obs_schema_version": config.obs_schema_version,
        "stratify_commanders": bool(stratify_commanders),
        "baselines": baselines,
    }
    try:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(cache_data, indent=2), encoding="utf-8")
    except Exception as cache_exc:
        logger.warning("Failed to write baseline eval cache %s: %s", cache_path, cache_exc)
    return baselines, False


def _select_hw_tier_defaults(
    gpu_name: str,
    vram_gb: float,
    cpu_count: int,
    has_cuda: bool,
    requested_device: str = "auto",
) -> Dict[str, Any]:
    """Map detected GPU tier & vCPU count to tuned PPO rollout/update hyperparameters."""
    if requested_device == "cpu" or not has_cuda:
        return {
            "tier": "CPU",
            "gpu_name": gpu_name if not has_cuda else f"{gpu_name} (forced cpu)",
            "vram_gb": vram_gb,
            "cpu_count": cpu_count,
            "resolved_device": "cpu",
            "n_envs": max(1, min(4, cpu_count)),
            "n_steps": 1024,
            "batch_size": 256,
            "n_epochs": 5,
        }

    upper = gpu_name.upper()
    if "H100" in upper or "A100" in upper or vram_gb >= 32.0:
        tier = "A100/H100"
        n_envs = max(4, min(16, cpu_count))
        n_steps = 512
        batch_size = 512
        n_epochs = 8
    elif "L4" in upper or "G4" in upper or vram_gb >= 20.0:
        tier = "L4/G4"
        n_envs = max(4, min(12, cpu_count))
        n_steps = 512
        batch_size = 512
        n_epochs = 8
    else:
        tier = "T4/CUDA"
        n_envs = max(2, min(8, cpu_count if cpu_count >= 4 else 4))
        n_steps = 1024
        batch_size = 512
        n_epochs = 5

    return {
        "tier": tier,
        "gpu_name": gpu_name,
        "vram_gb": vram_gb,
        "cpu_count": cpu_count,
        "resolved_device": "cuda" if requested_device in ("auto", "cuda") else requested_device,
        "n_envs": n_envs,
        "n_steps": n_steps,
        "batch_size": batch_size,
        "n_epochs": n_epochs,
    }


def _detect_hardware_profile(requested_device: str = "auto") -> Dict[str, Any]:
    """Detect available GPU (T4/G4/L4/A100/H100) and vCPU count, returning tuned PPO defaults."""
    cpu_count = int(os.cpu_count() or 2)
    has_cuda = False
    gpu_name = "CPU"
    vram_gb = 0.0
    try:
        import torch  # type: ignore

        has_cuda = bool(torch.cuda.is_available())
        if has_cuda:
            gpu_name = str(torch.cuda.get_device_name(0))
            vram_gb = round(float(torch.cuda.get_device_properties(0).total_memory) / (1024.0 ** 3), 2)
    except Exception:
        has_cuda = False

    return _select_hw_tier_defaults(
        gpu_name=gpu_name,
        vram_gb=vram_gb,
        cpu_count=cpu_count,
        has_cuda=has_cuda,
        requested_device=requested_device,
    )


def _resolve_effective_hw_params(
    hw_profile: Dict[str, Any],
    auto_hw: bool,
    device: str,
    n_envs: int,
    n_steps: Optional[int],
    batch_size: Optional[int],
    n_epochs: Optional[int],
) -> Dict[str, Any]:
    """Resolve effective hardware & PPO rollout parameters while preserving explicit CLI overrides."""
    if auto_hw:
        eff_device = str(hw_profile["resolved_device"])
        eff_n_envs = int(hw_profile["n_envs"])
        eff_n_steps = int(n_steps) if n_steps is not None else int(hw_profile["n_steps"])
        eff_batch_size = int(batch_size) if batch_size is not None else int(hw_profile["batch_size"])
        eff_n_epochs = int(n_epochs) if n_epochs is not None else int(hw_profile["n_epochs"])
    else:
        eff_device = device
        eff_n_envs = int(n_envs)
        eff_n_steps = int(n_steps) if n_steps is not None else 1024
        eff_batch_size = int(batch_size) if batch_size is not None else 512
        eff_n_epochs = int(n_epochs) if n_epochs is not None else 5
    return {
        "device": eff_device,
        "n_envs": eff_n_envs,
        "n_steps": eff_n_steps,
        "batch_size": eff_batch_size,
        "n_epochs": eff_n_epochs,
    }


def _compute_bc_category_accuracies(preds: Any, targets: Any) -> Dict[str, Optional[float]]:
    """Compute per-action-category masked BC accuracies for diagnostic visibility."""
    import numpy as np  # type: ignore

    p_arr = np.asarray(preds, dtype=np.int64)
    t_arr = np.asarray(targets, dtype=np.int64)
    cats = {
        "end_prep_acc": t_arr == 0,
        "buy_shop_acc": (t_arr >= 1) & (t_arr <= 5),
        "reroll_xp_acc": (t_arr == 6) | (t_arr == 7),
        "deploy_sell_acc": (t_arr >= 8) & (t_arr <= 51),
        "utility_acc": t_arr >= 52,
    }
    out: Dict[str, Optional[float]] = {}
    for k, sel in cats.items():
        if bool(sel.any()):
            out[k] = round(float(np.mean(p_arr[sel] == t_arr[sel])), 5)
        else:
            out[k] = None
    return out


# Pure torch-free RL utilities (_check_bc_quality_gate, _check_self_play_quality_gate,
# _load_bc_replay_npz, _split_bc_train_val_indices, _should_skip_periodic_eval,
# _arbitrate_final_best) are defined in `src/rl_utils.py` and re-exported above.


def _collect_bc_dataset(
    config: MCGGConfig,
    episodes: int,
    teacher: str = "meta_hybrid",
    base_seed: int = 10_000,
    obs_noise_dropout_prob: float = 0.0,
    gamma: float = 0.99,
    filter_top_placement: int = 0,
    stratify_commanders: bool = True,
    discount_mode: str = "step",
    round_gamma: Optional[float] = None,
    prep_gamma: Optional[float] = None,
) -> Dict[str, Any]:
    """Collect (obs, action_mask, teacher_action, discounted_return, episode_ids) transitions from heuristic teacher(s).

    Supports `meta_hybrid`, `smart_reroll`, `greedy_economy`, and `mixed_best` (50% `greedy_economy` + 50% `smart_reroll`).
    When `filter_top_placement > 0` (e.g. 4), keeps only episodes finishing `<= filter_top_placement`.
    """
    import numpy as np  # type: ignore
    from src.local_infer_runner import meta_hybrid_action, smart_reroll_merge_action

    if teacher not in ("meta_hybrid", "smart_reroll", "greedy_economy", "mixed_best"):
        raise ValueError(f"Unsupported BC teacher: {teacher}")

    env = MCGGSimEnv(config=config, seed=base_seed, obs_noise_dropout_prob=obs_noise_dropout_prob)
    obs_list: List[Any] = []
    mask_list: List[Any] = []
    act_list: List[int] = []
    ret_list: List[float] = []
    ep_id_list: List[int] = []

    tot_placement_all = 0
    tot_placement_kept = 0
    tot_2star_kept = 0
    tot_3star_kept = 0
    episodes_collected = max(0, int(episodes))
    episodes_kept = 0
    if teacher == "mixed_best":
        teacher_counts: Dict[str, int] = {"greedy_economy": 0, "smart_reroll": 0}
    else:
        teacher_counts = {teacher: 0}
    max_rank = int(filter_top_placement)

    teacher_dispatch = {
        "meta_hybrid": meta_hybrid_action,
        "greedy_economy": _greedy_economy_merge_action,
        "smart_reroll": smart_reroll_merge_action,
    }

    cmd_pool_bc: List[str] = resolve_commander_pool(config) if (stratify_commanders and config.feature_flags.use_commanders) else []
    max_steps = resolve_max_episode_steps(config)
    action_layout = get_action_layout(config)
    bc_cap_hits = 0
    priv_step_count = 0
    total_step_count = 0
    priv_field_counts: Dict[str, int] = {}

    for ep in range(episodes_collected):
        if teacher == "mixed_best":
            ep_teacher = "greedy_economy" if (ep % 2 == 0) else "smart_reroll"
        else:
            ep_teacher = teacher
        teacher_fn = teacher_dispatch[ep_teacher]

        reset_opts = {"commander_id": cmd_pool_bc[ep % len(cmd_pool_bc)]} if cmd_pool_bc else None
        obs, info = env.reset(seed=base_seed + ep, options=reset_opts)
        done = False
        steps = 0
        ep_obs: List[Any] = []
        ep_masks: List[Any] = []
        ep_acts: List[int] = []
        ep_rewards: List[float] = []
        ep_round_ended: List[bool] = []
        while not done and steps < max_steps:
            mask = info["action_mask"]
            act = int(teacher_fn(env.state, mask, config))
            if act < 0 or act >= len(mask) or mask[act] != 1:
                legal = [i for i, m in enumerate(mask) if m == 1]
                act = legal[0] if legal else 0
            total_step_count += 1
            priv_fields = inspect_teacher_privileged_step(env.state, act, config, action_layout)
            if priv_fields:
                priv_step_count += 1
                for pf in priv_fields:
                    priv_field_counts[pf] = priv_field_counts.get(pf, 0) + 1
            ep_obs.append(np.asarray(obs, dtype=np.float32))
            ep_masks.append(np.asarray(mask, dtype=bool))
            ep_acts.append(act)
            obs, rew, term, trunc, info = env.step(act)
            ep_rewards.append(float(rew))
            ep_round_ended.append(bool(info.get("round_ended", False)))
            done = term or trunc
            steps += 1
        if not done:
            bc_cap_hits += 1

        rank = int(info.get("placement", 0)) or 8
        tot_placement_all += rank
        if max_rank > 0 and rank > max_rank:
            continue

        # Compute discounted Monte-Carlo returns G_t matching PPO discount mode
        eff_bc_mode = str(discount_mode or "step").strip().lower()
        eff_bc_round_g = float(round_gamma if round_gamma is not None else config.raw.get("training", {}).get("round_gamma", 0.96))
        eff_bc_prep_g = float(prep_gamma if prep_gamma is not None else config.raw.get("training", {}).get("prep_gamma", 1.0))
        running_g = 0.0
        ep_returns = [0.0] * len(ep_rewards)
        for t in range(len(ep_rewards) - 1, -1, -1):
            g_t = (eff_bc_round_g if ep_round_ended[t] else eff_bc_prep_g) if eff_bc_mode == "round_boundary" else float(gamma)
            running_g = ep_rewards[t] + g_t * running_g
            ep_returns[t] = running_g

        obs_list.extend(ep_obs)
        mask_list.extend(ep_masks)
        act_list.extend(ep_acts)
        ret_list.extend(ep_returns)
        ep_id_list.extend([ep] * len(ep_acts))
        teacher_counts[ep_teacher] += 1
        episodes_kept += 1
        tot_placement_kept += rank
        tot_2star_kept += int(info.get("star_2_upgrades", 0))
        tot_3star_kept += int(info.get("star_3_upgrades", 0))

    kept_denom = max(1, episodes_kept)
    all_denom = max(1, episodes_collected)
    return {
        "obs": np.stack(obs_list, axis=0) if obs_list else np.zeros((0, env.obs_n), dtype=np.float32),
        "masks": np.stack(mask_list, axis=0) if mask_list else np.zeros((0, env.action_n), dtype=bool),
        "actions": np.asarray(act_list, dtype=np.int64),
        "returns": np.asarray(ret_list, dtype=np.float32),
        "episode_ids": np.asarray(ep_id_list, dtype=np.int64),
        "teacher": teacher,
        "teacher_episode_counts": teacher_counts,
        "episodes": episodes_collected,
        "episodes_collected": episodes_collected,
        "episodes_kept": episodes_kept,
        "filter_top_placement": max_rank,
        "teacher_avg_placement_all": round(tot_placement_all / all_denom, 3),
        "teacher_avg_placement": round(tot_placement_kept / kept_denom, 3),
        "teacher_avg_2star": round(tot_2star_kept / kept_denom, 3),
        "teacher_avg_3star": round(tot_3star_kept / kept_denom, 3),
        "bc_cap_hits": bc_cap_hits,
        "teacher_observability_report": {
            "obs_schema_version": config.obs_schema_version,
            "total_teacher_actions": total_step_count,
            "privileged_action_count": priv_step_count,
            "privileged_action_fraction": round(priv_step_count / max(1, total_step_count), 5),
            "privileged_field_counts": dict(sorted(priv_field_counts.items())),
        },
    }


def _pretrain_behavior_cloning(
    model: Any,
    config: MCGGConfig,
    bc_episodes: int,
    bc_epochs: int = 25,
    bc_critic_epochs: int = 12,
    bc_lr: float = 1e-3,
    bc_batch_size: int = 512,
    bc_teacher: str = "meta_hybrid",
    bc_replay_npz: Optional[str] = None,
    bc_end_prep_weight: float = 1.0,
    bc_filter_top_placement: int = 0,
    bc_val_ratio: float = 0.1,
    bc_weight_decay: float = 1e-4,
    bc_critic_lr: Optional[float] = None,
    bc_critic_weight_decay: Optional[float] = None,
    bc_critic_lr_schedule: Optional[str] = None,
    bc_critic_early_stop_patience: Optional[int] = None,
    obs_noise: float = 0.0,
    seed: int = 42,
    eval_episodes: int = 30,
    gamma: float = 0.99,
    discount_mode: str = "step",
    round_gamma: Optional[float] = None,
    prep_gamma: Optional[float] = None,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Warm-start MaskablePPO actor head (episode-level val split, AdamW, cosine LR, best-val restore) + critic head.

    Always collects synthetic teacher rollouts with `obs_noise_dropout_prob=0.0` so the actor
    learns clean decision boundaries before noisy PPO rollouts. Optionally concatenates offline
    human/replay transitions from `--bc-replay-npz`.
    """
    import numpy as np  # type: ignore
    import torch  # type: ignore
    import torch.nn.functional as F  # type: ignore

    _ = obs_noise  # Intentionally keep BC dataset collection clean (obs_noise_dropout_prob=0.0)
    sample_env = MCGGSimEnv(config=config, seed=seed)
    obs_parts: List[Any] = []
    mask_parts: List[Any] = []
    act_parts: List[Any] = []
    ret_parts: List[Any] = []
    ep_id_parts: List[Any] = []

    dataset: Dict[str, Any] = {
        "teacher_episode_counts": {"greedy_economy": 0, "smart_reroll": 0},
        "episodes_collected": 0,
        "episodes_kept": 0,
        "filter_top_placement": int(bc_filter_top_placement),
        "teacher_avg_placement_all": None,
        "teacher_avg_placement": None,
        "teacher_avg_2star": None,
        "teacher_avg_3star": None,
    }
    next_ep_id = 0
    if int(bc_episodes) > 0:
        if verbose:
            print(
                f"[train_ppo] Collecting clean BC dataset: teacher={bc_teacher}, episodes={bc_episodes}, "
                f"filter_top_placement={bc_filter_top_placement}, obs_noise=0.0..."
            )
        dataset = _collect_bc_dataset(
            config=config,
            episodes=bc_episodes,
            teacher=bc_teacher,
            base_seed=seed + 10_000,
            obs_noise_dropout_prob=0.0,
            gamma=gamma,
            filter_top_placement=bc_filter_top_placement,
            discount_mode=discount_mode,
            round_gamma=round_gamma,
            prep_gamma=prep_gamma,
        )
        if int(dataset["obs"].shape[0]) > 0:
            obs_parts.append(dataset["obs"])
            mask_parts.append(dataset["masks"])
            act_parts.append(dataset["actions"])
            ret_parts.append(dataset["returns"])
            ep_id_parts.append(dataset["episode_ids"])
            next_ep_id = int(dataset["episode_ids"].max()) + 1
        if verbose:
            print(
                f"[train_ppo] Synthetic BC ready: {int(dataset['obs'].shape[0]):,} transitions from "
                f"{dataset['episodes_kept']}/{dataset['episodes_collected']} kept episodes "
                f"(counts={dataset['teacher_episode_counts']}, teacher avg_place={dataset['teacher_avg_placement']:.3f}, "
                f"avg_2★={dataset['teacher_avg_2star']:.2f}, avg_3★={dataset['teacher_avg_3star']:.2f})"
            )

    vr = max(0.0, min(0.4, float(bc_val_ratio)))
    replay_samples = 0
    replay_val_idx_offset: Optional[Tuple[int, int]] = None
    if bc_replay_npz:
        rp = _load_bc_replay_npz(Path(bc_replay_npz), sample_env.obs_n, sample_env.action_n)
        replay_samples = int(rp["valid_samples"])
        if replay_samples > 0:
            rp_returns = rp["returns"]
            if str(discount_mode or "step").strip().lower() == "round_boundary":
                if "rewards" in rp and "round_ended" in rp and rp["rewards"] is not None and rp["round_ended"] is not None:
                    eff_rb_g = float(round_gamma if round_gamma is not None else config.raw.get("training", {}).get("round_gamma", 0.96))
                    eff_pr_g = float(prep_gamma if prep_gamma is not None else config.raw.get("training", {}).get("prep_gamma", 1.0))
                    r_arr = np.asarray(rp["rewards"], dtype=np.float32)
                    re_arr = np.asarray(rp["round_ended"], dtype=bool)
                    d_arr = np.asarray(rp.get("dones", np.zeros_like(re_arr, dtype=bool)), dtype=bool)
                    recomp = np.zeros_like(r_arr, dtype=np.float32)
                    run_g = 0.0
                    for _t in range(len(r_arr) - 1, -1, -1):
                        if d_arr[_t]:
                            run_g = 0.0
                        g_t = eff_rb_g if re_arr[_t] else eff_pr_g
                        run_g = float(r_arr[_t]) + g_t * run_g
                        recomp[_t] = run_g
                    rp_returns = recomp
                elif verbose:
                    print(
                        "[train_ppo] WARNING: --bc-replay-npz merged under discount_mode='round_boundary' "
                        "without 'rewards'+'round_ended' arrays; using precomputed NPZ returns as-is."
                    )
            obs_parts.append(rp["obs"])
            mask_parts.append(rp["masks"])
            act_parts.append(rp["actions"])
            ret_parts.append(rp_returns)
            # Contiguous tail split for replay transitions without explicit episode IDs
            rp_val_n = int(round(replay_samples * vr)) if (vr > 0.0 and replay_samples >= 2) else 0
            rp_train_n = replay_samples - rp_val_n
            rp_ep_ids = np.empty((replay_samples,), dtype=np.int64)
            rp_ep_ids[:rp_train_n] = next_ep_id
            if rp_val_n > 0:
                rp_ep_ids[rp_train_n:] = next_ep_id + 1
                replay_val_idx_offset = (next_ep_id, next_ep_id + 1)
                next_ep_id += 2
            else:
                next_ep_id += 1
            ep_id_parts.append(rp_ep_ids)
        if verbose:
            print(
                f"[train_ppo] Merged replay BC NPZ: {bc_replay_npz} "
                f"({replay_samples:,}/{rp['raw_samples']:,} valid transitions)"
            )

    if not obs_parts:
        return {
            "enabled": True,
            "samples": 0,
            "teacher": bc_teacher,
            "episodes_collected": dataset.get("episodes_collected", 0),
            "episodes_kept": dataset.get("episodes_kept", 0),
            "replay_npz_samples": replay_samples,
        }

    obs_arr = np.concatenate(obs_parts, axis=0) if len(obs_parts) > 1 else obs_parts[0]
    mask_arr = np.concatenate(mask_parts, axis=0) if len(mask_parts) > 1 else mask_parts[0]
    act_arr = np.concatenate(act_parts, axis=0) if len(act_parts) > 1 else act_parts[0]
    ret_arr = np.concatenate(ret_parts, axis=0) if len(ret_parts) > 1 else ret_parts[0]
    ep_id_arr = np.concatenate(ep_id_parts, axis=0) if len(ep_id_parts) > 1 else ep_id_parts[0]
    n_samples = int(obs_arr.shape[0])

    # Deterministic episode-level train/val split (zero trajectory leakage)
    if replay_val_idx_offset is not None and len(obs_parts) == 1:
        # Pure replay NPZ with explicit contiguous tail val slice
        rp_tr_id, rp_va_id = replay_val_idx_offset
        train_idx = np.nonzero(ep_id_arr == rp_tr_id)[0].astype(np.int64)
        val_idx = np.nonzero(ep_id_arr == rp_va_id)[0].astype(np.int64)
    elif replay_val_idx_offset is not None and len(obs_parts) > 1:
        # Split synthetic episodes by episode boundary, and keep replay contiguous tail in val
        rp_tr_id, rp_va_id = replay_val_idx_offset
        syn_mask = (ep_id_arr != rp_tr_id) & (ep_id_arr != rp_va_id)
        syn_indices = np.nonzero(syn_mask)[0].astype(np.int64)
        s_tr_rel, s_va_rel, _, _ = _split_bc_train_val_indices(ep_id_arr[syn_indices], val_ratio=vr, seed=seed)
        train_idx = np.concatenate([syn_indices[s_tr_rel], np.nonzero(ep_id_arr == rp_tr_id)[0].astype(np.int64)])
        val_idx = np.concatenate([syn_indices[s_va_rel], np.nonzero(ep_id_arr == rp_va_id)[0].astype(np.int64)])
    else:
        train_idx, val_idx, _, _ = _split_bc_train_val_indices(ep_id_arr, val_ratio=vr, seed=seed)

    n_train = int(train_idx.shape[0])
    n_val = int(val_idx.shape[0])
    if verbose:
        print(f"[train_ppo] BC Episode-Level Split: train={n_train:,} samples, val={n_val:,} samples (val_ratio={vr:.2f})")

    device = model.device
    actor_modules = list(get_actor_modules(model.policy))
    actor_params: List[Any] = []
    seen_ids: set[int] = set()
    for mod in actor_modules:
        for p in mod.parameters():
            if p.requires_grad and id(p) not in seen_ids:
                actor_params.append(p)
                seen_ids.add(id(p))

    n_actor_epochs = max(1, int(bc_epochs))
    wd = max(0.0, float(bc_weight_decay))
    optimizer = torch.optim.AdamW(actor_params, lr=float(bc_lr), weight_decay=wd)
    eta_min = float(bc_lr) * 0.1
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=n_actor_epochs, eta_min=eta_min)
    rng = np.random.default_rng(seed)
    bs = max(1, int(bc_batch_size))
    final_loss = 0.0
    final_acc = 0.0
    end_prep_w = max(0.05, float(bc_end_prep_weight))

    def _eval_actor_subset(subset_idx: Any) -> Tuple[float, float, Any]:
        sub_n = int(subset_idx.shape[0])
        if sub_n == 0:
            return 0.0, 0.0, np.zeros((0,), dtype=np.int64)
        loss_sum = 0.0
        corr = 0
        preds_chunks: List[Any] = []
        model.policy.set_training_mode(False)
        with torch.no_grad():
            for st in range(0, sub_n, bs):
                sl = subset_idx[st : st + bs]
                ob = torch.as_tensor(obs_arr[sl], dtype=torch.float32, device=device)
                mb = torch.as_tensor(mask_arr[sl], dtype=torch.bool, device=device)
                ab = torch.as_tensor(act_arr[sl], dtype=torch.long, device=device)
                ml = forward_actor_logits(model.policy, ob).masked_fill(~mb, -1e8)
                l_val = F.cross_entropy(ml, ab)
                loss_sum += float(l_val.item()) * int(ab.shape[0])
                pr = ml.argmax(dim=-1)
                corr += int((pr == ab).sum().item())
                preds_chunks.append(pr.cpu().numpy())
        return loss_sum / sub_n, corr / sub_n, np.concatenate(preds_chunks, axis=0)

    best_val_loss: Optional[float] = None
    best_val_acc: Optional[float] = None
    best_val_epoch: Optional[int] = None
    best_actor_snapshot: Optional[List[Dict[str, Any]]] = None

    for ep in range(1, n_actor_epochs + 1):
        model.policy.set_training_mode(True)
        cur_lr = float(optimizer.param_groups[0]["lr"])
        perm = train_idx[rng.permutation(n_train)]
        ep_loss_sum = 0.0
        ep_correct = 0
        for start in range(0, n_train, bs):
            idx = perm[start : start + bs]
            obs_b = torch.as_tensor(obs_arr[idx], dtype=torch.float32, device=device)
            mask_b = torch.as_tensor(mask_arr[idx], dtype=torch.bool, device=device)
            act_b = torch.as_tensor(act_arr[idx], dtype=torch.long, device=device)

            logits = forward_actor_logits(model.policy, obs_b)
            masked_logits = logits.masked_fill(~mask_b, -1e8)
            if abs(end_prep_w - 1.0) > 1e-6:
                per_sample = F.cross_entropy(masked_logits, act_b, reduction="none")
                weights = torch.where(
                    act_b == 0,
                    torch.full_like(per_sample, end_prep_w),
                    torch.ones_like(per_sample),
                )
                loss = (per_sample * weights).sum() / weights.sum().clamp_min(1e-6)
            else:
                loss = F.cross_entropy(masked_logits, act_b)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(actor_params, max_norm=1.0)
            optimizer.step()

            batch_n = int(act_b.shape[0])
            ep_loss_sum += float(loss.item()) * batch_n
            preds = masked_logits.argmax(dim=-1)
            ep_correct += int((preds == act_b).sum().item())

        scheduler.step()
        final_loss = ep_loss_sum / max(1, n_train)
        final_acc = ep_correct / max(1, n_train)

        val_msg = ""
        if n_val > 0:
            v_loss, v_acc, _ = _eval_actor_subset(val_idx)
            val_msg = f", val_loss={v_loss:.4f}, val_acc={v_acc * 100:.2f}%"
            if best_val_loss is None or v_loss < best_val_loss:
                best_val_loss = v_loss
                best_val_acc = v_acc
                best_val_epoch = ep
                best_actor_snapshot = [
                    {k: v.detach().cpu().clone() for k, v in mod.state_dict().items()}
                    for mod in actor_modules
                ]

        if verbose:
            print(
                f"[train_ppo] BC Epoch {ep}/{n_actor_epochs} (lr={cur_lr:.2e}): "
                f"train_loss={final_loss:.4f}, train_acc={final_acc * 100:.2f}%{val_msg}"
            )

    model.policy.zero_grad(set_to_none=True)

    if best_actor_snapshot is not None:
        for mod, sd in zip(actor_modules, best_actor_snapshot):
            mod.load_state_dict({k: v.to(device) for k, v in sd.items()})
        if verbose:
            print(
                f"[train_ppo] Restored best-val BC actor from epoch {best_val_epoch} "
                f"(val_loss={best_val_loss:.4f}, val_acc={(best_val_acc or 0.0) * 100:.2f}%)."
            )

    _, _, train_preds = _eval_actor_subset(train_idx)
    train_category_accuracies = _compute_bc_category_accuracies(train_preds, act_arr[train_idx])
    val_category_accuracies: Optional[Dict[str, Optional[float]]] = None
    if n_val > 0:
        _, _, val_preds = _eval_actor_subset(val_idx)
        val_category_accuracies = _compute_bc_category_accuracies(val_preds, act_arr[val_idx])
    category_accuracies = val_category_accuracies if val_category_accuracies is not None else train_category_accuracies
    if verbose:
        print(f"[train_ppo] BC Train Category Acc: {json.dumps(train_category_accuracies)}")
        if val_category_accuracies is not None:
            print(f"[train_ppo] BC Val   Category Acc: {json.dumps(val_category_accuracies)}")

    extractors_shared = model.policy.vf_features_extractor is model.policy.pi_features_extractor
    if not extractors_shared:
        model.policy.vf_features_extractor.load_state_dict(
            copy.deepcopy(model.policy.pi_features_extractor.state_dict())
        )
        if verbose:
            print("[train_ppo] Initialized decoupled vf_features_extractor from BC-pretrained pi_features_extractor.")

    critic_init_mse: Optional[float] = None
    critic_final_mse: Optional[float] = None
    critic_init_ev: Optional[float] = None
    critic_final_ev: Optional[float] = None
    critic_best_val_mse: Optional[float] = None
    critic_best_val_ev: Optional[float] = None
    critic_best_val_epoch: Optional[int] = None
    critic_final_val_mse: Optional[float] = None
    critic_final_val_ev: Optional[float] = None
    tr_cfg_bc = config.raw.get("training", {}) if isinstance(config.raw.get("training"), dict) else {}
    eff_critic_lr = (
        float(bc_critic_lr)
        if bc_critic_lr is not None
        else float(tr_cfg_bc.get("bc_critic_lr", float(bc_lr) * 0.3))
    )
    eff_critic_wd = max(
        0.0,
        float(bc_critic_weight_decay)
        if bc_critic_weight_decay is not None
        else float(tr_cfg_bc.get("bc_critic_weight_decay", 1e-3)),
    )
    eff_critic_sched = str(
        bc_critic_lr_schedule
        if bc_critic_lr_schedule is not None
        else tr_cfg_bc.get("bc_critic_lr_schedule", "cosine")
    ).strip().lower()
    if eff_critic_sched not in ("cosine", "constant"):
        eff_critic_sched = "cosine"
    eff_critic_patience = max(
        0,
        int(bc_critic_early_stop_patience)
        if bc_critic_early_stop_patience is not None
        else int(tr_cfg_bc.get("bc_critic_early_stop_patience", 4)),
    )
    critic_epochs_run = 0
    critic_early_stopped = False
    if int(bc_critic_epochs) > 0:
        def _eval_critic_subset(subset_idx: Any) -> Tuple[float, float]:
            sub_n = int(subset_idx.shape[0])
            if sub_n == 0:
                return 0.0, 0.0
            sub_var = float(np.var(ret_arr[subset_idx]))
            sq_err_sum = 0.0
            with torch.no_grad():
                for st in range(0, sub_n, bs):
                    sl = subset_idx[st : st + bs]
                    ob = torch.as_tensor(obs_arr[sl], dtype=torch.float32, device=device)
                    rb = torch.as_tensor(ret_arr[sl], dtype=torch.float32, device=device)
                    vals = forward_critic_values(model.policy, ob, detach_extractor=True)
                    sq_err_sum += float(((vals - rb) ** 2).sum().item())
            mse = sq_err_sum / sub_n
            ev = (1.0 - mse / sub_var) if sub_var > 1e-8 else 0.0
            return mse, ev

        model.policy.set_training_mode(False)
        critic_init_mse, critic_init_ev = _eval_critic_subset(train_idx)

        saved_grad_flags: List[Tuple[Any, bool]] = []
        try:
            for p in model.policy.pi_features_extractor.parameters():
                saved_grad_flags.append((p, bool(p.requires_grad)))
                p.requires_grad = False

            critic_mods = list(get_critic_modules(model.policy, include_vf_extractor=(not extractors_shared)))
            critic_params: List[Any] = []
            c_seen: set[int] = set()
            for mod in critic_mods:
                for p in mod.parameters():
                    if p.requires_grad and id(p) not in c_seen:
                        critic_params.append(p)
                        c_seen.add(id(p))

            critic_opt = torch.optim.AdamW(critic_params, lr=eff_critic_lr, weight_decay=eff_critic_wd)
            critic_scheduler = (
                torch.optim.lr_scheduler.CosineAnnealingLR(
                    critic_opt, T_max=max(1, int(bc_critic_epochs)), eta_min=eff_critic_lr * 0.1
                )
                if eff_critic_sched == "cosine"
                else None
            )
            best_critic_snapshot: Optional[List[Dict[str, Any]]] = None
            no_improve_epochs = 0
            for c_ep in range(1, int(bc_critic_epochs) + 1):
                critic_epochs_run = c_ep
                model.policy.set_training_mode(True)
                perm = train_idx[rng.permutation(n_train)]
                for start in range(0, n_train, bs):
                    idx = perm[start : start + bs]
                    obs_b = torch.as_tensor(obs_arr[idx], dtype=torch.float32, device=device)
                    ret_b = torch.as_tensor(ret_arr[idx], dtype=torch.float32, device=device)

                    vals = forward_critic_values(model.policy, obs_b, detach_extractor=extractors_shared)
                    c_loss = F.smooth_l1_loss(vals, ret_b)

                    critic_opt.zero_grad(set_to_none=True)
                    c_loss.backward()
                    torch.nn.utils.clip_grad_norm_(critic_params, max_norm=1.0)
                    critic_opt.step()

                if critic_scheduler is not None:
                    critic_scheduler.step()

                if n_val > 0:
                    model.policy.set_training_mode(False)
                    v_mse, v_ev = _eval_critic_subset(val_idx)
                    critic_final_val_mse = v_mse
                    critic_final_val_ev = v_ev
                    if critic_best_val_mse is None or v_mse < critic_best_val_mse:
                        critic_best_val_mse = v_mse
                        critic_best_val_ev = v_ev
                        critic_best_val_epoch = c_ep
                        no_improve_epochs = 0
                        best_critic_snapshot = [
                            {k: v.detach().cpu().clone() for k, v in mod.state_dict().items()}
                            for mod in critic_mods
                        ]
                    else:
                        no_improve_epochs += 1
                        if eff_critic_patience > 0 and no_improve_epochs >= eff_critic_patience:
                            critic_early_stopped = True
                            break

            if best_critic_snapshot is not None:
                for mod, sd in zip(critic_mods, best_critic_snapshot):
                    mod.load_state_dict({k: v.to(device) for k, v in sd.items()})
                critic_final_val_mse = critic_best_val_mse
                critic_final_val_ev = critic_best_val_ev

            model.policy.set_training_mode(False)
            critic_final_mse, critic_final_ev = _eval_critic_subset(train_idx)
            if verbose:
                mode_lbl = "frozen shared extractor" if extractors_shared else "decoupled vf_extractor"
                val_c_msg = (
                    f", best_val_mse={critic_best_val_mse:.4f} (ev={critic_best_val_ev:.3f} @ ep {critic_best_val_epoch})"
                    if critic_best_val_mse is not None and critic_best_val_ev is not None
                    else ""
                )
                print(
                    f"[train_ppo] BC Critic Warm-Up ({critic_epochs_run}/{bc_critic_epochs} epochs, AdamW lr={eff_critic_lr:.1e}, "
                    f"wd={eff_critic_wd:.1e}, sched={eff_critic_sched}, early_stop={critic_early_stopped}, {mode_lbl}): "
                    f"train_mse {critic_init_mse:.4f} -> {critic_final_mse:.4f}, "
                    f"explained_var {critic_init_ev:.3f} -> {critic_final_ev:.3f}{val_c_msg}"
                )
        finally:
            for p, orig_flag in saved_grad_flags:
                p.requires_grad = orig_flag
            model.policy.zero_grad(set_to_none=True)

    model.policy.set_training_mode(False)

    pre_ppo_eval = _evaluate_policy(model, config, episodes=max(1, eval_episodes), base_seed=6000)
    if verbose:
        print(
            f"[train_ppo] Pre-PPO BC Eval ({pre_ppo_eval['episodes']} eps): "
            f"avg_place={pre_ppo_eval['avg_placement']:.3f}, top4={pre_ppo_eval['top4_rate']*100:.1f}%, "
            f"1st={pre_ppo_eval['win1_rate']*100:.1f}%, avg_2★={pre_ppo_eval['avg_2star_units_per_game']:.2f}, "
            f"avg_3★={pre_ppo_eval['avg_3star_units_per_game']:.2f}, avg_rew={pre_ppo_eval['avg_reward']:.3f}"
        )

    return {
        "enabled": True,
        "teacher": bc_teacher,
        "teacher_episode_counts": dataset.get("teacher_episode_counts"),
        "episodes": int(bc_episodes),
        "episodes_collected": int(dataset.get("episodes_collected", 0)),
        "episodes_kept": int(dataset.get("episodes_kept", 0)),
        "filter_top_placement": int(bc_filter_top_placement),
        "epochs": int(n_actor_epochs),
        "bc_critic_epochs": int(bc_critic_epochs),
        "lr": float(bc_lr),
        "lr_eta_min": round(eta_min, 7),
        "lr_schedule": "cosine",
        "optimizer": "AdamW",
        "weight_decay": float(wd),
        "val_ratio": float(vr),
        "batch_size": int(bs),
        "samples": n_samples,
        "train_samples": n_train,
        "val_samples": n_val,
        "best_val_epoch": best_val_epoch,
        "best_val_loss": round(best_val_loss, 5) if best_val_loss is not None else None,
        "best_val_accuracy": round(best_val_acc, 5) if best_val_acc is not None else None,
        "replay_npz_path": bc_replay_npz,
        "replay_npz_samples": replay_samples,
        "teacher_avg_placement_all": dataset.get("teacher_avg_placement_all"),
        "teacher_avg_placement": dataset.get("teacher_avg_placement"),
        "teacher_avg_2star": dataset.get("teacher_avg_2star"),
        "teacher_avg_3star": dataset.get("teacher_avg_3star"),
        "final_loss": round(final_loss, 5),
        "final_accuracy": round(final_acc, 5),
        "bc_end_prep_weight": round(end_prep_w, 4),
        "category_accuracies": category_accuracies,
        "train_category_accuracies": train_category_accuracies,
        "val_category_accuracies": val_category_accuracies,
        "critic_initial_mse": round(critic_init_mse, 5) if critic_init_mse is not None else None,
        "critic_final_mse": round(critic_final_mse, 5) if critic_final_mse is not None else None,
        "critic_initial_explained_var": round(critic_init_ev, 5) if critic_init_ev is not None else None,
        "critic_final_explained_var": round(critic_final_ev, 5) if critic_final_ev is not None else None,
        "critic_best_val_mse": round(critic_best_val_mse, 5) if critic_best_val_mse is not None else None,
        "critic_best_val_ev": round(critic_best_val_ev, 5) if critic_best_val_ev is not None else None,
        "critic_best_val_epoch": critic_best_val_epoch,
        "critic_final_val_mse": round(critic_final_val_mse, 5) if critic_final_val_mse is not None else None,
        "critic_final_val_ev": round(critic_final_val_ev, 5) if critic_final_val_ev is not None else None,
        "critic_optimizer": "AdamW",
        "critic_lr": eff_critic_lr,
        "critic_weight_decay": eff_critic_wd,
        "critic_lr_schedule": eff_critic_sched,
        "critic_early_stop_patience": eff_critic_patience,
        "critic_epochs_run": critic_epochs_run,
        "critic_early_stopped": critic_early_stopped,
        "bc_cap_hits": int(dataset.get("bc_cap_hits", 0)),
        "teacher_observability_report": dataset.get("teacher_observability_report"),
        "pre_ppo_eval": pre_ppo_eval,
    }


def evaluate_checkpoint(
    project_root: Path,
    checkpoint: Optional[str] = None,
    seed: int = 42,
    device: str = "auto",
    eval_episodes: int = 50,
    auto_unassign: bool = False,
    obs_schema_version: Optional[str] = None,
    eval_self_play_anchor: bool = False,
    eval_cv_occluded: bool = False,
    best_selection_metric: str = "heuristic",
    anchor_onnx_path: Optional[str] = None,
    metrics_out: Optional[str] = None,
    no_update_best: bool = False,
) -> Path:
    """Load an existing MaskablePPO .zip checkpoint, export ONNX, run 50-ep PPO + Baseline evals, and write train_metrics.json."""
    try:
        from sb3_contrib import MaskablePPO  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "sb3-contrib, stable-baselines3, gymnasium, and torch are required for --eval-only. "
            "Run this in Google Colab via colab_bootstrap.ipynb or install "
            "`pip install gymnasium stable-baselines3 sb3-contrib torch onnx onnxruntime`."
        ) from exc

    hw_profile = _detect_hardware_profile(device)
    resolved_device = str(hw_profile["resolved_device"]) if device == "auto" else device

    config_path = project_root / "configs" / "mcgg_config.json"
    config = load_config(config_path)
    if obs_schema_version is not None:
        config.raw["obs_schema_version"] = str(obs_schema_version)
    ckpt_dir = project_root / "checkpoints"
    best_dir = ckpt_dir / "best"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_dir.mkdir(parents=True, exist_ok=True)

    ckpt_path = Path(checkpoint) if checkpoint else (ckpt_dir / "ppo_mcgg.zip")
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found for --eval-only: {ckpt_path}")

    print(f"[train_ppo] --eval-only loading checkpoint: {ckpt_path} (device={resolved_device})")
    eff_eval_discount_mode = str(config.raw.get("training", {}).get("discount_mode", "step")).strip().lower()
    model = _load_maskable_ppo(
        ckpt_path,
        device=resolved_device,
        discount_mode=eff_eval_discount_mode,
    )
    model_obs_shape = getattr(model.observation_space, "shape", None)
    if isinstance(model_obs_shape, tuple) and len(model_obs_shape) == 1:
        from src.state_schema import sync_config_obs_schema_for_dim

        sync_config_obs_schema_for_dim(config, int(model_obs_shape[0]))
    sample_env = MCGGSimEnv(config=config, seed=seed)

    project_version = get_project_version(config)
    git_commit = get_git_commit_hash(project_root)
    onnx_meta = {
        "project_version": project_version,
        "git_commit": git_commit,
        "obs_schema_version": config.obs_schema_version,
    }

    eff_eval_onnx_mode = str(config.raw.get("training", {}).get("onnx_export_mode", "auto"))
    onnx_path = ckpt_dir / "ppo_mcgg.onnx"
    if no_update_best:
        cand_onnx = ckpt_path.with_suffix(".onnx")
        exported_onnx = str(cand_onnx) if cand_onnx.exists() else None
    else:
        exported_onnx = _export_policy_to_onnx(
            model, sample_env.obs_n, onnx_path, metadata_props=onnx_meta, export_mode=eff_eval_onnx_mode
        )
    eval_stats = _evaluate_policy(model, config, episodes=max(1, eval_episodes), base_seed=5000, stratify_commanders=True)
    baseline_stats, _ = _get_or_compute_baseline_eval(
        config=config, ckpt_dir=ckpt_dir, episodes=max(1, eval_episodes), base_seed=5000, stratify_commanders=True
    )

    prior_best = _load_existing_best_state(ckpt_dir, best_dir, sample_env.obs_n, sample_env.action_n)
    best_p = float(prior_best["best_avg_placement"])
    best_sel_score = float(prior_best.get("best_selection_score", best_p))
    best_r = float(prior_best["best_avg_reward"])
    best_model_path = prior_best["best_model_path"]
    best_onnx_path = prior_best["best_onnx_path"]

    b_zip = best_dir / "ppo_mcgg_best.zip"
    b_onnx = best_dir / "ppo_mcgg_best.onnx"

    if (not no_update_best) and best_p == float("inf") and b_zip.exists() and b_zip.resolve() != ckpt_path.resolve():
        try:
            existing_best_model = _load_maskable_ppo(
                b_zip,
                device=resolved_device,
                discount_mode=eff_eval_discount_mode,
            )
            obs_ok = getattr(existing_best_model.observation_space, "shape", None) == (sample_env.obs_n,)
            act_ok = getattr(existing_best_model.action_space, "n", None) == sample_env.action_n
            if obs_ok and act_ok:
                print(f"[train_ppo] Evaluating existing best checkpoint to preserve best/: {b_zip}")
                b_eval = _evaluate_policy(existing_best_model, config, episodes=max(1, eval_episodes), base_seed=5000)
                best_p = float(b_eval["avg_placement"])
                best_sel_score = best_p
                best_r = float(b_eval["avg_reward"])
                best_model_path = str(b_zip)
                best_onnx_path = (
                    str(b_onnx)
                    if b_onnx.exists()
                    else _export_policy_to_onnx(
                        existing_best_model, sample_env.obs_n, b_onnx, export_mode=eff_eval_onnx_mode
                    )
                )
        except Exception as best_exc:
            logger.warning("Failed to preload prior best ONNX checkpoint %s: %s", b_onnx, best_exc)

    resolved_anchor_path: Optional[str] = None
    league_eval_stats: Optional[Dict[str, Any]] = None
    if eval_self_play_anchor:
        resolved_anchor_path = _resolve_anchor_onnx_path(
            ckpt_dir,
            best_dir,
            ckpt_dir / "self_play_pool",
            explicit_self_play_model=anchor_onnx_path,
            explicit_priority=bool(anchor_onnx_path),
        )
        if resolved_anchor_path:
            league_eval_stats = _evaluate_policy(
                model,
                config,
                episodes=eval_episodes,
                base_seed=5000,
                stratify_commanders=True,
                opponent_onnx_path=resolved_anchor_path,
                opponent_ratio=1.0,
            )
            print(
                f"[train_ppo] --eval-only Track 2 (frozen_ai_league, anchor={resolved_anchor_path}): "
                f"avg_place={league_eval_stats['avg_placement']:.3f}, "
                f"top4={league_eval_stats['top4_rate']*100:.1f}%, 1st={league_eval_stats['win1_rate']*100:.1f}%"
            )
        else:
            logger.warning("--eval-self-play-anchor requested, but no anchor ONNX found.")

    cv_occluded_stats: Optional[Dict[str, Any]] = None
    sim_to_real_drop: Optional[float] = None
    if eval_cv_occluded:
        cv_occluded_stats = _evaluate_policy(
            model,
            config,
            episodes=eval_episodes,
            base_seed=5000,
            stratify_commanders=True,
            cv_occluded_mode=True,
        )
        sim_to_real_drop = round(float(cv_occluded_stats["avg_placement"]) - float(eval_stats["avg_placement"]), 4)
        print(
            f"[train_ppo] --eval-only Track 3 (cv_occluded): "
            f"avg_place={cv_occluded_stats['avg_placement']:.3f} (sim_to_real_drop={sim_to_real_drop:+.4f})"
        )

    final_score = compute_model_selection_score(eval_stats, league_eval_stats, metric=best_selection_metric)
    final_p = float(eval_stats["avg_placement"])
    final_r = float(eval_stats["avg_reward"])
    if no_update_best:
        best_p = final_p
        best_sel_score = float(final_score)
        best_r = final_r
    else:
        best_missing = (not b_zip.exists()) or (not b_onnx.exists()) or (best_model_path is None)
        compare_best = best_sel_score if best_selection_metric in ("league", "composite") else best_p
        is_better = (final_score < compare_best) or (abs(final_score - compare_best) < 1e-6 and final_r > best_r)
        if best_missing or is_better:
            if b_zip.resolve() != ckpt_path.resolve():
                model.save(str(b_zip))
            best_model_path = str(b_zip)
            best_onnx_path = _export_policy_to_onnx(
                model, sample_env.obs_n, b_onnx, metadata_props=onnx_meta, export_mode=eff_eval_onnx_mode
            )
            best_p = final_p
            best_sel_score = float(final_score)
            best_r = final_r

    metrics: Dict[str, Any] = {
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "project_version": project_version,
        "git_commit": git_commit,
        "obs_schema_version": config.obs_schema_version,
        "eval_only": True,
        "no_update_best": bool(no_update_best),
        "evaluated_checkpoint": str(ckpt_path),
        "track2_anchor_onnx_path": resolved_anchor_path,
        "algorithm": "MaskablePPO",
        "feature_extractor": type(getattr(model.policy, "pi_features_extractor", object())).__name__,
        "architecture": str(config.raw.get("model", {}).get("architecture", "slot_shared")),
        "discount_mode": str(config.raw.get("training", {}).get("discount_mode", "step")),
        "best_selection_metric": str(best_selection_metric),
        "best_selection_score": round(best_sel_score, 4) if best_sel_score < float("inf") else None,
        "eval_self_play_anchor": bool(eval_self_play_anchor),
        "eval_cv_occluded": bool(eval_cv_occluded),
        "final_eval_summary": _normalize_eval_summary(eval_stats, "heuristic"),
        "league_eval_summary": _normalize_eval_summary(league_eval_stats, "frozen_ai_league"),
        "cv_occluded_eval_summary": _normalize_eval_summary(cv_occluded_stats, "cv_occluded"),
        "sim_to_real_drop": sim_to_real_drop,
        "action_masking_enabled": True,
        "smart_bot_ratio": float(config.raw.get("lobby_bots", {}).get("smart_bot_ratio", 0.4)),
        "obs_n": sample_env.obs_n,
        "action_n": sample_env.action_n,
        "hardware_profile": hw_profile,
        "seed": seed,
        "schema_version": config.schema_version,
        "model_path": str(ckpt_path),
        "onnx_path": exported_onnx,
        "best_eval_avg_placement": round(best_p, 3),
        "best_eval_avg_reward": round(best_r, 3),
        "best_model_path": best_model_path,
        "best_onnx_path": best_onnx_path,
        "worst_commander_id": eval_stats.get("worst_commander_id"),
        "worst_commander_avg_place": eval_stats.get("worst_commander_avg_place"),
        "worst_commander_noise_floor": eval_stats.get("worst_commander_noise_floor"),
        "per_commander_avg_placement": eval_stats.get("per_commander_avg_placement"),
        "per_commander_n": eval_stats.get("per_commander_n"),
        "per_commander_se": eval_stats.get("per_commander_se"),
        "post_train_eval_50_episodes": eval_stats,
        "league_eval_50_episodes": league_eval_stats,
        "cv_occluded_eval_50_episodes": cv_occluded_stats,
        "baseline_comparison_50_episodes": baseline_stats,
    }
    out_metrics_path = Path(metrics_out) if metrics_out else (ckpt_dir / "train_metrics.json")
    out_metrics_path.parent.mkdir(parents=True, exist_ok=True)
    with out_metrics_path.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    print(f"[train_ppo] --eval-only wrote metrics -> {out_metrics_path}")

    print(f"[train_ppo] --eval-only exported ONNX to {exported_onnx}")
    print(f"[train_ppo] Best checkpoint: {best_model_path} (avg_place={best_p:.3f}, avg_rew={best_r:.3f})")
    print(f"[train_ppo] Eval ({eval_stats['episodes']} eps): {json.dumps(eval_stats)}")
    print(f"[train_ppo] Same-seed baselines ({eval_stats['episodes']} eps): {json.dumps(baseline_stats)}")

    _maybe_unassign_colab(auto_unassign, reason="eval_only_completed")
    return ckpt_path


def train_ppo(
    project_root: Path,
    total_timesteps: int = 500_000,
    seed: int = 42,
    learning_rate: float = 3e-4,
    lr_schedule: str = "constant",
    clip_range: float = 0.2,
    checkpoint_freq: int = 25_000,
    n_envs: int = 4,
    n_steps: Optional[int] = None,
    batch_size: Optional[int] = None,
    n_epochs: Optional[int] = None,
    ent_coef: float = 0.015,
    target_kl: Optional[float] = 0.03,
    device: str = "auto",
    vec_env_type: str = "auto",
    obs_noise: float = 0.0,
    structured_obs_dropout: float = 0.0,
    aux_reward_scale_end: float = 1.0,
    obs_schema_version: Optional[str] = None,
    commander_sampling: str = "uniform",
    fast_bot_combat: bool = False,
    allow_uncalibrated_fast_combat: bool = False,
    resume: bool = False,
    resume_checkpoint: Optional[str] = None,
    self_play_model: Optional[str] = None,
    self_play_ratio: float = 0.5,
    self_play_refresh_freq: int = 100_000,
    self_play_pool_size: int = 4,
    self_play_min_avg_place: str | float = 4.8,
    eval_freq: int = 100_000,
    eval_episodes: int = 20,
    final_eval_episodes: Optional[int] = None,
    auto_unassign: bool = False,
    auto_hw: bool = False,
    share_features_extractor: bool = False,
    bc_episodes: int = 0,
    bc_epochs: int = 25,
    bc_critic_epochs: int = 12,
    bc_lr: float = 1e-3,
    bc_batch_size: int = 512,
    bc_teacher: str = "meta_hybrid",
    bc_replay_npz: Optional[str] = None,
    bc_end_prep_weight: float = 1.0,
    bc_filter_top_placement: int = 0,
    bc_val_ratio: float = 0.1,
    bc_weight_decay: float = 1e-4,
    bc_min_avg_place: str | float = 5.5,
    actor_freeze_steps: int = 0,
    eval_self_play_anchor: bool = False,
    eval_cv_occluded: bool = False,
    best_selection_metric: str = "heuristic",
    discount_mode: Optional[str] = None,
    round_gamma: Optional[float] = None,
    prep_gamma: Optional[float] = None,
    architecture: Optional[str] = None,
    final_arbitration_top_k: Optional[int] = None,
    bc_critic_lr: Optional[float] = None,
    bc_critic_weight_decay: Optional[float] = None,
    bc_critic_lr_schedule: Optional[str] = None,
    bc_critic_early_stop_patience: Optional[int] = None,
) -> Path:
    """Train (or resume) a MaskablePPO agent with SlotSharedMCGGExtractor and save checkpoints, best model, eval & ONNX."""
    try:
        import torch  # type: ignore
        import torch.nn as nn  # type: ignore
        from sb3_contrib import MaskablePPO  # type: ignore
        from stable_baselines3.common.callbacks import BaseCallback, CallbackList, CheckpointCallback  # type: ignore
        from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "sb3-contrib, stable-baselines3, gymnasium, and torch are required for MaskablePPO training. "
            "Run this in Google Colab via colab_bootstrap.ipynb or install "
            "`pip install gymnasium stable-baselines3 sb3-contrib torch onnx onnxruntime`."
        ) from exc

    if hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision("high")
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True

    hw_profile = _detect_hardware_profile(device)
    eff_hw = _resolve_effective_hw_params(
        hw_profile=hw_profile,
        auto_hw=auto_hw,
        device=device,
        n_envs=n_envs,
        n_steps=n_steps,
        batch_size=batch_size,
        n_epochs=n_epochs,
    )
    device = str(eff_hw["device"])
    n_envs = int(eff_hw["n_envs"])
    resolved_n_steps = int(eff_hw["n_steps"])
    resolved_batch_size = int(eff_hw["batch_size"])
    resolved_n_epochs = int(eff_hw["n_epochs"])
    if auto_hw:
        overrides = [
            f"{k}={v}"
            for k, v in (("--n-steps", n_steps), ("--batch-size", batch_size), ("--n-epochs", n_epochs))
            if v is not None
        ]
        override_note = f" (explicit {', '.join(overrides)})" if overrides else ""
        print(
            f"[train_ppo] Auto-HW ({hw_profile['tier']}): gpu={hw_profile['gpu_name']} "
            f"({hw_profile['vram_gb']} GB), vCPU={hw_profile['cpu_count']} -> "
            f"device={device}, n_envs={n_envs}, n_steps={resolved_n_steps}, batch_size={resolved_batch_size}, "
            f"n_epochs={resolved_n_epochs}{override_note}"
        )

    config_path = project_root / "configs" / "mcgg_config.json"
    config = load_config(config_path)
    if obs_schema_version is not None:
        config.raw["obs_schema_version"] = str(obs_schema_version)
    # Strictly separate train vs. eval fast_bot_vs_bot_combat: eval ALWAYS uses exact spatial combat
    config.raw.setdefault("lobby_bots", {})["fast_bot_vs_bot_combat"] = False
    train_config = copy.deepcopy(config)
    train_config.raw.setdefault("lobby_bots", {})["fast_bot_vs_bot_combat"] = bool(fast_bot_combat)
    obs_layout = get_observation_layout(config)

    ckpt_dir = project_root / "checkpoints"
    periodic_dir = ckpt_dir / "periodic"
    best_dir = ckpt_dir / "best"
    log_dir = ckpt_dir / "logs"
    training_cfg = config.raw.get("training", {})
    sp_regression_margin = float(training_cfg.get("self_play_regression_margin", 0.25))
    eff_discount_mode = str(
        discount_mode if discount_mode is not None else training_cfg.get("discount_mode", "step")
    ).strip().lower()
    if eff_discount_mode not in ("step", "round_boundary"):
        raise ValueError(f"Unsupported discount_mode={eff_discount_mode!r}; expected 'step' or 'round_boundary'.")
    eff_round_gamma = float(round_gamma if round_gamma is not None else training_cfg.get("round_gamma", 0.96))
    eff_prep_gamma = float(prep_gamma if prep_gamma is not None else training_cfg.get("prep_gamma", 1.0))
    eff_cv_episode_dropout_prob = float(training_cfg.get("cv_episode_dropout_prob", 0.0))
    eff_best_selection_metric = str(best_selection_metric or "heuristic").strip().lower()
    if eff_best_selection_metric not in ("heuristic", "league", "composite"):
        raise ValueError(
            f"Unsupported best_selection_metric={eff_best_selection_metric!r}; expected 'heuristic', 'league', or 'composite'."
        )
    sp_pool_dir = ckpt_dir / "self_play_pool"
    periodic_dir.mkdir(parents=True, exist_ok=True)
    best_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    if int(self_play_pool_size) > 1:
        sp_pool_dir.mkdir(parents=True, exist_ok=True)

    # Code-level calibration gate for experimental --fast-bot-combat BEFORE building training envs
    uncalibrated_fast_combat_override = False
    if fast_bot_combat:
        if allow_uncalibrated_fast_combat:
            uncalibrated_fast_combat_override = True
            print(
                "[train_ppo] WARNING: --allow-uncalibrated-fast-combat override is ENABLED! "
                "Bypassing fast-combat calibration gate; training rollouts may suffer train/eval distribution shift."
            )
        else:
            cal_payload = assert_fast_combat_calibrated(
                ckpt_dir=ckpt_dir,
                config=config,
                obs_schema_version=config.obs_schema_version,
                project_root=project_root,
            )
            print(
                f"[train_ppo] Fast-combat calibration gate PASSED "
                f"(speedup={cal_payload.get('throughput', {}).get('speedup_ratio')}x, "
                f"commit={str(cal_payload.get('git_commit', ''))[:10]})."
            )

    sample_env_dims = MCGGSimEnv(config=config, seed=seed)
    obs_dim = sample_env_dims.obs_n
    project_version = get_project_version(config)
    git_commit = get_git_commit_hash(project_root)
    from src.models import EXTRACTOR_REGISTRY, build_extractor_spec, resolve_policy_entry

    extractor_spec = build_extractor_spec(
        config,
        obs_schema_version=config.obs_schema_version,
        architecture_override=architecture,
    )
    eff_arch = str(extractor_spec["architecture"])
    eff_use_pointer_head = bool(extractor_spec.get("use_pointer_head", False))
    eff_extractor_cls = EXTRACTOR_REGISTRY[eff_arch]
    if eff_extractor_cls is None:
        raise RuntimeError(f"Extractor class for architecture={eff_arch!r} is unavailable in this environment.")
    eff_policy_entry = resolve_policy_entry(eff_arch, use_pointer_head=eff_use_pointer_head)
    if eff_policy_entry is None:
        raise RuntimeError(
            f"Policy class for architecture={eff_arch!r} (use_pointer_head={eff_use_pointer_head}) "
            "is unavailable in this environment."
        )
    eff_extractor_name = getattr(eff_extractor_cls, "__name__", eff_arch)

    onnx_meta = {
        "project_version": project_version,
        "git_commit": git_commit,
        "obs_schema_version": config.obs_schema_version,
        "architecture": eff_arch,
        "use_pointer_head": str(eff_use_pointer_head).lower(),
    }

    # Resolve baseline-relative ('auto') or explicit float quality gates
    training_cfg = config.raw.get("training", {})
    bc_gate_margin = float(training_cfg.get("bc_gate_margin", 0.0))
    sp_gate_margin = float(training_cfg.get("self_play_gate_margin", 0.45))
    bc_spec = parse_gate_spec(bc_min_avg_place)
    sp_spec = parse_gate_spec(self_play_min_avg_place)
    gate_baselines: Optional[Dict[str, Dict[str, Any]]] = None
    gate_cache_hit = False
    if bc_spec == "auto" or sp_spec == "auto":
        gate_baselines, gate_cache_hit = _get_or_compute_baseline_eval(
            config=config,
            ckpt_dir=ckpt_dir,
            episodes=max(1, eval_episodes),
            base_seed=6000,
            stratify_commanders=True,
        )
    greedy_ref = float((gate_baselines or {}).get("GreedyEconomyMergeBaseline", {}).get("avg_placement", 4.64))
    smart_ref = float((gate_baselines or {}).get("SmartRerollMergeBaseline", {}).get("avg_placement", 4.48))
    resolved_bc_min_avg_place, bc_gate_resolution = resolve_baseline_relative_gate(
        bc_spec, greedy_ref, bc_gate_margin, mode="bc"
    )
    resolved_sp_min_avg_place, sp_gate_resolution = resolve_baseline_relative_gate(
        sp_spec, smart_ref, sp_gate_margin, mode="self_play"
    )
    bc_gate_resolution["cache_hit"] = bool(gate_cache_hit)
    sp_gate_resolution["cache_hit"] = bool(gate_cache_hit)
    print(
        f"[train_ppo] Quality Gates ({project_version}, commit={git_commit[:10]}): "
        f"BC <= {resolved_bc_min_avg_place:.3f} ({bc_gate_resolution['formula']}), "
        f"Self-Play <= {resolved_sp_min_avg_place:.3f} ({sp_gate_resolution['formula']})"
    )

    # Self-Play Quality Gate: fall back to standard bot lobby if prior best placement is weaker than threshold
    sp_fallback_metrics: List[Path] = []
    for ref_path_str in (resume_checkpoint, self_play_model):
        if ref_path_str:
            ref_p = Path(ref_path_str)
            for base_d in (ref_p.parent, ref_p.parent.parent):
                sp_fallback_metrics.append(base_d / "train_metrics.json")
                if base_d.exists():
                    sp_fallback_metrics.extend(sorted(base_d.glob("*_metrics.json")))
    gated_sp_model, effective_sp_ratio, sp_gate_info = _check_self_play_quality_gate(
        ckpt_dir=ckpt_dir,
        self_play_model=self_play_model,
        self_play_ratio=self_play_ratio,
        min_avg_place=resolved_sp_min_avg_place,
        fallback_metrics_paths=sp_fallback_metrics,
    )
    sp_gate_info["resolution"] = sp_gate_resolution

    eff_onnx_export_mode = str(training_cfg.get("onnx_export_mode", "auto"))
    league_cfg_global = training_cfg.get("self_play_league", {}) if isinstance(training_cfg.get("self_play_league"), dict) else {}
    eff_anchor_mode = str(league_cfg_global.get("anchor_mode", "fixed_initial")).strip().lower()
    if eff_anchor_mode not in ("fixed_initial", "rolling_best"):
        eff_anchor_mode = "fixed_initial"
    eff_top_k = max(
        1,
        int(final_arbitration_top_k)
        if final_arbitration_top_k is not None
        else int(training_cfg.get("final_arbitration_top_k", 3)),
    )
    top_k_dir = ckpt_dir / "top_k"
    top_k_dir.mkdir(parents=True, exist_ok=True)
    hw_profile["effective_n_epochs"] = int(resolved_n_epochs)

    # Seed iterative Self-Play opponent ONNX file & pin initial Stage-1 Anchor at Step 0
    effective_sp_model = gated_sp_model
    sp_opponent_path: Optional[Path] = None
    if gated_sp_model and effective_sp_ratio > 0.0:
        src_sp = Path(gated_sp_model)
        if self_play_refresh_freq > 0:
            sp_opponent_path = ckpt_dir / "self_play_opponent.onnx"
            src_onnx = src_sp if src_sp.suffix.lower() == ".onnx" else src_sp.with_suffix(".onnx")
            if src_onnx.exists():
                if src_onnx.resolve() != sp_opponent_path.resolve():
                    shutil.copy2(str(src_onnx), str(sp_opponent_path))
                effective_sp_model = str(sp_opponent_path)
            elif src_sp.exists() and src_sp.suffix.lower() == ".zip":
                tmp_sp_model = _load_maskable_ppo(src_sp, device="cpu")
                _export_policy_to_onnx(
                    tmp_sp_model, obs_dim, sp_opponent_path, metadata_props=onnx_meta, export_mode=eff_onnx_export_mode
                )
                effective_sp_model = str(sp_opponent_path)
            if sp_opponent_path.exists() and int(self_play_pool_size) > 1:
                try:
                    init_lm = SelfPlayLeagueManager(
                        pool_dir=sp_pool_dir,
                        max_historical=int(league_cfg_global.get("max_historical", max(1, int(self_play_pool_size) - 1))),
                        max_regression_margin=float(league_cfg_global.get("max_regression_margin", sp_regression_margin)),
                        anchor_prob=float(league_cfg_global.get("anchor_prob", 0.35)),
                        latest_prob=float(league_cfg_global.get("latest_prob", 0.35)),
                        historical_prob=float(league_cfg_global.get("historical_prob", 0.30)),
                    )
                    init_anchor_avg = sp_gate_info.get("observed_best_avg_placement")
                    pinned_p = init_lm.pin_anchor(
                        sp_opponent_path,
                        avg_placement=(float(init_anchor_avg) if init_anchor_avg is not None else None),
                        overwrite=(eff_anchor_mode == "rolling_best"),
                    )
                    print(
                        f"[train_ppo] Step-0 Self-Play Anchor pinned -> {pinned_p} "
                        f"(anchor_mode={eff_anchor_mode}, source={src_sp})"
                    )
                except Exception as init_lm_exc:
                    print(f"[train_ppo] Warning: Step-0 SelfPlayLeagueManager anchor pin skipped ({init_lm_exc}).")

    env_fns = [
        _make_masked_env(
            train_config,
            seed + i,
            monitor_file=str(log_dir / f"monitor_{i}.csv"),
            self_play_model_path=effective_sp_model,
            self_play_ratio=effective_sp_ratio,
            obs_noise_dropout_prob=obs_noise,
            structured_obs_dropout=structured_obs_dropout,
            cv_episode_dropout_prob=eff_cv_episode_dropout_prob,
            aux_reward_scale=1.0,
            self_play_pool_dir=(str(sp_pool_dir) if int(self_play_pool_size) > 1 else None),
            self_play_pool_size=int(self_play_pool_size),
        )
        for i in range(max(1, n_envs))
    ]
    use_subproc = (vec_env_type == "subproc") or (vec_env_type == "auto" and n_envs > 1)
    if use_subproc:
        try:
            from src.combat_sim_fast import warmup_numba_combat_kernels

            _numba_warm = warmup_numba_combat_kernels(config=train_config)
            print(f"[train_ppo] Numba combat warmup: {_numba_warm}")
        except Exception as _nw_exc:
            logger.debug("Numba warmup skipped: %s", _nw_exc)
    vec_env = SubprocVecEnv(env_fns) if use_subproc else DummyVecEnv(env_fns)

    checkpoint_callback = CheckpointCallback(
        save_freq=max(1, checkpoint_freq // max(1, n_envs)),
        save_path=str(periodic_dir),
        name_prefix="maskable_ppo_mcgg",
        save_replay_buffer=False,
        save_vecnormalize=False,
    )

    class _PeriodicEvalAndRefreshCallback(BaseCallback):
        def __init__(
            self,
            initial_best: Optional[Dict[str, Any]] = None,
            actor_freeze_cb: Optional[ActorFreezeWarmupCallback] = None,
        ) -> None:
            super().__init__(verbose=1)
            self._last_eval_step = 0
            self._last_refresh_step = 0
            self._actor_freeze_cb = actor_freeze_cb
            init = initial_best or {}
            self.best_avg_placement: float = float(init.get("best_avg_placement", float("inf")))
            self.best_selection_score: float = float(init.get("best_selection_score", self.best_avg_placement))
            self.best_avg_reward: float = float(init.get("best_avg_reward", float("-inf")))
            self.best_model_path: Optional[str] = init.get("best_model_path")
            self.best_onnx_path: Optional[str] = init.get("best_onnx_path")
            self.eval_history: List[Dict[str, Any]] = []
            self.top_k_candidates: List[Dict[str, Any]] = []
            self.refresh_count: int = 0
            self.skipped_frozen_evals: int = 0

        def _on_training_start(self) -> None:
            self._last_eval_step = int(self.num_timesteps)
            self._last_refresh_step = int(self.num_timesteps)

        def _on_step(self) -> bool:
            if eval_freq > 0 and (self.num_timesteps - self._last_eval_step) >= eval_freq:
                if _should_skip_periodic_eval(self._actor_freeze_cb):
                    self._last_eval_step = int(self.num_timesteps)
                    self.skipped_frozen_evals += 1
                    print(
                        f"[train_ppo] Skipping redundant periodic eval @ {self.num_timesteps:,} steps "
                        f"(actor frozen for critic calibration)."
                    )
                else:
                    self._last_eval_step = int(self.num_timesteps)
                    ev = _evaluate_policy(self.model, config, episodes=max(1, eval_episodes), base_seed=6000)
                    ev["timesteps"] = int(self.num_timesteps)
                    league_ev: Optional[Dict[str, Any]] = None
                    if eval_self_play_anchor:
                        anchor_p = _resolve_anchor_onnx_path(
                            ckpt_dir, best_dir, sp_pool_dir if int(self_play_pool_size) > 1 else None, effective_sp_model
                        )
                        if anchor_p:
                            league_ev = _evaluate_policy(
                                self.model,
                                config,
                                episodes=max(1, eval_episodes),
                                base_seed=6000,
                                opponent_onnx_path=anchor_p,
                                opponent_ratio=1.0,
                            )
                            ev["league_avg_placement"] = league_ev.get("avg_placement")
                    self.eval_history.append(ev)
                    avg_p = float(ev["avg_placement"])
                    avg_r = float(ev["avg_reward"])
                    sel_score = compute_model_selection_score(ev, league_ev, metric=eff_best_selection_metric)
                    ev["selection_score"] = round(float(sel_score), 4)
                    is_better = (sel_score < self.best_selection_score) or (
                        abs(sel_score - self.best_selection_score) < 1e-6 and avg_r > self.best_avg_reward
                    )
                    if is_better:
                        self.best_avg_placement = avg_p
                        self.best_selection_score = sel_score
                        self.best_avg_reward = avg_r
                        b_zip = best_dir / "ppo_mcgg_best.zip"
                        b_onnx = best_dir / "ppo_mcgg_best.onnx"
                        self.model.save(str(b_zip))
                        self.best_model_path = str(b_zip)
                        self.best_onnx_path = _export_policy_to_onnx(
                            self.model, obs_dim, b_onnx, metadata_props=onnx_meta, export_mode=eff_onnx_export_mode
                        )
                        print(
                            f"[train_ppo] New BEST @ {self.num_timesteps:,} steps: "
                            f"avg_place={avg_p:.3f}, top4={ev['top4_rate']*100:.1f}%, 1st={ev['win1_rate']*100:.1f}%, "
                            f"avg_2★={ev['avg_2star_units_per_game']:.2f}, avg_3★={ev['avg_3star_units_per_game']:.2f}, "
                            f"avg_rew={avg_r:.3f} -> saved {b_zip}"
                        )
                    else:
                        print(
                            f"[train_ppo] Eval @ {self.num_timesteps:,} steps: "
                            f"avg_place={avg_p:.3f} (best={self.best_avg_placement:.3f}), avg_rew={avg_r:.3f}"
                        )

                    if eff_top_k > 1:
                        cand_rank_key = (float(sel_score), -float(avg_r))
                        should_keep = len(self.top_k_candidates) < eff_top_k or cand_rank_key < (
                            float(self.top_k_candidates[-1]["selection_score"]),
                            -float(self.top_k_candidates[-1]["avg_reward"]),
                        )
                        if should_keep:
                            tk_zip = top_k_dir / f"cand_step_{int(self.num_timesteps)}.zip"
                            self.model.save(str(tk_zip))
                            self.top_k_candidates = [
                                c for c in self.top_k_candidates if int(c["timesteps"]) != int(self.num_timesteps)
                            ]
                            self.top_k_candidates.append(
                                {
                                    "timesteps": int(self.num_timesteps),
                                    "path": str(tk_zip),
                                    "selection_score": float(sel_score),
                                    "avg_placement": float(avg_p),
                                    "avg_reward": float(avg_r),
                                }
                            )
                            self.top_k_candidates.sort(
                                key=lambda c: (float(c["selection_score"]), -float(c["avg_reward"]))
                            )
                            while len(self.top_k_candidates) > eff_top_k:
                                evicted = self.top_k_candidates.pop()
                                ev_p = Path(str(evicted["path"]))
                                if ev_p.exists():
                                    ev_p.unlink(missing_ok=True)

            if (
                sp_opponent_path is not None
                and self_play_refresh_freq > 0
                and (self.num_timesteps - self._last_refresh_step) >= self_play_refresh_freq
            ):
                self._last_refresh_step = int(self.num_timesteps)
                cand_avg_p = float(self.eval_history[-1]["avg_placement"]) if self.eval_history else None
                if should_refresh_self_play_pool(cand_avg_p, self.best_avg_placement, regression_margin=sp_regression_margin):
                    _export_policy_to_onnx(
                        self.model, obs_dim, sp_opponent_path, metadata_props=onnx_meta, export_mode=eff_onnx_export_mode
                    )
                    if int(self_play_pool_size) > 1:
                        lm_managed = False
                        try:
                            league_cfg = config.raw.get("training", {}).get("self_play_league", {})
                            lm = SelfPlayLeagueManager(
                                pool_dir=sp_pool_dir,
                                max_historical=int(league_cfg.get("max_historical", max(1, int(self_play_pool_size) - 1))),
                                max_regression_margin=float(league_cfg.get("max_regression_margin", sp_regression_margin)),
                                anchor_prob=float(league_cfg.get("anchor_prob", 0.35)),
                                latest_prob=float(league_cfg.get("latest_prob", 0.35)),
                                historical_prob=float(league_cfg.get("historical_prob", 0.30)),
                            )
                            if self.best_onnx_path and Path(self.best_onnx_path).exists():
                                lm.pin_anchor(
                                    Path(self.best_onnx_path),
                                    avg_placement=self.best_avg_placement,
                                    overwrite=(eff_anchor_mode == "rolling_best"),
                                )
                            lm.maybe_admit_snapshot(
                                sp_opponent_path,
                                timesteps=int(self.num_timesteps),
                                avg_placement=float(cand_avg_p if cand_avg_p is not None else self.best_avg_placement),
                                best_avg_placement=self.best_avg_placement,
                            )
                            lm_managed = True
                        except Exception as lm_exc:
                            print(f"[train_ppo] Warning: SelfPlayLeagueManager update skipped ({lm_exc}).")
                        if not lm_managed:
                            if self.best_onnx_path and Path(self.best_onnx_path).exists():
                                anchor_p = sp_pool_dir / "self_play_best_anchor.onnx"
                                _atomic_copy_file(Path(self.best_onnx_path), anchor_p)
                            snap_p = sp_pool_dir / f"self_play_snap_{int(self.num_timesteps)}.onnx"
                            _atomic_copy_file(sp_opponent_path, snap_p)
                            all_snaps = sorted(
                                sp_pool_dir.glob("self_play_snap_*.onnx"),
                                key=lambda fp: fp.stat().st_mtime,
                                reverse=True,
                            )
                            for stale in all_snaps[max(1, int(self_play_pool_size) - 1) :]:
                                stale.unlink(missing_ok=True)
                    self.refresh_count += 1
                    print(
                        f"[train_ppo] Gated Self-Play opponent refreshed (#{self.refresh_count}) "
                        f"@ {self.num_timesteps:,} steps -> {sp_opponent_path} (pool_size={int(self_play_pool_size)}, "
                        f"margin={sp_regression_margin:.2f})"
                    )
                else:
                    print(
                        f"[train_ppo] Self-Play refresh SKIPPED (quality gate) @ {self.num_timesteps:,} steps: "
                        f"cand={cand_avg_p} > best={self.best_avg_placement:.3f} + margin={sp_regression_margin:.2f}"
                    )
            return True

    resumed_from: Optional[str] = None
    resume_start_frac: float = 0.0
    stage_freeze_frac: float = min(0.9, float(max(0, int(actor_freeze_steps))) / float(max(1, int(total_timesteps))))
    model = None
    if resume:
        if resume_checkpoint:
            latest_ckpt: Optional[Path] = Path(resume_checkpoint)
            if not latest_ckpt.exists():
                raise FileNotFoundError(f"--resume-checkpoint not found: {latest_ckpt}")
        else:
            latest_ckpt = _find_latest_checkpoint(ckpt_dir)
        if latest_ckpt is not None:
            print(
                f"[train_ppo] Resuming from checkpoint: {latest_ckpt} "
                f"(device={device}, lr={learning_rate}, lr_schedule={lr_schedule}, clip_range={clip_range}, "
                f"ent_coef={ent_coef}, target_kl={target_kl})"
            )
            lr_fn = _build_lr_schedule(float(learning_rate), lr_schedule)
            cr_f = float(clip_range)
            custom_objects: Dict[str, Any] = {
                "learning_rate": float(learning_rate),
                "lr_schedule": lr_fn,
                "clip_range": lambda _progress_remaining: cr_f,
                "ent_coef": float(ent_coef),
                "target_kl": target_kl,
            }
            if auto_hw or n_steps is not None:
                custom_objects["n_steps"] = int(resolved_n_steps)
            if auto_hw or batch_size is not None:
                custom_objects["batch_size"] = int(resolved_batch_size)
            if auto_hw or n_epochs is not None:
                custom_objects["n_epochs"] = int(resolved_n_epochs)
            model = _load_maskable_ppo(
                latest_ckpt,
                env=vec_env,
                device=device,
                discount_mode=eff_discount_mode,
                round_gamma=eff_round_gamma,
                prep_gamma=eff_prep_gamma,
                extra_custom_objects=custom_objects,
            )
            _loaded_buf = getattr(model, "rollout_buffer", None)
            if eff_discount_mode == "round_boundary":
                assert isinstance(_loaded_buf, RoundAwareMaskableRolloutBuffer), (
                    f"Expected RoundAwareMaskableRolloutBuffer for discount_mode='round_boundary', "
                    f"got {type(_loaded_buf).__name__}"
                )
            elif eff_discount_mode == "step":
                assert not isinstance(_loaded_buf, RoundAwareMaskableRolloutBuffer), (
                    f"Expected standard MaskableRolloutBuffer for discount_mode='step', "
                    f"got {type(_loaded_buf).__name__}"
                )
            print(
                f"[train_ppo] Resumed buffer verified: buffer={type(_loaded_buf).__name__}, "
                f"discount_mode={eff_discount_mode}, gamma={getattr(model, 'gamma', None)}, "
                f"round_gamma={getattr(_loaded_buf, 'round_gamma', None)}, "
                f"prep_gamma={getattr(_loaded_buf, 'prep_gamma', None)}"
            )
            prior_steps = max(0, int(getattr(model, "num_timesteps", 0)))
            resume_start_frac = (
                float(prior_steps) / float(max(1, prior_steps + int(total_timesteps)))
                if prior_steps > 0
                else 0.0
            )
            _apply_resume_hyperparams(
                model,
                learning_rate=learning_rate,
                ent_coef=ent_coef,
                target_kl=target_kl,
                lr_schedule_type=lr_schedule,
                clip_range=clip_range,
                freeze_frac=stage_freeze_frac,
                resume_start_frac=resume_start_frac,
            )
            print(
                f"[train_ppo] Stage-local LR schedule calibrated for resume: "
                f"prior_steps={prior_steps:,}, stage_steps={int(total_timesteps):,}, "
                f"resume_start_frac={resume_start_frac:.4f}, lr_freeze_frac={stage_freeze_frac:.4f}"
            )
            resumed_from = str(latest_ckpt)
        else:
            print("[train_ppo] --resume requested, but no existing checkpoint found. Starting fresh.")

    initial_best: Optional[Dict[str, Any]] = None
    if resumed_from is not None:
        loaded_best = _load_existing_best_state(ckpt_dir, best_dir, sample_env_dims.obs_n, sample_env_dims.action_n)
        if loaded_best["best_avg_placement"] < float("inf"):
            initial_best = loaded_best
            print(
                f"[train_ppo] Preserving prior best checkpoint across --resume: "
                f"avg_place={loaded_best['best_avg_placement']:.3f} ({loaded_best['best_onnx_path']})"
            )

    actor_freeze_cb = ActorFreezeWarmupCallback(freeze_steps=max(0, int(actor_freeze_steps)))
    eval_refresh_cb = _PeriodicEvalAndRefreshCallback(initial_best=initial_best, actor_freeze_cb=actor_freeze_cb)
    # Place actor_freeze_cb BEFORE eval_refresh_cb so unfreezing happens prior to periodic eval check
    class _RoundBoundaryGammaCallback(BaseCallback):
        """Bind `round_ended` flags BEFORE `rollout_buffer.add()` (exact SB3/sb3-contrib `collect_rollouts()` order)."""

        def _on_step(self) -> bool:
            infos = self.locals.get("infos")
            buf = getattr(self.model, "rollout_buffer", None)
            if infos is not None and buf is not None:
                if hasattr(buf, "set_pending_round_ended_from_infos"):
                    buf.set_pending_round_ended_from_infos(infos)
                elif hasattr(buf, "update_last_step_gammas_from_infos"):
                    buf.update_last_step_gammas_from_infos(infos)
            return True

    cb_list: List[Any] = [checkpoint_callback]
    if eff_discount_mode == "round_boundary":
        cb_list.append(_RoundBoundaryGammaCallback())
    if actor_freeze_cb.freeze_steps > 0:
        cb_list.append(actor_freeze_cb)
    if abs(float(aux_reward_scale_end) - 1.0) > 1e-6:
        cb_list.append(
            AuxRewardAnnealCallback(
                total_timesteps=total_timesteps,
                start_scale=1.0,
                end_scale=float(aux_reward_scale_end),
                max_ipc_failures=int(training_cfg.get("callback_ipc_max_failures", 3)),
            )
        )
    if commander_sampling == "adaptive" and config.feature_flags.use_commanders:
        cmd_ids_schema = resolve_commander_pool(config)
        cb_list.append(AdaptiveCommanderCurriculumCallback.from_config(cmd_ids_schema, config))
    cb_list.append(eval_refresh_cb)
    combined_callbacks = CallbackList(cb_list)

    fresh_freeze_frac = (
        min(0.9, float(actor_freeze_cb.freeze_steps) / float(max(1, total_timesteps)))
        if (resumed_from is None and actor_freeze_cb.freeze_steps > 0)
        else 0.0
    )

    if model is None:
        if eff_arch == "entity_transformer":
            extractor_kwargs = {
                "features_dim": int(extractor_spec["features_dim"]),
                "obs_layout": extractor_spec["obs_layout"],
                "d_model": int(extractor_spec["d_model"]),
                "nhead": int(extractor_spec["nhead"]),
                "num_layers": int(extractor_spec["num_layers"]),
                "d_ff": int(extractor_spec["d_ff"]),
                "unit_embed_dim": int(extractor_spec["unit_embed_dim"]),
            }
        else:
            extractor_kwargs = {
                "features_dim": int(training_cfg.get("features_dim", extractor_spec["features_dim"])),
                "base_dim": obs_layout["base_dim"],
                "shop_offset": obs_layout["shop_offset"],
                "shop_slots": obs_layout["shop_slots"],
                "shop_slot_dim": obs_layout["shop_slot_dim"],
                "bench_offset": obs_layout["bench_offset"],
                "bench_size": obs_layout["bench_size"],
                "bench_slot_dim": obs_layout["bench_slot_dim"],
                "board_offset": obs_layout["board_offset"],
                "max_board_slots": obs_layout["max_board_slots"],
                "board_slot_dim": obs_layout["board_slot_dim"],
                "tail_offset": obs_layout["tail_offset"],
                "tail_dim": obs_layout["tail_dim"],
                "slot_hidden": int(training_cfg.get("slot_hidden", extractor_spec["slot_hidden"])),
                "slot_proj_dims": {
                    "shop": int(extractor_spec.get("shop_proj_dim", 16)),
                    "bench": int(extractor_spec.get("bench_proj_dim", 12)),
                    "board": int(extractor_spec.get("board_proj_dim", 8)),
                },
                "use_layer_norm": True,
                "mask_empty_slots": True,
            }
        policy_kwargs: Dict[str, Any] = {
            "features_extractor_class": eff_extractor_cls,
            "features_extractor_kwargs": extractor_kwargs,
            "share_features_extractor": bool(share_features_extractor),
            "net_arch": extractor_spec.get("net_arch", training_cfg.get("net_arch", {"pi": [256, 128], "vf": [256, 128]})),
            "activation_fn": nn.ReLU,
        }
        if eff_arch == "entity_transformer" and eff_use_pointer_head:
            from src.state_schema import get_action_layout

            policy_kwargs["use_pointer_head"] = True
            policy_kwargs["action_layout"] = get_action_layout(config)
        ppo_extra_kwargs: Dict[str, Any] = {}
        if eff_discount_mode == "round_boundary":
            round_buf_cls = build_round_aware_rollout_buffer_cls(
                round_gamma=eff_round_gamma,
                prep_gamma=eff_prep_gamma,
            )
            if round_buf_cls is None:
                raise RuntimeError(
                    "discount_mode='round_boundary' requires sb3_contrib MaskableRolloutBuffer, "
                    "but build_round_aware_rollout_buffer_cls() returned None."
                )
            ppo_extra_kwargs["rollout_buffer_class"] = round_buf_cls
            ppo_extra_kwargs["rollout_buffer_kwargs"] = {
                "round_gamma": eff_round_gamma,
                "prep_gamma": eff_prep_gamma,
            }
            print(
                f"[train_ppo] Using RoundAwareMaskableRolloutBuffer "
                f"(prep_gamma={eff_prep_gamma}, round_gamma={eff_round_gamma})"
            )
        eff_gamma = float(training_cfg.get("gamma", 0.996))
        eff_gae_lambda = float(training_cfg.get("gae_lambda", 0.96))
        eff_vf_coef = float(training_cfg.get("vf_coef", 0.5))
        eff_max_grad_norm = float(training_cfg.get("max_grad_norm", 0.5))
        model = MaskablePPO(
            policy=eff_policy_entry,
            env=vec_env,
            learning_rate=_build_lr_schedule(float(learning_rate), lr_schedule, freeze_frac=fresh_freeze_frac),
            n_steps=resolved_n_steps,
            batch_size=resolved_batch_size,
            n_epochs=resolved_n_epochs,
            gamma=eff_gamma,
            gae_lambda=eff_gae_lambda,
            vf_coef=eff_vf_coef,
            max_grad_norm=eff_max_grad_norm,
            clip_range=float(clip_range),
            ent_coef=ent_coef,
            target_kl=target_kl,
            policy_kwargs=policy_kwargs,
            device=device,
            seed=seed,
            verbose=1,
            **ppo_extra_kwargs,
        )

    bc_summary: Optional[Dict[str, Any]] = None
    bc_gate_info: Optional[Dict[str, Any]] = None
    if bc_episodes > 0 or bc_replay_npz:
        if resumed_from is None:
            bc_summary = _pretrain_behavior_cloning(
                model=model,
                config=config,
                bc_episodes=bc_episodes,
                bc_epochs=bc_epochs,
                bc_critic_epochs=bc_critic_epochs,
                bc_lr=bc_lr,
                bc_batch_size=bc_batch_size,
                bc_teacher=bc_teacher,
                bc_replay_npz=bc_replay_npz,
                bc_end_prep_weight=bc_end_prep_weight,
                bc_filter_top_placement=bc_filter_top_placement,
                bc_val_ratio=bc_val_ratio,
                bc_weight_decay=bc_weight_decay,
                bc_critic_lr=bc_critic_lr,
                bc_critic_weight_decay=bc_critic_weight_decay,
                bc_critic_lr_schedule=bc_critic_lr_schedule,
                bc_critic_early_stop_patience=bc_critic_early_stop_patience,
                obs_noise=0.0,
                seed=seed,
                eval_episodes=eval_episodes,
                gamma=float(training_cfg.get("gamma", 0.996)),
                discount_mode=eff_discount_mode,
                round_gamma=eff_round_gamma,
                prep_gamma=eff_prep_gamma,
            )
            pre_ev = bc_summary.get("pre_ppo_eval")
            if isinstance(pre_ev, dict):
                ev_rec = dict(pre_ev)
                ev_rec["timesteps"] = 0
                eval_refresh_cb.eval_history.append(ev_rec)
                bc_p = float(pre_ev["avg_placement"])
                bc_r = float(pre_ev["avg_reward"])
                if bc_p < eval_refresh_cb.best_avg_placement or (
                    abs(bc_p - eval_refresh_cb.best_avg_placement) < 1e-6 and bc_r > eval_refresh_cb.best_avg_reward
                ):
                    b_zip = best_dir / "ppo_mcgg_best.zip"
                    b_onnx = best_dir / "ppo_mcgg_best.onnx"
                    model.save(str(b_zip))
                    eval_refresh_cb.best_model_path = str(b_zip)
                    eval_refresh_cb.best_onnx_path = _export_policy_to_onnx(
                        model, obs_dim, b_onnx, metadata_props=onnx_meta, export_mode=eff_onnx_export_mode
                    )
                    eval_refresh_cb.best_avg_placement = bc_p
                    eval_refresh_cb.best_selection_score = compute_model_selection_score(
                        pre_ev, None, metric=eff_best_selection_metric
                    )
                    eval_refresh_cb.best_avg_reward = bc_r
                    print(
                        f"[train_ppo] Initial BC BEST @ 0 steps: "
                        f"avg_place={bc_p:.3f}, avg_rew={bc_r:.3f} -> saved {b_zip}"
                    )

                bc_gate_info = _check_bc_quality_gate(pre_ev, resolved_bc_min_avg_place)
                bc_gate_info["resolution"] = bc_gate_resolution
                bc_summary["quality_gate"] = bc_gate_info
                if not bc_gate_info["passed"]:
                    vec_env.close()
                    abort_metrics: Dict[str, Any] = {
                        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
                        "project_version": project_version,
                        "git_commit": git_commit,
                        "obs_schema_version": config.obs_schema_version,
                        "aborted_by_bc_quality_gate": True,
                        "resolved_quality_gates": {
                            "bc": bc_gate_resolution,
                            "self_play": sp_gate_resolution,
                        },
                        "bc_quality_gate": bc_gate_info,
                        "bc_warmstart": bc_summary,
                        "obs_n": sample_env_dims.obs_n,
                        "action_n": sample_env_dims.action_n,
                        "schema_version": config.schema_version,
                        "share_features_extractor": bool(share_features_extractor),
                        "best_selection_metric": eff_best_selection_metric,
                        "best_selection_score": round(eval_refresh_cb.best_selection_score, 4) if eval_refresh_cb.best_selection_score < float("inf") else None,
                        "best_eval_avg_placement": round(eval_refresh_cb.best_avg_placement, 3),
                        "best_model_path": eval_refresh_cb.best_model_path,
                        "best_onnx_path": eval_refresh_cb.best_onnx_path,
                    }
                    with (ckpt_dir / "train_metrics.json").open("w", encoding="utf-8") as f:
                        json.dump(abort_metrics, f, indent=2)
                    _maybe_unassign_colab(auto_unassign, reason="bc_quality_gate_aborted")
                    raise RuntimeError(
                        f"[train_ppo] Pre-PPO BC Quality Gate FAILED: "
                        f"pre_ppo_eval avg_placement={bc_p:.3f} > resolved --bc-min-avg-place={resolved_bc_min_avg_place:.3f} "
                        f"({bc_gate_resolution['formula']}). "
                        f"Saved diagnostics to {ckpt_dir / 'train_metrics.json'} and aborted before PPO rollouts."
                    )
        else:
            print("[train_ppo] Skipping BC warm-start because --resume loaded an existing checkpoint.")

    print(
        f"[train_ppo] device={model.device}, arch={eff_arch}, extractor={eff_extractor_name}(pointer={eff_use_pointer_head},share={share_features_extractor}), "
        f"vec_env={'SubprocVecEnv' if use_subproc else 'DummyVecEnv'}, "
        f"n_envs={n_envs}, n_steps={resolved_n_steps}, batch_size={resolved_batch_size}, n_epochs={resolved_n_epochs}, "
        f"lr={learning_rate} ({lr_schedule}), clip_range={clip_range}, ent_coef={ent_coef}, target_kl={target_kl}, "
        f"obs_noise={obs_noise}, actor_freeze_steps={actor_freeze_cb.freeze_steps}, "
        f"self_play={bool(effective_sp_model and effective_sp_ratio > 0.0)}"
    )
    try:
        model.learn(
            total_timesteps=total_timesteps,
            callback=combined_callbacks,
            reset_num_timesteps=(resumed_from is None),
        )
    finally:
        actor_freeze_cb.unfreeze()
    vec_env.close()

    model_path = ckpt_dir / "ppo_mcgg.zip"
    model.save(str(model_path))

    sample_env = MCGGSimEnv(config=config, seed=seed)
    onnx_path = ckpt_dir / "ppo_mcgg.onnx"
    exported_onnx = _export_policy_to_onnx(
        model, sample_env.obs_n, onnx_path, metadata_props=onnx_meta, export_mode=eff_onnx_export_mode
    )
    default_final_n = max(1, 3 * len(resolve_commander_pool(config))) if config.feature_flags.use_commanders else 111
    final_n = max(1, int(final_eval_episodes)) if final_eval_episodes is not None else default_final_n
    eval_stats = _evaluate_policy(model, config, episodes=final_n, base_seed=5000, stratify_commanders=True)
    baseline_stats, final_baseline_cache_hit = _get_or_compute_baseline_eval(
        config=config, ckpt_dir=ckpt_dir, episodes=final_n, base_seed=5000, stratify_commanders=True
    )

    anchor_path = _resolve_anchor_onnx_path(
        ckpt_dir, best_dir, sp_pool_dir if int(self_play_pool_size) > 1 else None, effective_sp_model
    )
    league_eval_stats: Optional[Dict[str, Any]] = None
    if eval_self_play_anchor:
        if anchor_path:
            league_eval_stats = _evaluate_policy(
                model,
                config,
                episodes=final_n,
                base_seed=5000,
                stratify_commanders=True,
                opponent_onnx_path=anchor_path,
                opponent_ratio=1.0,
            )
            print(
                f"[train_ppo] Track 2 (frozen_ai_league, anchor={anchor_path}): "
                f"avg_place={league_eval_stats['avg_placement']:.3f}"
            )
        else:
            logger.warning("--eval-self-play-anchor enabled, but no anchor ONNX could be resolved; skipping Track 2.")

    cv_occluded_stats: Optional[Dict[str, Any]] = None
    sim_to_real_drop: Optional[float] = None
    if eval_cv_occluded:
        cv_occluded_stats = _evaluate_policy(
            model,
            config,
            episodes=final_n,
            base_seed=5000,
            stratify_commanders=True,
            cv_occluded_mode=True,
        )
        sim_to_real_drop = round(float(cv_occluded_stats["avg_placement"]) - float(eval_stats["avg_placement"]), 4)
        print(
            f"[train_ppo] Track 3 (cv_occluded): "
            f"avg_place={cv_occluded_stats['avg_placement']:.3f} (sim_to_real_drop={sim_to_real_drop:+.4f})"
        )

    # Same-seed commander-stratified final Top-K arbitration for best/ (apples-to-apples on base_seed=5000)
    b_zip = best_dir / "ppo_mcgg_best.zip"
    b_onnx = best_dir / "ppo_mcgg_best.onnx"
    final_timesteps = int(getattr(model, "num_timesteps", total_timesteps))
    arb_candidates: List[Dict[str, Any]] = [
        {
            "label": "final",
            "path": str(model_path),
            "timesteps": final_timesteps,
            "is_final": True,
            "eval_stats": eval_stats,
            "league_eval": league_eval_stats,
            "cv_occluded_eval": cv_occluded_stats,
        }
    ]
    seen_arb_paths: set[str] = {str(model_path.resolve())}
    seen_arb_steps: set[int] = set()
    cand_queue: List[Tuple[str, Path, Optional[int]]] = []
    if b_zip.exists() and eval_refresh_cb.best_model_path is not None:
        cand_queue.append(("prior_best", b_zip, None))
    for tk in eval_refresh_cb.top_k_candidates:
        tk_p = Path(str(tk["path"]))
        if tk_p.exists():
            cand_queue.append((f"top_k_{int(tk['timesteps'])}", tk_p, int(tk["timesteps"])))

    for cand_lbl, cand_p, cand_ts in cand_queue:
        try:
            r_str = str(cand_p.resolve())
        except OSError:
            r_str = str(cand_p)
        if r_str in seen_arb_paths:
            continue
        if cand_ts is not None and cand_ts in seen_arb_steps:
            continue
        try:
            cand_model = _load_maskable_ppo(
                cand_p,
                device=device,
                discount_mode=eff_discount_mode,
                round_gamma=eff_round_gamma,
                prep_gamma=eff_prep_gamma,
            )
            eff_cand_ts = int(getattr(cand_model, "num_timesteps", cand_ts or 0))
            if eff_cand_ts == final_timesteps and cand_lbl != "prior_best":
                continue
            if eff_cand_ts in seen_arb_steps:
                continue
            seen_arb_paths.add(r_str)
            seen_arb_steps.add(eff_cand_ts)
            cand_eval_50 = _evaluate_policy(
                cand_model, config, episodes=final_n, base_seed=5000, stratify_commanders=True
            )
            cand_league_eval: Optional[Dict[str, Any]] = None
            if eval_self_play_anchor and anchor_path:
                cand_league_eval = _evaluate_policy(
                    cand_model,
                    config,
                    episodes=final_n,
                    base_seed=5000,
                    stratify_commanders=True,
                    opponent_onnx_path=anchor_path,
                    opponent_ratio=1.0,
                )
            arb_candidates.append(
                {
                    "label": cand_lbl,
                    "path": str(cand_p),
                    "timesteps": eff_cand_ts,
                    "is_final": False,
                    "eval_stats": cand_eval_50,
                    "league_eval": cand_league_eval,
                    "cv_occluded_eval": None,
                }
            )
            print(
                f"[train_ppo] Final {final_n}-ep arbitration candidate `{cand_lbl}` (@ {eff_cand_ts:,} steps): "
                f"avg_place={cand_eval_50['avg_placement']:.3f}, rew={cand_eval_50['avg_reward']:.3f}"
                + (
                    f", league_place={cand_league_eval['avg_placement']:.3f}"
                    if cand_league_eval is not None
                    else ""
                )
            )
        except Exception as exc:
            print(f"[train_ppo] Warning: failed to re-evaluate arbitration candidate `{cand_lbl}` ({exc}); skipping.")

    winner_rec = _select_best_arbitration_candidate(arb_candidates, metric=eff_best_selection_metric)
    final_is_best = bool(winner_rec["is_final"])
    winning_checkpoint_timesteps = int(winner_rec["timesteps"])
    best_eval_50 = dict(winner_rec["eval_stats"])
    best_league_eval = winner_rec.get("league_eval")
    best_cv_occluded_stats = winner_rec.get("cv_occluded_eval")
    best_sim_to_real_drop = sim_to_real_drop

    if final_is_best:
        model.save(str(b_zip))
        eval_refresh_cb.best_model_path = str(b_zip)
        eval_refresh_cb.best_onnx_path = _export_policy_to_onnx(
            model, sample_env.obs_n, b_onnx, metadata_props=onnx_meta, export_mode=eff_onnx_export_mode
        )
    else:
        win_path = Path(str(winner_rec["path"]))
        win_model = _load_maskable_ppo(
            win_path,
            device=device,
            discount_mode=eff_discount_mode,
            round_gamma=eff_round_gamma,
            prep_gamma=eff_prep_gamma,
        )
        if win_path.resolve() != b_zip.resolve():
            win_model.save(str(b_zip))
        eval_refresh_cb.best_onnx_path = _export_policy_to_onnx(
            win_model, sample_env.obs_n, b_onnx, metadata_props=onnx_meta, export_mode=eff_onnx_export_mode
        )
        eval_refresh_cb.best_model_path = str(b_zip)
        if eval_cv_occluded:
            best_cv_occluded_stats = _evaluate_policy(
                win_model,
                config,
                episodes=final_n,
                base_seed=5000,
                stratify_commanders=True,
                cv_occluded_mode=True,
            )
            best_sim_to_real_drop = round(
                float(best_cv_occluded_stats["avg_placement"]) - float(best_eval_50["avg_placement"]), 4
            )
            print(
                f"[train_ppo] Winner `{winner_rec['label']}` Track 3 (cv_occluded): "
                f"avg_place={best_cv_occluded_stats['avg_placement']:.3f} "
                f"(sim_to_real_drop={best_sim_to_real_drop:+.4f})"
            )

    eval_refresh_cb.best_avg_placement = float(best_eval_50["avg_placement"])
    eval_refresh_cb.best_selection_score = float(winner_rec["selection_score"])
    eval_refresh_cb.best_avg_reward = float(best_eval_50["avg_reward"])

    arbitration_summary: List[Dict[str, Any]] = [
        {
            "label": str(c["label"]),
            "timesteps": int(c["timesteps"]),
            "is_winner": (c is winner_rec),
            "avg_placement": round(float(c["eval_stats"]["avg_placement"]), 4),
            "avg_reward": round(float(c["eval_stats"]["avg_reward"]), 4),
            "league_avg_placement": (
                round(float(c["league_eval"]["avg_placement"]), 4) if c.get("league_eval") is not None else None
            ),
            "selection_score": float(c["selection_score"]),
        }
        for c in arb_candidates
    ]
    self_play_league_summary: Optional[Dict[str, Any]] = None
    if int(self_play_pool_size) > 1 and (sp_pool_dir / "league_manifest.json").is_file():
        try:
            _sum_lm = SelfPlayLeagueManager(pool_dir=sp_pool_dir, read_only=True)
            self_play_league_summary = _sum_lm.get_league_summary(anchor_mode=eff_anchor_mode)
        except Exception:
            self_play_league_summary = None

    metrics: Dict[str, Any] = {
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "project_version": project_version,
        "git_commit": git_commit,
        "algorithm": "MaskablePPO",
        "architecture": eff_arch,
        "feature_extractor": eff_extractor_name,
        "use_pointer_head": bool(eff_use_pointer_head),
        "action_masking_enabled": True,
        "obs_noise_dropout_prob": obs_noise,
        "structured_obs_dropout": structured_obs_dropout,
        "cv_episode_dropout_prob": eff_cv_episode_dropout_prob,
        "discount_mode": eff_discount_mode,
        "gamma": float(training_cfg.get("gamma", 0.996)),
        "gae_lambda": float(training_cfg.get("gae_lambda", 0.96)),
        "vf_coef": float(training_cfg.get("vf_coef", 0.5)),
        "max_grad_norm": float(training_cfg.get("max_grad_norm", 0.5)),
        "round_gamma": eff_round_gamma,
        "prep_gamma": eff_prep_gamma,
        "best_selection_metric": eff_best_selection_metric,
        "best_selection_score": round(eval_refresh_cb.best_selection_score, 4) if eval_refresh_cb.best_selection_score < float("inf") else None,
        "eval_self_play_anchor": bool(eval_self_play_anchor),
        "eval_cv_occluded": bool(eval_cv_occluded),
        "aux_reward_scale_end": aux_reward_scale_end,
        "obs_schema_version": config.obs_schema_version,
        "commander_sampling": commander_sampling,
        "fast_bot_combat_train_only": bool(fast_bot_combat),
        "uncalibrated_fast_combat_override": bool(uncalibrated_fast_combat_override),
        "smart_bot_ratio": float(config.raw.get("lobby_bots", {}).get("smart_bot_ratio", 0.4)),
        "self_play_model": effective_sp_model,
        "self_play_ratio": effective_sp_ratio,
        "self_play_refresh_freq": self_play_refresh_freq,
        "self_play_pool_size": int(self_play_pool_size),
        "self_play_min_avg_place": resolved_sp_min_avg_place,
        "bc_min_avg_place": resolved_bc_min_avg_place,
        "resolved_quality_gates": {
            "bc": bc_gate_resolution,
            "self_play": sp_gate_resolution,
            "gate_baseline_cache_hit": bool(gate_cache_hit),
            "final_baseline_cache_hit": bool(final_baseline_cache_hit),
        },
        "self_play_quality_gate": sp_gate_info,
        "self_play_refreshes_done": eval_refresh_cb.refresh_count,
        "eval_freq": eval_freq,
        "eval_episodes": eval_episodes,
        "final_eval_episodes": final_n,
        "skipped_frozen_evals": eval_refresh_cb.skipped_frozen_evals,
        "resumed_from": resumed_from,
        "resume_checkpoint": resume_checkpoint,
        "obs_n": sample_env.obs_n,
        "action_n": sample_env.action_n,
        "n_envs": n_envs,
        "n_steps": resolved_n_steps,
        "batch_size": resolved_batch_size,
        "n_epochs": resolved_n_epochs,
        "share_features_extractor": bool(share_features_extractor),
        "actor_freeze_steps": actor_freeze_cb.freeze_steps,
        "resume_start_frac": round(resume_start_frac, 4),
        "lr_freeze_frac": round(stage_freeze_frac if resumed_from is not None else fresh_freeze_frac, 4),
        "auto_hw": auto_hw,
        "hardware_profile": hw_profile,
        "bc_warmstart": bc_summary,
        "total_timesteps": total_timesteps,
        "checkpoint_freq": checkpoint_freq,
        "seed": seed,
        "learning_rate": learning_rate,
        "lr_schedule": lr_schedule,
        "clip_range": clip_range,
        "ent_coef": ent_coef,
        "target_kl": target_kl,
        "schema_version": config.schema_version,
        "model_path": str(model_path),
        "onnx_path": exported_onnx,
        "best_eval_avg_placement": round(eval_refresh_cb.best_avg_placement, 3),
        "best_eval_avg_reward": round(eval_refresh_cb.best_avg_reward, 3),
        "worst_commander_id": best_eval_50.get("worst_commander_id"),
        "worst_commander_avg_place": best_eval_50.get("worst_commander_avg_place"),
        "worst_commander_noise_floor": best_eval_50.get("worst_commander_noise_floor"),
        "per_commander_avg_placement": best_eval_50.get("per_commander_avg_placement"),
        "per_commander_n": best_eval_50.get("per_commander_n"),
        "per_commander_se": best_eval_50.get("per_commander_se"),
        "eval_cap_hits": int(best_eval_50.get("eval_cap_hits", 0)),
        "best_model_path": eval_refresh_cb.best_model_path,
        "best_onnx_path": eval_refresh_cb.best_onnx_path,
        "final_is_best": bool(final_is_best),
        "winning_checkpoint_timesteps": winning_checkpoint_timesteps,
        "final_arbitration_top_k": eff_top_k,
        "arbitration_candidates": arbitration_summary,
        "track2_anchor_onnx_path": anchor_path if eval_self_play_anchor else None,
        "self_play_league_summary": self_play_league_summary,
        "final_eval_summary": _normalize_eval_summary(best_eval_50, "heuristic"),
        "league_eval_summary": _normalize_eval_summary(best_league_eval, "frozen_ai_league"),
        "cv_occluded_eval_summary": _normalize_eval_summary(best_cv_occluded_stats, "cv_occluded"),
        "sim_to_real_drop": best_sim_to_real_drop,
        "post_train_league_eval_summary": (
            _normalize_eval_summary(league_eval_stats, "frozen_ai_league") if not final_is_best else None
        ),
        "post_train_cv_occluded_eval_summary": (
            _normalize_eval_summary(cv_occluded_stats, "cv_occluded") if not final_is_best else None
        ),
        "post_train_sim_to_real_drop": (sim_to_real_drop if not final_is_best else None),
        "best_eval_50_episodes": best_eval_50,
        "periodic_eval_history": eval_refresh_cb.eval_history,
        "post_train_eval_50_episodes": eval_stats,
        "baseline_comparison_50_episodes": baseline_stats,
    }
    with (ckpt_dir / "train_metrics.json").open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print(f"[train_ppo] Saved MaskablePPO model to {model_path} (ONNX: {exported_onnx})")
    print(f"[train_ppo] Best checkpoint (50-ep verified): {eval_refresh_cb.best_model_path} (avg_place={eval_refresh_cb.best_avg_placement:.3f})")
    print(f"[train_ppo] Post-train 50-ep eval: {json.dumps(eval_stats)}")
    print(f"[train_ppo] Same-seed 50-ep baselines: {json.dumps(baseline_stats)}")

    _maybe_unassign_colab(auto_unassign, reason="training_completed")
    return model_path


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train MaskablePPO policy on MCGGSimEnv (v2.6.9).")
    parser.add_argument("--project-root", type=str, default=None)
    parser.add_argument("--timesteps", type=int, default=500_000)
    parser.add_argument("--checkpoint-freq", type=int, default=25_000)
    parser.add_argument("--n-envs", type=int, default=4)
    parser.add_argument("--n-steps", type=int, default=None, help="Rollout steps per env (default 1024, or auto-tuned by --auto-hw unless explicitly set).")
    parser.add_argument("--batch-size", type=int, default=None, help="Minibatch size (default 512, or auto-tuned by --auto-hw unless explicitly set).")
    parser.add_argument("--n-epochs", type=int, default=None, help="PPO optimization epochs per rollout (default 5, or auto-tuned by --auto-hw unless explicitly set).")
    parser.add_argument("--ent-coef", type=float, default=0.015, help="Entropy bonus coefficient to prevent policy collapse.")
    parser.add_argument("--target-kl", type=float, default=0.03, help="Target KL divergence for early-stopping unstable PPO updates.")
    parser.add_argument("--clip-range", type=float, default=0.2, help="PPO policy ratio clip range (default 0.2; recommended 0.15 for BC fine-tuning).")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--vec-env", type=str, default="auto", choices=["auto", "subproc", "dummy"])
    parser.add_argument("--obs-noise", type=float, default=0.0, help="Optional CV robustness noise/dropout prob (e.g. 0.01-0.02).")
    parser.add_argument("--structured-obs-dropout", type=float, default=0.0, help="Sim-to-Real structured dropout prob masking exact hidden pool & opponent scouting channels during training (0.0 in eval).")
    parser.add_argument("--aux-reward-scale-end", type=float, default=1.0, help="Stage-2 linear annealing target for non-terminal auxiliary shaping rewards (1.0 -> end_scale; terminal placement_rewards unchanged).")
    parser.add_argument("--obs-schema-version", type=str, default=None, choices=list(SUPPORTED_OBS_SCHEMAS), help="Observation schema version ('3.0.0' keeps obs_n=1759 frozen; '3.0.0' enables 37 commanders + Go Go Card offer & Emblem features).")
    parser.add_argument("--commander-sampling", type=str, default="uniform", choices=["uniform", "adaptive"], help="Commander sampling during training rollouts ('uniform' or 'adaptive' up-weighting bottom-quartile commanders; eval is always uniform).")
    parser.add_argument("--fast-bot-combat", action=argparse.BooleanOptionalAction, default=False, help="Experimental: use calibrated fast analytic bot-vs-bot combat in TRAINING envs only (guarded by checkpoints/fast_combat_calibration.json; eval envs ALWAYS use exact spatial combat).")
    parser.add_argument("--allow-uncalibrated-fast-combat", action="store_true", default=False, help="Override fast-combat calibration gate for experimental runs only (logs loud warning + uncalibrated_fast_combat_override=True).")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--lr-schedule", type=str, default="constant", choices=["constant", "cosine"], help="PPO learning rate schedule ('constant' or freeze-aligned 'cosine' annealing lr -> 0.1*lr).")
    parser.add_argument("--share-features-extractor", action=argparse.BooleanOptionalAction, default=False, help="Share SlotSharedMCGGExtractor between actor and critic (default False to prevent critic gradients from corrupting actor features).")
    parser.add_argument("--resume", action="store_true", help="Resume from latest periodic or final checkpoint (or --resume-checkpoint if provided).")
    parser.add_argument("--resume-checkpoint", type=str, default=None, help="Explicit .zip checkpoint path to load when --resume is set (e.g. checkpoints/best/ppo_mcgg_best.zip).")
    parser.add_argument("--eval-only", action="store_true", help="Load existing .zip checkpoint, export ONNX, run 50-ep PPO + Baseline evals, write train_metrics.json, and exit.")
    parser.add_argument("--checkpoint", type=str, default=None, help="Optional .zip checkpoint path for --eval-only (defaults to checkpoints/ppo_mcgg.zip).")
    parser.add_argument("--self-play-model", type=str, default=None, help="Optional .onnx or .zip checkpoint for Self-Play bots (auto-prefers fast .onnx if present).")
    parser.add_argument("--self-play-ratio", type=float, default=0.5, help="Fraction of 7 lobby bots driven by Self-Play policy (default 0.5 for ~3x faster Stage 2 & opponent diversity).")
    parser.add_argument("--self-play-refresh-freq", type=int, default=100_000, help="Refresh checkpoints/self_play_opponent.onnx every N steps (0 to disable).")
    parser.add_argument("--self-play-pool-size", type=int, default=4, help="Multi-checkpoint Self-Play opponent pool size (best + rolling snapshots; default 4).")
    parser.add_argument("--self-play-min-avg-place", type=parse_gate_spec, default=4.8, help="Self-Play Quality Gate: float or 'auto' (SmartReroll - self_play_gate_margin); falls back to standard bots (ratio=0.0) if prior best exceeds threshold.")
    parser.add_argument("--eval-freq", type=int, default=100_000, help="Run periodic best-checkpoint evaluation every N steps (0 to disable).")
    parser.add_argument("--eval-episodes", type=int, default=20, help="Number of episodes per periodic best-checkpoint evaluation.")
    parser.add_argument("--final-eval-episodes", type=int, default=None, help="Number of commander-stratified episodes for final post-train eval & best/ arbitration (default auto: 111 for canonical v3.0.0 [3x37]).")
    parser.add_argument("--bc-episodes", type=int, default=0, help="Optional Behavior Cloning warm-start teacher episodes on fresh runs (0 to disable; recommended 600).")
    parser.add_argument("--bc-epochs", type=int, default=25, help="Behavior Cloning actor pretraining epochs with AdamW + cosine LR schedule (default 25).")
    parser.add_argument("--bc-critic-epochs", type=int, default=12, help="Behavior Cloning critic warm-up epochs (default 12; 0 to disable).")
    parser.add_argument("--eval-self-play-anchor", action="store_true", help="Run optional frozen-anchor 7-bot AI league evaluation pass after heuristic eval.")
    parser.add_argument("--eval-cv-occluded", action="store_true", help="Run optional Track-3 CV-occluded (hidden pool/scouting masked) evaluation pass.")
    parser.add_argument("--best-selection-metric", type=str, default="heuristic", choices=["heuristic", "league", "composite"], help="Metric track used for best-model arbitration (default heuristic).")
    parser.add_argument("--discount-mode", type=str, default=None, choices=["step", "round_boundary"], help="Discount mode override ('step' or 'round_boundary'; defaults to config training.discount_mode).")
    parser.add_argument("--round-gamma", type=float, default=None, help="Discount factor applied at round boundaries when discount_mode='round_boundary' (defaults to config training.round_gamma).")
    parser.add_argument("--prep-gamma", type=float, default=None, help="Discount factor applied intra-round when discount_mode='round_boundary' (defaults to config training.prep_gamma).")
    parser.add_argument("--architecture", type=str, default=None, choices=["slot_shared", "entity_transformer"], help="Feature extractor architecture (defaults to config model.architecture, else slot_shared).")
    parser.add_argument("--bc-lr", type=float, default=1e-3, help="Behavior Cloning initial AdamW learning rate (cosine-annealed to 0.1x).")
    parser.add_argument("--bc-weight-decay", type=float, default=1e-4, help="Behavior Cloning AdamW weight decay (default 1e-4).")
    parser.add_argument("--bc-val-ratio", type=float, default=0.1, help="Episode-level validation split ratio for BC best-val restoration (default 0.1, clamped to [0.0, 0.4]).")
    parser.add_argument("--bc-filter-top-placement", type=int, default=0, help="Optional Filtered BC: keep only teacher episodes finishing <= this placement (0 = keep all, e.g. 4 = Top-4 only).")
    parser.add_argument("--bc-batch-size", type=int, default=512, help="Behavior Cloning mini-batch size.")
    parser.add_argument("--bc-teacher", type=str, default="meta_hybrid", choices=["meta_hybrid", "smart_reroll", "greedy_economy", "mixed_best"], help="Teacher baseline(s) for Behavior Cloning warm-start (default meta_hybrid).")
    parser.add_argument("--bc-replay-npz", type=str, default=None, help="Optional offline replay .npz dataset (from src/replay_extractor.py) to concatenate with synthetic BC transitions.")
    parser.add_argument("--bc-end-prep-weight", type=float, default=1.0, help="Optional loss weight for action=0 (END_PREP) during BC cross-entropy (default 1.0 unbiased; <1.0 reduces early END_PREP).")
    parser.add_argument("--bc-min-avg-place", type=parse_gate_spec, default=5.5, help="Pre-PPO BC Quality Gate: float or 'auto' (GreedyEconomy + bc_gate_margin); abort before PPO if Pre-PPO BC eval exceeds threshold (0 to disable).")
    parser.add_argument("--actor-freeze-steps", type=int, default=0, help="Freeze actor modules for first N steps of model.learn() so critic calibrates on-policy (recommended 100000 with BC).")
    parser.add_argument("--auto-unassign", action="store_true", help="Auto-release Colab GPU runtime after saving checkpoints, ONNX, and metrics (and on BC gate abort).")
    parser.add_argument("--auto-hw", action="store_true", help="Auto-detect GPU tier (T4/G4/L4/A100/CPU) and vCPU count to tune device, n_envs, n_steps, batch_size, and n_epochs (respects explicit CLI overrides).")
    parser.add_argument("--metrics-out", type=str, default=None, help="Optional custom output path for --eval-only JSON metrics (defaults to checkpoints/train_metrics.json).")
    parser.add_argument("--no-update-best", action="store_true", help="Read-only --eval-only audit mode: do not modify checkpoints/best/ or checkpoints/ppo_mcgg.onnx.")
    parser.add_argument("--final-arbitration-top-k", type=int, default=None, help="Number of top periodic checkpoints to retain for final 111-ep apples-to-apples arbitration (defaults to config training.final_arbitration_top_k).")
    parser.add_argument("--bc-critic-lr", type=float, default=None, help="Optional Critic BC AdamW learning rate override (defaults to config training.bc_critic_lr).")
    parser.add_argument("--bc-critic-weight-decay", type=float, default=None, help="Optional Critic BC AdamW weight decay override (defaults to config training.bc_critic_weight_decay).")
    parser.add_argument("--bc-critic-lr-schedule", type=str, default=None, choices=["cosine", "constant"], help="Optional Critic BC LR schedule override ('cosine' or 'constant').")
    parser.add_argument("--bc-critic-early-stop-patience", type=int, default=None, help="Optional Critic BC early-stopping patience on validation MSE (0 disables).")
    return parser


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()

    root = resolve_project_root(args.project_root)
    if args.eval_only:
        import sys as _sys

        _eval_cfg = load_config(root / "configs" / "mcgg_config.json")
        if args.obs_schema_version is not None:
            _eval_cfg.raw["obs_schema_version"] = str(args.obs_schema_version)
        _explicit_eval_ep = any(a == "--eval-episodes" or a.startswith("--eval-episodes=") for a in _sys.argv[1:])
        if args.final_eval_episodes is not None:
            _eval_n = max(1, int(args.final_eval_episodes))
        elif _explicit_eval_ep:
            _eval_n = max(1, int(args.eval_episodes))
        else:
            _eval_n = max(1, 3 * len(resolve_commander_pool(_eval_cfg))) if _eval_cfg.feature_flags.use_commanders else 111
        evaluate_checkpoint(
            root,
            checkpoint=args.checkpoint,
            seed=args.seed,
            device=args.device,
            eval_episodes=_eval_n,
            auto_unassign=args.auto_unassign,
            obs_schema_version=args.obs_schema_version,
            eval_self_play_anchor=args.eval_self_play_anchor,
            eval_cv_occluded=args.eval_cv_occluded,
            best_selection_metric=args.best_selection_metric,
            anchor_onnx_path=args.self_play_model,
            metrics_out=args.metrics_out,
            no_update_best=args.no_update_best,
        )
        return

    train_ppo(
        root,
        total_timesteps=args.timesteps,
        seed=args.seed,
        learning_rate=args.lr,
        lr_schedule=args.lr_schedule,
        clip_range=args.clip_range,
        checkpoint_freq=args.checkpoint_freq,
        n_envs=args.n_envs,
        n_steps=args.n_steps,
        batch_size=args.batch_size,
        n_epochs=args.n_epochs,
        ent_coef=args.ent_coef,
        target_kl=args.target_kl,
        device=args.device,
        vec_env_type=args.vec_env,
        obs_noise=args.obs_noise,
        structured_obs_dropout=args.structured_obs_dropout,
        aux_reward_scale_end=args.aux_reward_scale_end,
        obs_schema_version=args.obs_schema_version,
        commander_sampling=args.commander_sampling,
        fast_bot_combat=args.fast_bot_combat,
        allow_uncalibrated_fast_combat=args.allow_uncalibrated_fast_combat,
        resume=args.resume,
        resume_checkpoint=args.resume_checkpoint,
        self_play_model=args.self_play_model,
        self_play_ratio=args.self_play_ratio,
        self_play_refresh_freq=args.self_play_refresh_freq,
        self_play_pool_size=args.self_play_pool_size,
        self_play_min_avg_place=args.self_play_min_avg_place,
        eval_freq=args.eval_freq,
        eval_episodes=args.eval_episodes,
        final_eval_episodes=args.final_eval_episodes,
        auto_unassign=args.auto_unassign,
        auto_hw=args.auto_hw,
        share_features_extractor=args.share_features_extractor,
        bc_episodes=args.bc_episodes,
        bc_epochs=args.bc_epochs,
        bc_critic_epochs=args.bc_critic_epochs,
        bc_lr=args.bc_lr,
        bc_batch_size=args.bc_batch_size,
        bc_teacher=args.bc_teacher,
        bc_replay_npz=args.bc_replay_npz,
        bc_end_prep_weight=args.bc_end_prep_weight,
        bc_filter_top_placement=args.bc_filter_top_placement,
        bc_val_ratio=args.bc_val_ratio,
        bc_weight_decay=args.bc_weight_decay,
        bc_min_avg_place=args.bc_min_avg_place,
        actor_freeze_steps=args.actor_freeze_steps,
        eval_self_play_anchor=args.eval_self_play_anchor,
        eval_cv_occluded=args.eval_cv_occluded,
        best_selection_metric=args.best_selection_metric,
        discount_mode=args.discount_mode,
        round_gamma=args.round_gamma,
        prep_gamma=args.prep_gamma,
        architecture=args.architecture,
        final_arbitration_top_k=args.final_arbitration_top_k,
        bc_critic_lr=args.bc_critic_lr,
        bc_critic_weight_decay=args.bc_critic_weight_decay,
        bc_critic_lr_schedule=args.bc_critic_lr_schedule,
        bc_critic_early_stop_patience=args.bc_critic_early_stop_patience,
    )


if __name__ == "__main__":
    main()
