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
import json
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

            self.shop_enc = _make_slot_enc(shop_slot_dim)
            self.shop_slot_proj = nn.Linear(slot_hidden, 16)

            self.bench_enc = _make_slot_enc(bench_slot_dim)
            self.bench_slot_proj = nn.Linear(slot_hidden, 12)

            self.board_enc = _make_slot_enc(board_slot_dim)
            self.board_slot_proj = nn.Linear(slot_hidden, 8)

            global_in = base_dim + max(0, tail_dim)
            global_layers: List[nn.Module] = [nn.Linear(global_in, 128)]
            if self.use_layer_norm:
                global_layers.append(nn.LayerNorm(128))
            global_layers.append(nn.ReLU())
            self.global_enc = nn.Sequential(*global_layers)

            fused_dim = (
                (slot_hidden * 2 + shop_slots * 16)
                + (slot_hidden * 2 + bench_size * 12)
                + (slot_hidden * 2 + max_board_slots * 8)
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

            shop_feat = _encode_slot_group(shop, self.shop_slots, self.shop_slot_dim, self.shop_enc, self.shop_slot_proj, 16)
            bench_feat = _encode_slot_group(bench, self.bench_size, self.bench_slot_dim, self.bench_enc, self.bench_slot_proj, 12)
            board_feat = _encode_slot_group(board, self.max_board_slots, self.board_slot_dim, self.board_enc, self.board_slot_proj, 8)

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


class ActorFreezeWarmupCallback(_SB3BaseCallback):
    """Freeze actor modules for the first `freeze_steps` of `model.learn()` so the critic calibrates on-policy.

    Freezes `pi_features_extractor`, `mlp_extractor.policy_net`, and `action_net` (`requires_grad=False`)
    so early PPO `value_loss` updates calibrate `mlp_extractor.value_net` + `value_net` (and any unshared
    `vf_features_extractor`) without catastrophic forgetting of the BC-pretrained actor, then cleanly restores
    original `requires_grad` flags once `freeze_steps` have elapsed or when training ends.
    """

    def __init__(self, freeze_steps: int = 0, verbose: int = 1) -> None:
        super().__init__(verbose=verbose)
        self.freeze_steps: int = max(0, int(freeze_steps))
        self._start_timesteps: int = 0
        self.is_frozen: bool = False
        self._saved_grad_flags: List[Tuple[Any, bool]] = []
        self.unfreeze_count: int = 0

    def _actor_modules(self) -> List[Any]:
        if self.model is None or getattr(self.model, "policy", None) is None:
            return []
        policy = self.model.policy
        mods: List[Any] = []
        for mod in (
            getattr(policy, "pi_features_extractor", None),
            getattr(getattr(policy, "mlp_extractor", None), "policy_net", None),
            getattr(policy, "action_net", None),
        ):
            if mod is not None:
                mods.append(mod)
        return mods

    def freeze(self) -> None:
        if self.is_frozen:
            return
        seen: set[int] = set()
        self._saved_grad_flags = []
        for mod in self._actor_modules():
            for p in mod.parameters():
                if id(p) not in seen:
                    seen.add(id(p))
                    self._saved_grad_flags.append((p, bool(p.requires_grad)))
                    p.requires_grad = False
        self.is_frozen = True
        if self.verbose:
            print(
                f"[train_ppo] ActorFreezeWarmupCallback: froze {len(self._saved_grad_flags)} actor tensors "
                f"for first {self.freeze_steps:,} steps (on-policy critic calibration)."
            )

    def unfreeze(self) -> None:
        if not self.is_frozen and not self._saved_grad_flags:
            return
        for p, orig_flag in self._saved_grad_flags:
            p.requires_grad = orig_flag
        restored = len(self._saved_grad_flags)
        self._saved_grad_flags = []
        was_frozen = self.is_frozen
        self.is_frozen = False
        if was_frozen:
            self.unfreeze_count += 1
            if self.verbose:
                print(
                    f"[train_ppo] ActorFreezeWarmupCallback: unfroze {restored} actor tensors "
                    f"@ {int(self.num_timesteps):,} steps."
                )

    def _on_training_start(self) -> None:
        self._start_timesteps = int(self.num_timesteps)
        if self.freeze_steps > 0:
            self.freeze()

    def _on_step(self) -> bool:
        if self.is_frozen and (int(self.num_timesteps) - self._start_timesteps) >= self.freeze_steps:
            self.unfreeze()
        return True

    def _on_training_end(self) -> None:
        self.unfreeze()


class AuxRewardAnnealCallback(_SB3BaseCallback):
    """Linearly anneal non-terminal auxiliary shaping weight (`aux_reward_scale`) across training steps."""

    def __init__(
        self,
        total_timesteps: int,
        start_scale: float = 1.0,
        end_scale: float = 1.0,
        update_every_steps: int = 4096,
        verbose: int = 1,
    ) -> None:
        super().__init__(verbose=verbose)
        self.total_timesteps = max(1, int(total_timesteps))
        self.start_scale = max(0.0, min(1.0, float(start_scale)))
        self.end_scale = max(0.0, min(1.0, float(end_scale)))
        self.update_every_steps = max(1, int(update_every_steps))
        self._start_timesteps = 0
        self._last_update_step = 0
        self.current_scale = self.start_scale

    def compute_scale(self, steps_elapsed: int) -> float:
        frac = max(0.0, min(1.0, float(steps_elapsed) / float(self.total_timesteps)))
        return self.start_scale + (self.end_scale - self.start_scale) * frac

    def _apply_scale(self, scale: float) -> None:
        self.current_scale = max(0.0, min(1.0, float(scale)))
        if self.training_env is not None and hasattr(self.training_env, "env_method"):
            try:
                self.training_env.env_method("set_aux_reward_scale", self.current_scale)
            except Exception:
                pass

    def _on_training_start(self) -> None:
        self._start_timesteps = int(self.num_timesteps)
        self._last_update_step = int(self.num_timesteps)
        self._apply_scale(self.start_scale)

    def _on_step(self) -> bool:
        if abs(self.end_scale - self.start_scale) < 1e-6:
            return True
        if (int(self.num_timesteps) - self._last_update_step) >= self.update_every_steps:
            self._last_update_step = int(self.num_timesteps)
            self._apply_scale(self.compute_scale(int(self.num_timesteps) - self._start_timesteps))
        return True


class AdaptiveCommanderCurriculumCallback(_SB3BaseCallback):
    """Up-weight bottom-quartile Commanders during training rollouts while keeping evaluation strictly uniform."""

    def __init__(
        self,
        commander_ids: Sequence[str],
        update_every_episodes: int = 60,
        max_weight: float = 2.0,
        verbose: int = 1,
    ) -> None:
        super().__init__(verbose=verbose)
        self.commander_ids = [str(c) for c in commander_ids]
        self.update_every_episodes = max(10, int(update_every_episodes))
        self.max_weight = max(1.0, float(max_weight))
        self.placement_sums: Dict[str, float] = {cid: 0.0 for cid in self.commander_ids}
        self.episode_counts: Dict[str, int] = {cid: 0 for cid in self.commander_ids}
        self.total_episodes = 0
        self.last_weights: Dict[str, float] = {cid: 1.0 for cid in self.commander_ids}

    def record_episode(self, commander_id: str, placement: int) -> None:
        if commander_id not in self.placement_sums:
            return
        self.placement_sums[commander_id] += float(max(1, min(8, int(placement))))
        self.episode_counts[commander_id] += 1
        self.total_episodes += 1

    def compute_weights(self) -> Dict[str, float]:
        observed = [
            (cid, self.placement_sums[cid] / self.episode_counts[cid])
            for cid in self.commander_ids
            if self.episode_counts.get(cid, 0) > 0
        ]
        if len(observed) < 4:
            return {cid: 1.0 for cid in self.commander_ids}
        observed.sort(key=lambda pair: pair[1], reverse=True)
        bottom_q = max(1, len(observed) // 4)
        worst_set = {cid for cid, _ in observed[:bottom_q]}
        weights = {cid: (self.max_weight if cid in worst_set else 1.0) for cid in self.commander_ids}
        self.last_weights = weights
        return weights

    def _on_step(self) -> bool:
        infos = self.locals.get("infos", []) if isinstance(self.locals, dict) else []
        dones = self.locals.get("dones", []) if isinstance(self.locals, dict) else []
        for idx, info in enumerate(infos):
            is_done = bool(dones[idx]) if idx < len(dones) else False
            if is_done and isinstance(info, dict):
                cid = str(info.get("commander_id", ""))
                pl = int(info.get("placement", 0))
                if cid and pl > 0:
                    self.record_episode(cid, pl)
        if self.total_episodes > 0 and (self.total_episodes % self.update_every_episodes) == 0:
            weights = self.compute_weights()
            if self.training_env is not None and hasattr(self.training_env, "env_method"):
                try:
                    self.training_env.env_method("set_commander_sampling_weights", weights)
                except Exception:
                    pass
        return True


def _extract_branch_features(policy: Any, obs_t: Any, branch: str = "pi") -> Any:
    """Extract features for a single policy branch ('pi' or 'vf') without tuple-return or UserWarning.

    In SB3 / `sb3-contrib`, `ActorCriticPolicy.extract_features(obs, features_extractor)` returns a
    `(pi_features, vf_features)` tuple and emits a `UserWarning` whenever `share_features_extractor=False`.
    Dispatching through `BaseModel.extract_features(policy, obs_t, extractor)` runs ONLY the requested
    branch's extractor, always returns a single Tensor for both shared and decoupled policies, and emits
    zero warnings. Falls back cleanly to `extractor(obs_t)` when `policy` is a lightweight mock or SB3 is absent.
    """
    if branch not in ("pi", "vf"):
        raise ValueError(f"Unsupported policy branch '{branch}'; expected 'pi' or 'vf'.")
    extractor = policy.pi_features_extractor if branch == "pi" else policy.vf_features_extractor
    try:
        from stable_baselines3.common.policies import BaseModel  # type: ignore

        if isinstance(policy, BaseModel):
            return BaseModel.extract_features(policy, obs_t, extractor)
    except ImportError:
        pass
    return extractor(obs_t)


def _export_policy_to_onnx(
    model: Any,
    obs_dim: int,
    onnx_path: Path,
    metadata_props: Optional[Dict[str, str]] = None,
) -> Optional[str]:
    """Export trained MaskablePPO actor logits network (including SlotSharedMCGGExtractor) to ONNX atomically.

    Deep-copies ONLY the 3 pure actor `nn.Module` submodules (`pi_features_extractor`,
    `mlp_extractor.policy_net`, `action_net`) on CPU inside `torch.no_grad()` so:
      1) mid-training callbacks never move a live CUDA policy off GPU,
      2) post-`learn()` non-leaf autograd tensors retained on `model.policy.action_dist.distribution`
         are never deep-copied (preventing `RuntimeError: Only Tensors created explicitly by the user...`),
      3) temp file + `os.replace` guarantees SubprocVecEnv workers never read a partial ONNX file,
      4) optional `metadata_props` (e.g. `project_version`, `git_commit`) are embedded into ONNX metadata.
    """
    try:
        import torch  # type: ignore
        import torch.nn as nn  # type: ignore
    except ImportError:
        return None

    class OnnxableActor(nn.Module):
        def __init__(self, feat_ext: nn.Module, pi_net: nn.Module, act_net: nn.Module) -> None:
            super().__init__()
            self.feat_ext = feat_ext
            self.pi_net = pi_net
            self.act_net = act_net

        def forward(self, obs: "torch.Tensor") -> "torch.Tensor":
            features = self.feat_ext(obs)
            latent_pi = self.pi_net(features)
            return self.act_net(latent_pi)

    with torch.no_grad():
        feat_ext = copy.deepcopy(model.policy.pi_features_extractor).eval().cpu()
        pi_net = copy.deepcopy(model.policy.mlp_extractor.policy_net).eval().cpu()
        act_net = copy.deepcopy(model.policy.action_net).eval().cpu()
        actor = OnnxableActor(feat_ext, pi_net, act_net).eval()
        dummy_obs = torch.zeros((1, obs_dim), dtype=torch.float32)
        export_kwargs: Dict[str, Any] = {
            "opset_version": 17,
            "input_names": ["obs"],
            "output_names": ["action_logits"],
            "dynamic_axes": {"obs": {0: "batch"}, "action_logits": {0: "batch"}},
        }
        if "dynamo" in inspect.signature(torch.onnx.export).parameters:
            export_kwargs["dynamo"] = False

        onnx_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = onnx_path.with_name(f"{onnx_path.name}.tmp.{os.getpid()}")
        try:
            torch.onnx.export(actor, dummy_obs, str(tmp_path), **export_kwargs)
            if metadata_props:
                try:
                    import onnx  # type: ignore

                    onnx_model = onnx.load(str(tmp_path))
                    existing = {p.key: p for p in onnx_model.metadata_props}
                    for mk, mv in metadata_props.items():
                        k_s, v_s = str(mk), str(mv)
                        if k_s in existing:
                            existing[k_s].value = v_s
                        else:
                            entry = onnx_model.metadata_props.add()
                            entry.key = k_s
                            entry.value = v_s
                    onnx.save(onnx_model, str(tmp_path))
                except Exception:
                    pass
            os.replace(str(tmp_path), str(onnx_path))
        except Exception:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            raise
    return str(onnx_path)


def _load_existing_best_state(
    ckpt_dir: Path,
    best_dir: Path,
    obs_n: int,
    action_n: int,
) -> Dict[str, Any]:
    """Load prior best checkpoint placement/reward from checkpoints/train_metrics.json if dimensions match."""
    default_state: Dict[str, Any] = {
        "best_avg_placement": float("inf"),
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

    return {
        "best_avg_placement": best_p_f,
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

        base_env = MCGGSimEnv(
            config=config,
            seed=seed,
            obs_noise_dropout_prob=obs_noise_dropout_prob,
            structured_obs_dropout=structured_obs_dropout,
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

                        def _maybe_reload_onnx() -> None:
                            try:
                                candidates: List[Path] = []
                                if onnx_cand.exists():
                                    candidates.append(onnx_cand)
                                if pool_dir_p is not None and pool_dir_p.exists() and pool_cap > 1:
                                    snaps = sorted(
                                        pool_dir_p.glob("self_play_snap_*.onnx"),
                                        key=lambda fp: fp.stat().st_mtime,
                                        reverse=True,
                                    )[: max(0, pool_cap - 1)]
                                    candidates.extend(snaps)
                                valid_sessions: List[Any] = []
                                for cand_p in candidates:
                                    c_key = str(cand_p)
                                    cur_mt = float(cand_p.stat().st_mtime)
                                    cached = sp_state["pool_cache"].get(c_key)
                                    if cached is None or cur_mt > cached[0]:
                                        new_s = _load_ort_session(cand_p)
                                        sp_state["pool_cache"][c_key] = (cur_mt, new_s)
                                    valid_sessions.append(sp_state["pool_cache"][c_key][1])
                                if valid_sessions:
                                    chosen_i = int(sp_rng.integers(0, len(valid_sessions)))
                                    sp_state["sess"] = valid_sessions[chosen_i]
                            except Exception:
                                pass

                        def _onnx_self_play_fn(obs_vec: List[float], mask: List[int]) -> int:
                            logits = sp_state["sess"].run(
                                ["action_logits"], {"obs": np.asarray([obs_vec], dtype=np.float32)}
                            )[0][0]
                            mask_b = np.asarray(mask, dtype=bool)
                            if not mask_b.any():
                                return 0
                            masked = np.where(mask_b, logits, -1e9)
                            shifted = masked - float(masked.max())
                            exps = np.where(mask_b, np.exp(np.clip(shifted, -50.0, 0.0)), 0.0)
                            probs = exps / float(exps.sum() or 1.0)
                            return int(sp_rng.choice(len(probs), p=probs))

                        base_env.lobby.bot_policy_fn = _onnx_self_play_fn
                        reload_hook = _maybe_reload_onnx
                        used_onnx = True
                except Exception:
                    used_onnx = False

            if not used_onnx:
                from sb3_contrib import MaskablePPO  # type: ignore

                sp_model = MaskablePPO.load(str(sp_path), device="cpu")

                def _self_play_policy_fn(obs_vec: List[float], mask: List[int]) -> int:
                    act, _ = sp_model.predict(
                        np.asarray(obs_vec, dtype=np.float32),
                        action_masks=np.asarray(mask, dtype=bool),
                        deterministic=False,
                    )
                    return int(act)

                base_env.lobby.bot_policy_fn = _self_play_policy_fn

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


def _evaluate_policy(
    model: Any,
    config: MCGGConfig,
    episodes: int = 50,
    base_seed: int = 5000,
    stratify_commanders: bool = True,
) -> Dict[str, Any]:
    import numpy as np  # type: ignore

    # Always evaluate cleanly (obs_noise=0.0, structured_obs_dropout=0.0) against exact spatial bot combat
    eval_cfg = copy.deepcopy(config)
    eval_cfg.raw.setdefault("lobby_bots", {})["fast_bot_vs_bot_combat"] = False
    env = MCGGSimEnv(config=eval_cfg, seed=base_seed, obs_noise_dropout_prob=0.0, structured_obs_dropout=0.0)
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
        reset_opts = {"commander_id": cmd_pool[ep % len(cmd_pool)]} if cmd_pool else None
        obs, info = env.reset(seed=base_seed + ep, options=reset_opts)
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
    except Exception:
        pass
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
            done = term or trunc
            steps += 1
        if not done:
            bc_cap_hits += 1

        rank = int(info.get("placement", 0)) or 8
        tot_placement_all += rank
        if max_rank > 0 and rank > max_rank:
            continue

        # Compute discounted Monte-Carlo returns G_t matching PPO gamma
        running_g = 0.0
        ep_returns = [0.0] * len(ep_rewards)
        for t in range(len(ep_rewards) - 1, -1, -1):
            running_g = ep_rewards[t] + float(gamma) * running_g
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
    obs_noise: float = 0.0,
    seed: int = 42,
    eval_episodes: int = 30,
    gamma: float = 0.99,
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
            obs_parts.append(rp["obs"])
            mask_parts.append(rp["masks"])
            act_parts.append(rp["actions"])
            ret_parts.append(rp["returns"])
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
    actor_modules = (
        model.policy.pi_features_extractor,
        model.policy.mlp_extractor.policy_net,
        model.policy.action_net,
    )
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
                feats = _extract_branch_features(model.policy, ob, branch="pi")
                l_pi = model.policy.mlp_extractor.forward_actor(feats)
                ml = model.policy.action_net(l_pi).masked_fill(~mb, -1e8)
                l_val = F.cross_entropy(ml, ab)
                loss_sum += float(l_val.item()) * int(ab.shape[0])
                pr = ml.argmax(dim=-1)
                corr += int((pr == ab).sum().item())
                preds_chunks.append(pr.cpu().numpy())
        return loss_sum / sub_n, corr / sub_n, np.concatenate(preds_chunks, axis=0)

    best_val_loss: Optional[float] = None
    best_val_acc: Optional[float] = None
    best_val_epoch: Optional[int] = None
    best_actor_snapshot: Optional[Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]] = None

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

            features = _extract_branch_features(model.policy, obs_b, branch="pi")
            latent_pi = model.policy.mlp_extractor.forward_actor(features)
            logits = model.policy.action_net(latent_pi)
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
                best_actor_snapshot = (
                    {k: v.detach().cpu().clone() for k, v in model.policy.pi_features_extractor.state_dict().items()},
                    {k: v.detach().cpu().clone() for k, v in model.policy.mlp_extractor.policy_net.state_dict().items()},
                    {k: v.detach().cpu().clone() for k, v in model.policy.action_net.state_dict().items()},
                )

        if verbose:
            print(
                f"[train_ppo] BC Epoch {ep}/{n_actor_epochs} (lr={cur_lr:.2e}): "
                f"train_loss={final_loss:.4f}, train_acc={final_acc * 100:.2f}%{val_msg}"
            )

    model.policy.zero_grad(set_to_none=True)

    # Restore best-val actor weights before computing final diagnostics and before critic warm-up
    if best_actor_snapshot is not None:
        model.policy.pi_features_extractor.load_state_dict(
            {k: v.to(device) for k, v in best_actor_snapshot[0].items()}
        )
        model.policy.mlp_extractor.policy_net.load_state_dict(
            {k: v.to(device) for k, v in best_actor_snapshot[1].items()}
        )
        model.policy.action_net.load_state_dict(
            {k: v.to(device) for k, v in best_actor_snapshot[2].items()}
        )
        if verbose:
            print(
                f"[train_ppo] Restored best-val BC actor from epoch {best_val_epoch} "
                f"(val_loss={best_val_loss:.4f}, val_acc={(best_val_acc or 0.0) * 100:.2f}%)."
            )

    # Compute per-category BC accuracy diagnostics on train and val splits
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

    # When critic uses a decoupled feature extractor, initialize it from the BC-trained actor extractor
    # so critic warm-up starts from rich slot representations instead of random weights.
    extractors_shared = model.policy.vf_features_extractor is model.policy.pi_features_extractor
    if not extractors_shared:
        model.policy.vf_features_extractor.load_state_dict(
            copy.deepcopy(model.policy.pi_features_extractor.state_dict())
        )
        if verbose:
            print("[train_ppo] Initialized decoupled vf_features_extractor from BC-pretrained pi_features_extractor.")

    # Pretrain Critic (value_net) against discounted returns.
    # Freeze pi_features_extractor always; if vf_features_extractor is decoupled, allow it to adapt cleanly!
    critic_init_mse: Optional[float] = None
    critic_final_mse: Optional[float] = None
    critic_init_ev: Optional[float] = None
    critic_final_ev: Optional[float] = None
    if int(bc_critic_epochs) > 0:
        ret_var = float(np.var(ret_arr))

        def _eval_critic_metrics() -> Tuple[float, float]:
            sq_err_sum = 0.0
            with torch.no_grad():
                for st in range(0, n_samples, bs):
                    ob = torch.as_tensor(obs_arr[st : st + bs], dtype=torch.float32, device=device)
                    rb = torch.as_tensor(ret_arr[st : st + bs], dtype=torch.float32, device=device)
                    vf_feat = _extract_branch_features(model.policy, ob, branch="vf")
                    lat_vf = model.policy.mlp_extractor.forward_critic(vf_feat)
                    vals = model.policy.value_net(lat_vf).squeeze(-1)
                    sq_err_sum += float(((vals - rb) ** 2).sum().item())
            mse = sq_err_sum / n_samples
            ev = (1.0 - mse / ret_var) if ret_var > 1e-8 else 0.0
            return mse, ev

        model.policy.set_training_mode(False)
        critic_init_mse, critic_init_ev = _eval_critic_metrics()

        saved_grad_flags: List[Tuple[Any, bool]] = []
        try:
            # Always freeze pi_features_extractor (which also freezes vf_features_extractor if shared)
            for p in model.policy.pi_features_extractor.parameters():
                saved_grad_flags.append((p, bool(p.requires_grad)))
                p.requires_grad = False

            critic_mods: List[Any] = [model.policy.mlp_extractor.value_net, model.policy.value_net]
            if not extractors_shared:
                critic_mods.insert(0, model.policy.vf_features_extractor)

            critic_params: List[Any] = []
            c_seen: set[int] = set()
            for mod in critic_mods:
                for p in mod.parameters():
                    if p.requires_grad and id(p) not in c_seen:
                        critic_params.append(p)
                        c_seen.add(id(p))

            critic_opt = torch.optim.Adam(critic_params, lr=float(bc_lr))
            model.policy.set_training_mode(True)
            for _ in range(1, int(bc_critic_epochs) + 1):
                perm = rng.permutation(n_samples)
                for start in range(0, n_samples, bs):
                    idx = perm[start : start + bs]
                    obs_b = torch.as_tensor(obs_arr[idx], dtype=torch.float32, device=device)
                    ret_b = torch.as_tensor(ret_arr[idx], dtype=torch.float32, device=device)

                    if extractors_shared:
                        with torch.no_grad():
                            vf_feat = _extract_branch_features(model.policy, obs_b, branch="vf")
                    else:
                        vf_feat = _extract_branch_features(model.policy, obs_b, branch="vf")
                    lat_vf = model.policy.mlp_extractor.forward_critic(vf_feat)
                    vals = model.policy.value_net(lat_vf).squeeze(-1)
                    c_loss = F.smooth_l1_loss(vals, ret_b)

                    critic_opt.zero_grad(set_to_none=True)
                    c_loss.backward()
                    torch.nn.utils.clip_grad_norm_(critic_params, max_norm=1.0)
                    critic_opt.step()

            model.policy.set_training_mode(False)
            critic_final_mse, critic_final_ev = _eval_critic_metrics()
            if verbose:
                mode_lbl = "frozen shared extractor" if extractors_shared else "decoupled vf_extractor"
                print(
                    f"[train_ppo] BC Critic Warm-Up ({bc_critic_epochs} epochs, {mode_lbl}): "
                    f"mse {critic_init_mse:.4f} -> {critic_final_mse:.4f}, "
                    f"explained_var {critic_init_ev:.3f} -> {critic_final_ev:.3f}"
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
    model = MaskablePPO.load(str(ckpt_path), device=resolved_device)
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

    onnx_path = ckpt_dir / "ppo_mcgg.onnx"
    exported_onnx = _export_policy_to_onnx(model, sample_env.obs_n, onnx_path, metadata_props=onnx_meta)
    eval_stats = _evaluate_policy(model, config, episodes=max(1, eval_episodes), base_seed=5000, stratify_commanders=True)
    baseline_stats = _evaluate_baselines(config, episodes=max(1, eval_episodes), base_seed=5000, stratify_commanders=True)

    prior_best = _load_existing_best_state(ckpt_dir, best_dir, sample_env.obs_n, sample_env.action_n)
    best_p = float(prior_best["best_avg_placement"])
    best_r = float(prior_best["best_avg_reward"])
    best_model_path = prior_best["best_model_path"]
    best_onnx_path = prior_best["best_onnx_path"]

    b_zip = best_dir / "ppo_mcgg_best.zip"
    b_onnx = best_dir / "ppo_mcgg_best.onnx"

    if best_p == float("inf") and b_zip.exists() and b_zip.resolve() != ckpt_path.resolve():
        try:
            existing_best_model = MaskablePPO.load(str(b_zip), device=resolved_device)
            obs_ok = getattr(existing_best_model.observation_space, "shape", None) == (sample_env.obs_n,)
            act_ok = getattr(existing_best_model.action_space, "n", None) == sample_env.action_n
            if obs_ok and act_ok:
                print(f"[train_ppo] Evaluating existing best checkpoint to preserve best/: {b_zip}")
                b_eval = _evaluate_policy(existing_best_model, config, episodes=max(1, eval_episodes), base_seed=5000)
                best_p = float(b_eval["avg_placement"])
                best_r = float(b_eval["avg_reward"])
                best_model_path = str(b_zip)
                best_onnx_path = (
                    str(b_onnx)
                    if b_onnx.exists()
                    else _export_policy_to_onnx(existing_best_model, sample_env.obs_n, b_onnx)
                )
        except Exception:
            pass

    final_p = float(eval_stats["avg_placement"])
    final_r = float(eval_stats["avg_reward"])
    best_missing = (not b_zip.exists()) or (not b_onnx.exists()) or (best_model_path is None)
    is_better = (final_p < best_p) or (abs(final_p - best_p) < 1e-6 and final_r > best_r)

    if best_missing or is_better:
        if b_zip.resolve() != ckpt_path.resolve():
            model.save(str(b_zip))
        best_model_path = str(b_zip)
        best_onnx_path = _export_policy_to_onnx(model, sample_env.obs_n, b_onnx, metadata_props=onnx_meta)
        best_p = final_p
        best_r = final_r

    metrics: Dict[str, Any] = {
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "project_version": project_version,
        "git_commit": git_commit,
        "obs_schema_version": config.obs_schema_version,
        "eval_only": True,
        "evaluated_checkpoint": str(ckpt_path),
        "algorithm": "MaskablePPO",
        "feature_extractor": "SlotSharedMCGGExtractor",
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
        "worst_commander_avg_place": eval_stats.get("worst_commander_avg_place"),
        "worst_commander_noise_floor": eval_stats.get("worst_commander_noise_floor"),
        "per_commander_avg_placement": eval_stats.get("per_commander_avg_placement"),
        "per_commander_n": eval_stats.get("per_commander_n"),
        "per_commander_se": eval_stats.get("per_commander_se"),
        "post_train_eval_50_episodes": eval_stats,
        "baseline_comparison_50_episodes": baseline_stats,
    }
    with (ckpt_dir / "train_metrics.json").open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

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
    onnx_meta = {
        "project_version": project_version,
        "git_commit": git_commit,
        "obs_schema_version": config.obs_schema_version,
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

    # Seed iterative Self-Play opponent ONNX file when Self-Play + refresh is enabled and passes gate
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
                tmp_sp_model = MaskablePPO.load(str(src_sp), device="cpu")
                _export_policy_to_onnx(tmp_sp_model, obs_dim, sp_opponent_path, metadata_props=onnx_meta)
                effective_sp_model = str(sp_opponent_path)

    env_fns = [
        _make_masked_env(
            train_config,
            seed + i,
            monitor_file=str(log_dir / f"monitor_{i}.csv"),
            self_play_model_path=effective_sp_model,
            self_play_ratio=effective_sp_ratio,
            obs_noise_dropout_prob=obs_noise,
            structured_obs_dropout=structured_obs_dropout,
            aux_reward_scale=1.0,
            self_play_pool_dir=(str(sp_pool_dir) if int(self_play_pool_size) > 1 else None),
            self_play_pool_size=int(self_play_pool_size),
        )
        for i in range(max(1, n_envs))
    ]
    use_subproc = (vec_env_type == "subproc") or (vec_env_type == "auto" and n_envs > 1)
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
            self.best_avg_reward: float = float(init.get("best_avg_reward", float("-inf")))
            self.best_model_path: Optional[str] = init.get("best_model_path")
            self.best_onnx_path: Optional[str] = init.get("best_onnx_path")
            self.eval_history: List[Dict[str, Any]] = []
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
                    self.eval_history.append(ev)
                    avg_p = float(ev["avg_placement"])
                    avg_r = float(ev["avg_reward"])
                    is_better = (avg_p < self.best_avg_placement) or (
                        abs(avg_p - self.best_avg_placement) < 1e-6 and avg_r > self.best_avg_reward
                    )
                    if is_better:
                        self.best_avg_placement = avg_p
                        self.best_avg_reward = avg_r
                        b_zip = best_dir / "ppo_mcgg_best.zip"
                        b_onnx = best_dir / "ppo_mcgg_best.onnx"
                        self.model.save(str(b_zip))
                        self.best_model_path = str(b_zip)
                        self.best_onnx_path = _export_policy_to_onnx(self.model, obs_dim, b_onnx, metadata_props=onnx_meta)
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

            if (
                sp_opponent_path is not None
                and self_play_refresh_freq > 0
                and (self.num_timesteps - self._last_refresh_step) >= self_play_refresh_freq
            ):
                self._last_refresh_step = int(self.num_timesteps)
                _export_policy_to_onnx(self.model, obs_dim, sp_opponent_path, metadata_props=onnx_meta)
                if int(self_play_pool_size) > 1:
                    snap_p = sp_pool_dir / f"self_play_snap_{int(self.num_timesteps)}.onnx"
                    shutil.copy2(str(sp_opponent_path), str(snap_p))
                    all_snaps = sorted(
                        sp_pool_dir.glob("self_play_snap_*.onnx"),
                        key=lambda fp: fp.stat().st_mtime,
                        reverse=True,
                    )
                    for stale in all_snaps[max(1, int(self_play_pool_size) - 1) :]:
                        stale.unlink(missing_ok=True)
                self.refresh_count += 1
                print(
                    f"[train_ppo] Iterative Self-Play opponent refreshed (#{self.refresh_count}) "
                    f"@ {self.num_timesteps:,} steps -> {sp_opponent_path} (pool_size={int(self_play_pool_size)})"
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
            model = MaskablePPO.load(str(latest_ckpt), env=vec_env, device=device, custom_objects=custom_objects)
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
    cb_list: List[Any] = [checkpoint_callback]
    if actor_freeze_cb.freeze_steps > 0:
        cb_list.append(actor_freeze_cb)
    if abs(float(aux_reward_scale_end) - 1.0) > 1e-6:
        cb_list.append(
            AuxRewardAnnealCallback(
                total_timesteps=total_timesteps,
                start_scale=1.0,
                end_scale=float(aux_reward_scale_end),
            )
        )
    if commander_sampling == "adaptive" and config.feature_flags.use_commanders:
        cmd_ids_all = [str(c["id"]) for c in config.raw.get("commander_archetypes", [])]
        cb_list.append(AdaptiveCommanderCurriculumCallback(commander_ids=cmd_ids_all))
    cb_list.append(eval_refresh_cb)
    combined_callbacks = CallbackList(cb_list)

    fresh_freeze_frac = (
        min(0.9, float(actor_freeze_cb.freeze_steps) / float(max(1, total_timesteps)))
        if (resumed_from is None and actor_freeze_cb.freeze_steps > 0)
        else 0.0
    )

    if model is None:
        extractor_kwargs = {
            "features_dim": 256,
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
            "slot_hidden": 64,
            "use_layer_norm": True,
            "mask_empty_slots": True,
        }
        policy_kwargs: Dict[str, Any] = {
            "features_extractor_class": SlotSharedMCGGExtractor,
            "features_extractor_kwargs": extractor_kwargs,
            "share_features_extractor": bool(share_features_extractor),
            "net_arch": {"pi": [256, 128], "vf": [256, 128]},
            "activation_fn": nn.ReLU,
        }
        model = MaskablePPO(
            policy="MlpPolicy",
            env=vec_env,
            learning_rate=_build_lr_schedule(float(learning_rate), lr_schedule, freeze_frac=fresh_freeze_frac),
            n_steps=resolved_n_steps,
            batch_size=resolved_batch_size,
            n_epochs=resolved_n_epochs,
            gamma=0.99,
            clip_range=float(clip_range),
            ent_coef=ent_coef,
            target_kl=target_kl,
            policy_kwargs=policy_kwargs,
            device=device,
            seed=seed,
            verbose=1,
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
                obs_noise=0.0,
                seed=seed,
                eval_episodes=eval_episodes,
                gamma=0.99,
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
                    eval_refresh_cb.best_onnx_path = _export_policy_to_onnx(model, obs_dim, b_onnx, metadata_props=onnx_meta)
                    eval_refresh_cb.best_avg_placement = bc_p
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
        f"[train_ppo] device={model.device}, extractor=SlotSharedMCGGExtractor(ln=True,mask_empty=True,share={share_features_extractor}), "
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
    exported_onnx = _export_policy_to_onnx(model, sample_env.obs_n, onnx_path, metadata_props=onnx_meta)
    default_final_n = max(1, 3 * len(resolve_commander_pool(config))) if config.feature_flags.use_commanders else 111
    final_n = max(1, int(final_eval_episodes)) if final_eval_episodes is not None else default_final_n
    eval_stats = _evaluate_policy(model, config, episodes=final_n, base_seed=5000, stratify_commanders=True)
    baseline_stats, final_baseline_cache_hit = _get_or_compute_baseline_eval(
        config=config, ckpt_dir=ckpt_dir, episodes=final_n, base_seed=5000, stratify_commanders=True
    )

    # Same-seed commander-stratified final arbitration for best/ (apples-to-apples on base_seed=5000)
    b_zip = best_dir / "ppo_mcgg_best.zip"
    b_onnx = best_dir / "ppo_mcgg_best.onnx"
    prior_best_eval_50: Optional[Dict[str, Any]] = None
    if b_zip.exists() and eval_refresh_cb.best_model_path is not None:
        try:
            prior_best_model = MaskablePPO.load(str(b_zip), device=device)
            prior_best_eval_50 = _evaluate_policy(
                prior_best_model, config, episodes=final_n, base_seed=5000, stratify_commanders=True
            )
            print(
                f"[train_ppo] Final {final_n}-ep arbitration (seed=5000, stratified): "
                f"final avg_place={eval_stats['avg_placement']:.3f} (rew={eval_stats['avg_reward']:.3f}) vs "
                f"prior best avg_place={prior_best_eval_50['avg_placement']:.3f} (rew={prior_best_eval_50['avg_reward']:.3f})"
            )
        except Exception as exc:
            print(f"[train_ppo] Warning: failed to re-evaluate prior best checkpoint ({exc}); using final model.")
            prior_best_eval_50 = None

    if _arbitrate_final_best(eval_stats, prior_best_eval_50):
        model.save(str(b_zip))
        eval_refresh_cb.best_model_path = str(b_zip)
        eval_refresh_cb.best_onnx_path = _export_policy_to_onnx(model, sample_env.obs_n, b_onnx, metadata_props=onnx_meta)
        best_eval_50 = dict(eval_stats)
    else:
        assert prior_best_eval_50 is not None
        if not b_onnx.exists():
            prior_best_model_onnx = MaskablePPO.load(str(b_zip), device=device)
            eval_refresh_cb.best_onnx_path = _export_policy_to_onnx(
                prior_best_model_onnx, sample_env.obs_n, b_onnx, metadata_props=onnx_meta
            )
        eval_refresh_cb.best_model_path = str(b_zip)
        best_eval_50 = dict(prior_best_eval_50)

    eval_refresh_cb.best_avg_placement = float(best_eval_50["avg_placement"])
    eval_refresh_cb.best_avg_reward = float(best_eval_50["avg_reward"])

    metrics: Dict[str, Any] = {
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "project_version": project_version,
        "git_commit": git_commit,
        "algorithm": "MaskablePPO",
        "feature_extractor": "SlotSharedMCGGExtractor",
        "action_masking_enabled": True,
        "obs_noise_dropout_prob": obs_noise,
        "structured_obs_dropout": structured_obs_dropout,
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
    parser.add_argument("--obs-schema-version", type=str, default=None, choices=list(SUPPORTED_OBS_SCHEMAS), help="Observation schema version ('2.6.3' keeps obs_n=1712 frozen; '3.0.0' enables 37 commanders + Go Go Card offer & Emblem features).")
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
    parser.add_argument("--final-eval-episodes", type=int, default=None, help="Number of commander-stratified episodes for final post-train eval & best/ arbitration (default auto: 111 for v3.0.0 [3x37], 63 for v2.6.3 [3x21]).")
    parser.add_argument("--bc-episodes", type=int, default=0, help="Optional Behavior Cloning warm-start teacher episodes on fresh runs (0 to disable; recommended 600).")
    parser.add_argument("--bc-epochs", type=int, default=25, help="Behavior Cloning actor pretraining epochs with AdamW + cosine LR schedule (default 25).")
    parser.add_argument("--bc-critic-epochs", type=int, default=12, help="Behavior Cloning critic warm-up epochs (default 12; 0 to disable).")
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
    return parser


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()

    root = resolve_project_root(args.project_root)
    if args.eval_only:
        evaluate_checkpoint(
            root,
            checkpoint=args.checkpoint,
            seed=args.seed,
            device=args.device,
            eval_episodes=50,
            auto_unassign=args.auto_unassign,
            obs_schema_version=args.obs_schema_version,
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
    )


if __name__ == "__main__":
    main()
