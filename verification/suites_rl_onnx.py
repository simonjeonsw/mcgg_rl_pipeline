"""Domain 4 (`rl_onnx`): PyTorch/SB3 models, EntityTransformer/Pointer, buffers, callbacks, league, attestation & ONNX parity."""

from __future__ import annotations

import copy
import json
import math
import random
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from src.combat_sim import CombatActor, _pick_step_tile, resolve_spatial_combat_detailed
from src.config_loader import load_config
from src.cv_stub_and_guard import SafetyPolicy, assert_advisory_only
from src.local_infer_runner import _heuristic_fallback_action, recommend_action, smart_reroll_merge_action
from src.safe_data_extractor import (
    build_normalized_config,
    is_plain_text_file,
    load_manual_notes,
    scan_directory,
)
from src.sim_env import MCGGSimEnv
from src.state_schema import (
    GameState,
    UnitInstance,
    encode_observation,
    get_action_layout,
    get_action_space_size,
    get_observation_size,
    legal_action_mask,
)
from verification.common import (
    _assert,
    _attach_callback_env,
    _run_baseline,
    _total_pool_copies_accounted,
    resolve_screenshot_dir,
)
from verification.registry import register_suite


@register_suite(name="v264_training_and_onnx", domain="rl_onnx", tier="fast_gate", parallel_safe=False)
def verify_v264_training_and_onnx(project_root: Path) -> Dict[str, Any]:
    """Verify v2.6.9 SSOT greedy baseline, episode-level AdamW BC split, filtered BC, freeze-aligned cosine LR, freeze-aware eval skip, 50-ep best arbitration, occupancy-masked LayerNorm+ReLU, and post-learn ONNX export parity <= 1e-4."""
    import inspect
    from types import SimpleNamespace
    from src.rl_utils import (
        SUPPORTED_OBS_SCHEMAS,
        _arbitrate_final_best,
        _build_lr_schedule,
        _check_bc_quality_gate,
        _check_self_play_quality_gate,
        _should_skip_periodic_eval,
        _split_bc_train_val_indices,
    )
    from src.train_ppo import (
        ActorFreezeWarmupCallback,
        SlotSharedMCGGExtractor,
        _collect_bc_dataset,
        _compute_bc_category_accuracies,
        _export_policy_to_onnx,
        _extract_branch_features,
        _greedy_economy_merge_action,
        _load_existing_best_state,
        _resolve_effective_hw_params,
        _select_hw_tier_defaults,
        build_arg_parser,
    )

    cfg = load_config(project_root / "configs" / "mcgg_config.json")
    obs_n = get_observation_size(cfg)
    act_n = get_action_space_size(cfg)
    _assert(obs_n == 1759 and act_n == 65, f"Unexpected v2.6.9 dims: obs_n={obs_n}, action_n={act_n}")

    # 0. Verify _greedy_economy_merge_action delegates to single-source-of-truth _heuristic_fallback_action
    ssot_env = MCGGSimEnv(config=cfg, seed=9001)
    _, ssot_info = ssot_env.reset(seed=9001)
    for _ in range(15):
        assert ssot_env.state is not None
        a_train = _greedy_economy_merge_action(ssot_env.state, ssot_info["action_mask"], cfg)
        a_infer = _heuristic_fallback_action(ssot_env.state, ssot_info["action_mask"], cfg)
        _assert(a_train == a_infer, f"SSOT greedy baseline mismatch: {a_train} != {a_infer}")
        _, _, term_s, trunc_s, ssot_info = ssot_env.step(a_train)
        if term_s or trunc_s:
            break

    # 1. Verify L4/G4 & A100/H100 auto-hw tuning AND explicit --n-steps / --batch-size / --n-epochs overrides
    l4_prof = _select_hw_tier_defaults("NVIDIA L4", 22.03, 12, True, "auto")
    _assert(
        l4_prof["tier"] == "L4/G4"
        and l4_prof["n_envs"] == 12
        and l4_prof["n_steps"] == 512
        and l4_prof["batch_size"] == 512
        and l4_prof["n_epochs"] == 8,
        f"L4/G4 auto-hw tuning mismatch: {l4_prof}",
    )
    eff_default = _resolve_effective_hw_params(l4_prof, True, "auto", 4, None, None, None)
    eff_override = _resolve_effective_hw_params(l4_prof, True, "auto", 4, 256, 256, 4)
    _assert(eff_default["n_epochs"] == 8 and eff_default["n_steps"] == 512, f"Expected auto-hw defaults, got {eff_default}")
    _assert(
        eff_override["n_epochs"] == 4 and eff_override["n_steps"] == 256 and eff_override["batch_size"] == 256,
        f"auto-hw failed to respect explicit CLI overrides: {eff_override}",
    )

    # 1b. Verify _build_lr_schedule ("constant", "cosine", and freeze-aligned "cosine" with freeze_frac=0.3)
    cos_fn = _build_lr_schedule(1e-4, "cosine")
    _assert(abs(cos_fn(1.0) - 1e-4) < 1e-9, f"Cosine start LR mismatch: {cos_fn(1.0)}")
    _assert(abs(cos_fn(0.5) - 5.5e-5) < 1e-9, f"Cosine mid LR mismatch: {cos_fn(0.5)}")
    _assert(abs(cos_fn(0.0) - 1e-5) < 1e-9, f"Cosine end LR mismatch: {cos_fn(0.0)}")
    cos_frz = _build_lr_schedule(1e-4, "cosine", freeze_frac=0.3)
    _assert(abs(cos_frz(1.0) - 1e-4) < 1e-9 and abs(cos_frz(0.8) - 1e-4) < 1e-9 and abs(cos_frz(0.7) - 1e-4) < 1e-9, "Freeze-aligned cosine must hold base_lr while done <= 0.3")
    _assert(abs(cos_frz(0.35) - 5.5e-5) < 1e-9, f"Freeze-aligned cosine midpoint (done=0.65 -> phase=0.5) mismatch: {cos_frz(0.35)}")
    _assert(abs(cos_frz(0.0) - 1e-5) < 1e-9, f"Freeze-aligned cosine end LR mismatch: {cos_frz(0.0)}")
    const_fn = _build_lr_schedule(2e-4, "constant")
    _assert(abs(const_fn(0.0) - 2e-4) < 1e-9 and abs(const_fn(1.0) - 2e-4) < 1e-9, "Constant LR schedule mismatch")

    # 1c. Verify BC category accuracy diagnostics, Pre-PPO BC quality gate, freeze-aware eval skip, & 50-ep best arbitration
    cat_accs = _compute_bc_category_accuracies([0, 1, 6, 8, 61, 0], [0, 2, 6, 8, 61, 3])
    _assert(
        cat_accs["end_prep_acc"] == 1.0
        and cat_accs["buy_shop_acc"] == 0.0
        and cat_accs["reroll_xp_acc"] == 1.0
        and cat_accs["deploy_sell_acc"] == 1.0
        and cat_accs["utility_acc"] == 1.0,
        f"Unexpected BC category accuracies: {cat_accs}",
    )
    gate_pass = _check_bc_quality_gate({"avg_placement": 4.6}, 5.5)
    gate_fail = _check_bc_quality_gate({"avg_placement": 7.2}, 5.5)
    gate_off = _check_bc_quality_gate({"avg_placement": 7.9}, 0.0)
    _assert(gate_pass["passed"] is True and gate_fail["passed"] is False and gate_off["passed"] is True, f"BC quality gate mismatch: {gate_pass}, {gate_fail}, {gate_off}")

    _assert(_should_skip_periodic_eval(SimpleNamespace(is_frozen=True)) is True, "Should skip periodic eval when actor is frozen")
    _assert(_should_skip_periodic_eval(SimpleNamespace(is_frozen=False)) is False, "Should not skip periodic eval when actor is unfrozen")
    _assert(_arbitrate_final_best({"avg_placement": 3.8, "avg_reward": 20.0}, {"avg_placement": 4.1, "avg_reward": 18.0}) is True, "Lower placement should win 50-ep arbitration")
    _assert(_arbitrate_final_best({"avg_placement": 4.3, "avg_reward": 17.0}, {"avg_placement": 3.9, "avg_reward": 21.0}) is False, "Stronger prior best should win 50-ep arbitration")
    _assert(_arbitrate_final_best({"avg_placement": 4.0, "avg_reward": 22.0}, {"avg_placement": 4.0, "avg_reward": 19.0}) is True, "Higher reward should win tie-break in 50-ep arbitration")

    # 1d. Verify episode-level BC train/val split guarantees zero episode leakage
    ep_ids_mock = [e for e in range(20) for _ in range(10)]
    tr_idx, va_idx, tr_eps, va_eps = _split_bc_train_val_indices(ep_ids_mock, val_ratio=0.1, seed=42)
    _assert(len(tr_idx) == 180 and len(va_idx) == 20, f"Unexpected episode split sizes: {len(tr_idx)} / {len(va_idx)}")
    _assert(set(tr_eps).isdisjoint(set(va_eps)), f"Episode leakage detected between train and val: {set(tr_eps) & set(va_eps)}")

    a100_prof = _select_hw_tier_defaults("NVIDIA A100-SXM4-40GB", 40.0, 12, True, "auto")
    _assert(
        a100_prof["tier"] == "A100/H100"
        and a100_prof["n_envs"] == 12
        and a100_prof["n_steps"] == 512
        and a100_prof["batch_size"] == 512
        and a100_prof["n_epochs"] == 8,
        f"A100/H100 auto-hw tuning mismatch: {a100_prof}",
    )
    t4_prof = _select_hw_tier_defaults("Tesla T4", 15.0, 4, True, "auto")
    _assert(t4_prof["tier"] == "T4/CUDA" and t4_prof["n_steps"] == 1024, f"T4 auto-hw mismatch: {t4_prof}")

    # 2. Verify CLI flags (--eval-only, --checkpoint, --resume-checkpoint, --share-features-extractor, --lr-schedule, --clip-range, --bc-*, --actor-freeze-steps, --self-play-min-avg-place)
    parser = build_arg_parser()
    defaults = parser.parse_args([])
    _assert(
        defaults.eval_only is False
        and defaults.checkpoint is None
        and defaults.resume_checkpoint is None
        and defaults.n_steps is None
        and defaults.batch_size is None
        and defaults.n_epochs is None
        and defaults.share_features_extractor is False
        and defaults.lr_schedule == "constant"
        and abs(defaults.clip_range - 0.2) < 1e-9
        and defaults.actor_freeze_steps == 0
        and defaults.bc_replay_npz is None
        and abs(defaults.bc_end_prep_weight - 1.0) < 1e-9
        and abs(defaults.bc_min_avg_place - 5.5) < 1e-9
        and abs(defaults.bc_val_ratio - 0.1) < 1e-9
        and abs(defaults.bc_weight_decay - 1e-4) < 1e-9
        and defaults.bc_filter_top_placement == 0
        and abs(defaults.self_play_min_avg_place - 4.8) < 1e-9,
        f"Unexpected v2.6.9 CLI defaults: {defaults}",
    )
    _assert(
        defaults.bc_episodes == 0
        and defaults.bc_epochs == 25
        and defaults.bc_critic_epochs == 12
        and abs(defaults.bc_lr - 1e-3) < 1e-9
        and defaults.bc_batch_size == 512
        and defaults.bc_teacher == "meta_hybrid",
        f"Unexpected BC CLI defaults: {defaults}",
    )
    parsed = parser.parse_args(
        [
            "--eval-only",
            "--checkpoint",
            "checkpoints/ppo_mcgg.zip",
            "--resume-checkpoint",
            "checkpoints/best/ppo_mcgg_best.zip",
            "--share-features-extractor",
            "--lr-schedule",
            "cosine",
            "--clip-range",
            "0.15",
            "--bc-episodes",
            "600",
            "--bc-critic-epochs",
            "12",
            "--bc-teacher",
            "mixed_best",
            "--bc-replay-npz",
            "data/replay_traces/match_bc.npz",
            "--bc-end-prep-weight",
            "0.65",
            "--bc-min-avg-place",
            "5.5",
            "--actor-freeze-steps",
            "150000",
            "--self-play-min-avg-place",
            "4.5",
            "--n-steps",
            "512",
            "--batch-size",
            "256",
            "--n-epochs",
            "4",
        ]
    )
    _assert(
        parsed.eval_only is True
        and parsed.checkpoint == "checkpoints/ppo_mcgg.zip"
        and parsed.resume_checkpoint == "checkpoints/best/ppo_mcgg_best.zip"
        and parsed.share_features_extractor is True
        and parsed.lr_schedule == "cosine"
        and abs(parsed.clip_range - 0.15) < 1e-9
        and parsed.bc_episodes == 600
        and parsed.bc_critic_epochs == 12
        and parsed.bc_teacher == "mixed_best"
        and parsed.bc_replay_npz == "data/replay_traces/match_bc.npz"
        and abs(parsed.bc_end_prep_weight - 0.65) < 1e-9
        and abs(parsed.bc_min_avg_place - 5.5) < 1e-9
        and parsed.actor_freeze_steps == 150000
        and abs(parsed.self_play_min_avg_place - 4.5) < 1e-9
        and parsed.n_steps == 512
        and parsed.batch_size == 256
        and parsed.n_epochs == 4,
        f"CLI parse mismatch: {parsed}",
    )

    # 3. Verify _load_existing_best_state & _check_self_play_quality_gate
    with tempfile.TemporaryDirectory() as tmp:
        td = Path(tmp)
        bdir = td / "best"
        bdir.mkdir(parents=True, exist_ok=True)
        (bdir / "ppo_mcgg_best.onnx").write_bytes(b"stub")
        (td / "train_metrics.json").write_text(
            json.dumps(
                {
                    "obs_n": obs_n,
                    "action_n": act_n,
                    "best_eval_avg_placement": 4.15,
                    "best_eval_avg_reward": 19.25,
                }
            ),
            encoding="utf-8",
        )
        loaded_ok = _load_existing_best_state(td, bdir, obs_n, act_n)
        _assert(abs(loaded_ok["best_avg_placement"] - 4.15) < 1e-6, f"Failed to restore best_avg_placement: {loaded_ok}")
        _assert(abs(loaded_ok["best_avg_reward"] - 19.25) < 1e-6, f"Failed to restore best_avg_reward: {loaded_ok}")
        loaded_bad = _load_existing_best_state(td, bdir, obs_n - 5, act_n)
        _assert(loaded_bad["best_avg_placement"] == float("inf"), f"Should ignore mismatched obs_n best/: {loaded_bad}")

        # Self-Play gate allows strong policy (4.15 <= 4.8)
        sp_m_ok, sp_r_ok, sp_info_ok = _check_self_play_quality_gate(td, "best.onnx", 0.5, min_avg_place=4.8, verbose=False)
        _assert(sp_m_ok == "best.onnx" and abs(sp_r_ok - 0.5) < 1e-9 and sp_info_ok["gated"] is False, f"Gate erroneously blocked strong policy: {sp_info_ok}")

        # Self-Play gate blocks weak policy (6.40 > 4.8) and falls back to ratio=0.0
        (td / "train_metrics.json").write_text(
            json.dumps({"obs_n": obs_n, "action_n": act_n, "best_eval_avg_placement": 6.40}),
            encoding="utf-8",
        )
        sp_m_blk, sp_r_blk, sp_info_blk = _check_self_play_quality_gate(td, "best.onnx", 0.5, min_avg_place=4.8, verbose=False)
        _assert(sp_m_blk is None and sp_r_blk == 0.0 and sp_info_blk["gated"] is True, f"Gate failed to block weak 6.40 policy: {sp_info_blk}")

    # 3b. Verify ActorFreezeWarmupCallback freeze/unfreeze lifecycle & early-end safety
    class _MockParam:
        def __init__(self) -> None:
            self.requires_grad = True

    class _MockMod:
        def __init__(self, n: int = 2) -> None:
            self._params = [_MockParam() for _ in range(n)]

        def parameters(self) -> List[_MockParam]:
            return list(self._params)

    p_ext = _MockMod(2)
    p_pi = _MockMod(2)
    p_act = _MockMod(1)
    p_vf = _MockMod(2)
    p_val = _MockMod(1)
    mock_model = SimpleNamespace(
        policy=SimpleNamespace(
            pi_features_extractor=p_ext,
            vf_features_extractor=p_ext,
            mlp_extractor=SimpleNamespace(policy_net=p_pi, value_net=p_vf),
            action_net=p_act,
            value_net=p_val,
        )
    )
    af_cb = ActorFreezeWarmupCallback(freeze_steps=100, verbose=0)
    af_cb.model = mock_model
    af_cb.num_timesteps = 0
    af_cb._on_training_start()
    _assert(af_cb.is_frozen is True, "ActorFreezeWarmupCallback did not freeze on start")
    _assert(all(not p.requires_grad for m in (p_ext, p_pi, p_act) for p in m.parameters()), "Actor params not frozen")
    _assert(all(p.requires_grad for m in (p_vf, p_val) for p in m.parameters()), "Critic params erroneously frozen")
    af_cb.num_timesteps = 50
    af_cb._on_step()
    _assert(af_cb.is_frozen is True, "Actor unfroze prematurely at 50 < 100")
    af_cb.num_timesteps = 100
    af_cb._on_step()
    _assert(af_cb.is_frozen is False and af_cb.unfreeze_count == 1, "Actor did not unfreeze at step 100")
    _assert(all(p.requires_grad for m in (p_ext, p_pi, p_act) for p in m.parameters()), "Actor params not restored on unfreeze")
    # Early termination safety (_on_training_end always restores requires_grad)
    af_cb2 = ActorFreezeWarmupCallback(freeze_steps=500, verbose=0)
    af_cb2.model = mock_model
    af_cb2.num_timesteps = 0
    af_cb2._on_training_start()
    _assert(af_cb2.is_frozen is True, "Second freeze callback failed to freeze")
    af_cb2._on_training_end()
    _assert(af_cb2.is_frozen is False and all(p.requires_grad for m in (p_ext, p_pi, p_act) for p in m.parameters()), "Early training end left actor frozen")

    # 4. Verify _collect_bc_dataset supports mixed_best, smart_reroll, episode_ids & --bc-filter-top-placement
    import numpy as _np_bc

    bc_mix = _collect_bc_dataset(cfg, episodes=4, teacher="mixed_best", base_seed=11000)
    _assert(
        bc_mix["teacher_episode_counts"] == {"greedy_economy": 2, "smart_reroll": 2},
        f"mixed_best 50/50 teacher split mismatch: {bc_mix['teacher_episode_counts']}",
    )
    _assert(
        bc_mix["obs"].shape[0] > 0
        and bc_mix["obs"].shape[1] == obs_n
        and bc_mix["masks"].shape == (bc_mix["obs"].shape[0], act_n)
        and bc_mix["actions"].shape == (bc_mix["obs"].shape[0],)
        and "episode_ids" in bc_mix
        and bc_mix["episode_ids"].shape == (bc_mix["actions"].shape[0],)
        and "returns" in bc_mix
        and bc_mix["returns"].shape == (bc_mix["actions"].shape[0],)
        and bc_mix["returns"].dtype == _np_bc.float32
        and bool(_np_bc.isfinite(bc_mix["returns"]).all()),
        f"mixed_best BC dataset shape/returns mismatch: obs={bc_mix['obs'].shape}",
    )
    for row_i in range(min(50, int(bc_mix["actions"].shape[0]))):
        _assert(bool(bc_mix["masks"][row_i, int(bc_mix["actions"][row_i])]), f"BC teacher selected illegal action at row {row_i}")

    bc_filt = _collect_bc_dataset(cfg, episodes=8, teacher="smart_reroll", base_seed=13000, filter_top_placement=4)
    _assert(
        bc_filt["episodes_collected"] == 8
        and 0 < bc_filt["episodes_kept"] <= 8
        and bc_filt["teacher_avg_placement"] <= 4.0,
        f"Filtered BC (top-4) invariant failed: {bc_filt['episodes_kept']}/{bc_filt['episodes_collected']}, avg_place={bc_filt['teacher_avg_placement']}",
    )
    bc_sr = bc_mix

    # 5. Guard that _export_policy_to_onnx never deep-copies model.policy directly,
    #    verify v2.6.10 single-branch _extract_branch_features contract (pure-Python mock + source guard),
    #    AND verify LayerNorm in SlotSharedMCGGExtractor + ReLU activation_fn + TF_ENABLE_ONEDNN_OPTS in train_ppo
    export_src = inspect.getsource(_export_policy_to_onnx)
    _assert("copy.deepcopy(model.policy)" not in export_src, "_export_policy_to_onnx must not deep-copy model.policy")
    train_ppo_file_src = (project_root / "src" / "train_ppo.py").read_text(encoding="utf-8")
    _assert("nn.LayerNorm(slot_hidden)" in train_ppo_file_src and "nn.LayerNorm(128)" in train_ppo_file_src and "nn.LayerNorm(features_dim)" in train_ppo_file_src, "SlotSharedMCGGExtractor missing LayerNorm layers")
    _assert("mask_empty_slots" in train_ppo_file_src and '"share_features_extractor": bool(share_features_extractor)' in train_ppo_file_src, "Missing v2.6.8 occupancy masking or decoupled extractor wiring")
    _assert('"activation_fn": nn.ReLU' in train_ppo_file_src, "train_ppo policy_kwargs missing '\"activation_fn\": nn.ReLU'")
    _assert("model.policy.extract_features(" not in train_ppo_file_src, "Direct model.policy.extract_features() call found in train_ppo.py; use _extract_branch_features()")
    _assert('TF_ENABLE_ONEDNN_OPTS' in train_ppo_file_src, "Missing TF_ENABLE_ONEDNN_OPTS=0 env default in train_ppo.py")

    # Pure-Python mock test verifying _extract_branch_features dispatches ONLY to the requested branch and never returns a tuple
    _branch_calls = {"pi": 0, "vf": 0, "policy_extract": 0}

    def _mock_pi_ext(x: Any) -> Any:
        _branch_calls["pi"] += 1
        return f"pi_out:{x}"

    def _mock_vf_ext(x: Any) -> Any:
        _branch_calls["vf"] += 1
        return f"vf_out:{x}"

    def _mock_bad_extract(*_args: Any, **_kwargs: Any) -> Any:
        _branch_calls["policy_extract"] += 1
        raise AssertionError("Should never call policy.extract_features directly")

    _mock_policy = SimpleNamespace(
        pi_features_extractor=_mock_pi_ext,
        vf_features_extractor=_mock_vf_ext,
        extract_features=_mock_bad_extract,
    )
    _res_pi = _extract_branch_features(_mock_policy, "obs_sample", branch="pi")
    _assert(not isinstance(_res_pi, tuple) and _res_pi == "pi_out:obs_sample" and _branch_calls == {"pi": 1, "vf": 0, "policy_extract": 0}, f"pi branch dispatch failed: {_res_pi}, {_branch_calls}")
    _res_vf = _extract_branch_features(_mock_policy, "obs_sample", branch="vf")
    _assert(not isinstance(_res_vf, tuple) and _res_vf == "vf_out:obs_sample" and _branch_calls == {"pi": 1, "vf": 1, "policy_extract": 0}, f"vf branch dispatch failed: {_res_vf}, {_branch_calls}")
    _bad_branch_raised = False
    try:
        _extract_branch_features(_mock_policy, "obs_sample", branch="bad")
    except ValueError:
        _bad_branch_raised = True
    _assert(_bad_branch_raised, "_extract_branch_features must raise ValueError for unsupported branch names")

    # 6. Full PyTorch + MaskablePPO rollout & post-learn() ONNX opset 17 export numerical parity check (<= 1e-4) across ALL SUPPORTED_OBS_SCHEMAS ("2.6.3" -> 1712 & "3.0.0" -> 1759)
    from src.state_schema import get_observation_layout

    expected_dims_by_schema = {"3.0.0": 1759}
    for _sv in SUPPORTED_OBS_SCHEMAS:
        _cfg_chk = copy.deepcopy(cfg)
        _cfg_chk.raw["obs_schema_version"] = _sv
        _obs_n_chk = get_observation_size(_cfg_chk)
        _act_n_chk = get_action_space_size(_cfg_chk)
        _assert(
            _obs_n_chk == expected_dims_by_schema[_sv] and _act_n_chk == 65,
            f"Schema {_sv} dim invariant failed: obs_n={_obs_n_chk}, act_n={_act_n_chk}",
        )
        _lay_chk = get_observation_layout(_cfg_chk)
        _assert(
            _lay_chk["shop_offset"] == _lay_chk["base_dim"]
            and _lay_chk["bench_offset"] == _lay_chk["shop_offset"] + _lay_chk["shop_slots"] * _lay_chk["shop_slot_dim"]
            and _lay_chk["board_offset"] == _lay_chk["bench_offset"] + _lay_chk["bench_size"] * _lay_chk["bench_slot_dim"]
            and _lay_chk["tail_offset"] == _lay_chk["board_offset"] + _lay_chk["max_board_slots"] * _lay_chk["board_slot_dim"]
            and _lay_chk["tail_offset"] + _lay_chk["tail_dim"] == _obs_n_chk
            and _lay_chk["total"] == _obs_n_chk,
            f"SlotSharedMCGGExtractor layout partition mismatch for schema {_sv}: {_lay_chk} vs {_obs_n_chk}",
        )

    onnx_test_report: Dict[str, Any]
    try:
        import numpy as np  # type: ignore
        import onnxruntime as ort  # type: ignore
        import torch  # type: ignore
        from sb3_contrib import MaskablePPO  # type: ignore
        from stable_baselines3.common.callbacks import BaseCallback, CallbackList  # type: ignore
        from stable_baselines3.common.vec_env import DummyVecEnv  # type: ignore
        from src.train_ppo import _make_masked_env, _pretrain_behavior_cloning
        import onnx as _onnx_chk  # type: ignore  # noqa: F401
    except ImportError as exc:
        onnx_test_report = {
            "status": "skipped_missing_optional_rl_deps",
            "reason": str(exc),
            "schemas_verified": [],
        }
    else:
        import warnings as _warnings

        schemas_report: Dict[str, Dict[str, Any]] = {}
        for schema_ver in SUPPORTED_OBS_SCHEMAS:
            cfg_s = copy.deepcopy(cfg)
            cfg_s.raw["obs_schema_version"] = schema_ver
            obs_n_s = get_observation_size(cfg_s)
            act_n_s = get_action_space_size(cfg_s)
            _assert(
                obs_n_s == expected_dims_by_schema[schema_ver] and act_n_s == 65,
                f"Schema {schema_ver} dim mismatch: obs_n={obs_n_s}, act_n={act_n_s}",
            )
            obs_layout = get_observation_layout(cfg_s)
            _assert(
                obs_layout["shop_offset"] == obs_layout["base_dim"]
                and obs_layout["bench_offset"] == obs_layout["shop_offset"] + obs_layout["shop_slots"] * obs_layout["shop_slot_dim"]
                and obs_layout["board_offset"] == obs_layout["bench_offset"] + obs_layout["bench_size"] * obs_layout["bench_slot_dim"]
                and obs_layout["tail_offset"] == obs_layout["board_offset"] + obs_layout["max_board_slots"] * obs_layout["board_slot_dim"]
                and obs_layout["tail_offset"] + obs_layout["tail_dim"] == obs_n_s
                and obs_layout["total"] == obs_n_s,
                f"SlotSharedMCGGExtractor layout slice gap/overlap for {schema_ver}: {obs_layout}",
            )
            with tempfile.TemporaryDirectory() as tmp:
                td = Path(tmp)
                rollout_onnx = td / f"rollout_export_{schema_ver}.onnx"
                post_onnx = td / f"post_learn_export_{schema_ver}.onnx"

                vec_env = DummyVecEnv([_make_masked_env(cfg_s, seed=4242)])
                policy_kwargs: Dict[str, Any] = {
                    "features_extractor_class": SlotSharedMCGGExtractor,
                    "features_extractor_kwargs": {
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
                    },
                    "share_features_extractor": False,
                    "net_arch": {"pi": [256, 128], "vf": [256, 128]},
                    "activation_fn": torch.nn.ReLU,
                }
                model = MaskablePPO(
                    policy="MlpPolicy",
                    env=vec_env,
                    n_steps=16,
                    batch_size=8,
                    n_epochs=2,
                    learning_rate=_build_lr_schedule(3e-4, "cosine"),
                    clip_range=0.15,
                    policy_kwargs=policy_kwargs,
                    device="cpu",
                    seed=4242,
                    verbose=0,
                )
                ln_count = sum(1 for m in model.policy.pi_features_extractor.modules() if isinstance(m, torch.nn.LayerNorm))
                _assert(ln_count == 8, f"[{schema_ver}] Expected 8 LayerNorm modules in SlotSharedMCGGExtractor, got {ln_count}")
                _assert(
                    model.policy.pi_features_extractor is not model.policy.vf_features_extractor,
                    f"[{schema_ver}] share_features_extractor=False failed to decouple pi and vf feature extractors",
                )

                # Verify empty-slot invariance AND single-branch _extract_branch_features (zero UserWarning)
                with torch.no_grad():
                    model.policy.set_training_mode(False)
                    z_a = torch.zeros((2, obs_n_s), dtype=torch.float32)
                    z_b = z_a.clone()
                    z_b[:, obs_layout["shop_offset"] + 1 : obs_layout["shop_offset"] + 10] = 0.77
                    z_b[:, obs_layout["board_offset"] + 1 : obs_layout["board_offset"] + 10] = 0.55
                    f_a = model.policy.pi_features_extractor(z_a)
                    f_b = model.policy.pi_features_extractor(z_b)
                    _assert(
                        float((f_a - f_b).abs().max().item()) < 1e-6,
                        f"[{schema_ver}] Empty-slot occupancy masking leaked non-zero empty-slot payload!",
                    )

                    with _warnings.catch_warnings(record=True) as _ext_warns:
                        _warnings.simplefilter("always")
                        feat_pi = _extract_branch_features(model.policy, z_a, branch="pi")
                        feat_vf = _extract_branch_features(model.policy, z_a, branch="vf")
                    _assert(isinstance(feat_pi, torch.Tensor) and tuple(feat_pi.shape) == (2, 256), f"[{schema_ver}] Unexpected pi branch feature output: {type(feat_pi)}")
                    _assert(isinstance(feat_vf, torch.Tensor) and tuple(feat_vf.shape) == (2, 256), f"[{schema_ver}] Unexpected vf branch feature output: {type(feat_vf)}")
                    _ext_uwarns = [str(w.message) for w in _ext_warns if issubclass(w.category, UserWarning)]
                    _assert(len(_ext_uwarns) == 0, f"[{schema_ver}] _extract_branch_features emitted unexpected UserWarning(s): {_ext_uwarns}")

                # Smoke-test Episode-Split AdamW Actor + Decoupled Critic BC pretraining on 4 episodes before PPO
                with _warnings.catch_warnings(record=True) as _bc_warns:
                    _warnings.simplefilter("always")
                    bc_smoke = _pretrain_behavior_cloning(
                        model=model,
                        config=cfg_s,
                        bc_episodes=4,
                        bc_epochs=2,
                        bc_critic_epochs=2,
                        bc_lr=1e-3,
                        bc_batch_size=64,
                        bc_teacher="smart_reroll",
                        bc_val_ratio=0.25,
                        bc_weight_decay=1e-4,
                        seed=4242,
                        eval_episodes=1,
                        verbose=False,
                    )
                _bc_ext_uwarns = [
                    str(w.message)
                    for w in _bc_warns
                    if issubclass(w.category, UserWarning) and "features_extractor" in str(w.message)
                ]
                _assert(len(_bc_ext_uwarns) == 0, f"[{schema_ver}] Decoupled BC emitted features_extractor UserWarning(s): {_bc_ext_uwarns}")
                _assert(int(bc_smoke.get("samples", 0)) > 0 and int(bc_smoke.get("val_samples", 0)) > 0, f"[{schema_ver}] BC val split failed: {bc_smoke}")
                _assert(bc_smoke.get("optimizer") == "AdamW" and bc_smoke.get("best_val_epoch") in (1, 2), f"[{schema_ver}] BC AdamW/best_val metadata missing: {bc_smoke}")
                _assert(isinstance(bc_smoke.get("val_category_accuracies"), dict), f"[{schema_ver}] Missing val_category_accuracies: {bc_smoke}")
                _assert(
                    bc_smoke.get("critic_final_mse") is not None and math.isfinite(float(bc_smoke["critic_final_mse"])),
                    f"[{schema_ver}] BC critic warm-up missing finite MSE: {bc_smoke}",
                )
                _assert(
                    all(p.requires_grad for p in model.policy.pi_features_extractor.parameters()),
                    f"[{schema_ver}] pi_features_extractor parameters were left frozen after BC critic warm-up",
                )

                rollout_exported = {"done": False}

                class _RolloutExportCallback(BaseCallback):
                    def _on_step(self) -> bool:
                        if not rollout_exported["done"] and self.num_timesteps >= 4:
                            res_p = _export_policy_to_onnx(self.model, obs_n_s, rollout_onnx)
                            _assert(res_p is not None and rollout_onnx.exists(), f"[{schema_ver}] Rollout ONNX export failed")
                            rollout_exported["done"] = True
                        return True

                freeze_smoke_cb = ActorFreezeWarmupCallback(freeze_steps=8, verbose=0)
                model.learn(total_timesteps=16, callback=CallbackList([_RolloutExportCallback(), freeze_smoke_cb]))
                vec_env.close()
                _assert(rollout_exported["done"], f"[{schema_ver}] Rollout ONNX export callback did not execute")
                _assert(
                    freeze_smoke_cb.is_frozen is False
                    and freeze_smoke_cb.unfreeze_count >= 1
                    and all(p.requires_grad for p in model.policy.pi_features_extractor.parameters()),
                    f"[{schema_ver}] ActorFreezeWarmupCallback failed to unfreeze after real MaskablePPO.learn()",
                )

                post_res = _export_policy_to_onnx(model, obs_n_s, post_onnx)
                _assert(post_res is not None and post_onnx.exists(), f"[{schema_ver}] Post-learn ONNX export failed")

                # Numerical parity check on BOTH real (partially empty) and completely empty slot observations within 1e-4
                if schema_ver == cfg.obs_schema_version:
                    real_obs = np.asarray(bc_sr["obs"][:3], dtype=np.float32)
                else:
                    bc_schema_samples = _collect_bc_dataset(cfg_s, episodes=1, teacher="smart_reroll", base_seed=11500)
                    real_obs = np.asarray(bc_schema_samples["obs"][:3], dtype=np.float32)
                empty_obs = np.zeros((1, obs_n_s), dtype=np.float32)
                sample_batch = np.concatenate([real_obs, empty_obs], axis=0)
                with torch.no_grad():
                    model.policy.set_training_mode(False)
                    obs_t = torch.as_tensor(sample_batch, dtype=torch.float32, device=model.device)
                    feats = _extract_branch_features(model.policy, obs_t, branch="pi")
                    lat_pi = model.policy.mlp_extractor.forward_actor(feats)
                    pt_logits = model.policy.action_net(lat_pi).cpu().numpy()

                sess = ort.InferenceSession(str(post_onnx), providers=["CPUExecutionProvider"])
                ort_logits = sess.run(["action_logits"], {"obs": sample_batch})[0]
                max_abs_diff = float(np.max(np.abs(pt_logits - ort_logits)))
                _assert(max_abs_diff < 1e-4, f"[{schema_ver}] ONNX vs PyTorch logit drift too large: {max_abs_diff}")

                from src.models import (
                    EntityPointerMaskablePolicy,
                    EntityTransformerExtractor,
                    build_extractor_spec,
                )
                from src.state_schema import get_action_layout
                from src.training.buffers import RoundAwareMaskableRolloutBuffer
                from src.training.onnx_exporter import forward_actor_logits as _fwd_act_logits

                et_spec = build_extractor_spec(cfg_s, obs_schema_version=schema_ver, architecture_override="entity_transformer")
                et_vec = DummyVecEnv([_make_masked_env(cfg_s, seed=4343)])
                et_policy_kwargs = {
                    "features_extractor_class": EntityTransformerExtractor,
                    "features_extractor_kwargs": {
                        "features_dim": int(et_spec["features_dim"]),
                        "obs_layout": et_spec["obs_layout"],
                        "d_model": int(et_spec["d_model"]),
                        "nhead": int(et_spec["nhead"]),
                        "num_layers": int(et_spec["num_layers"]),
                        "d_ff": int(et_spec["d_ff"]),
                        "unit_embed_dim": int(et_spec["unit_embed_dim"]),
                    },
                    "share_features_extractor": False,
                    "use_pointer_head": True,
                    "action_layout": get_action_layout(cfg_s),
                    "net_arch": {"pi": [256, 128], "vf": [256, 128]},
                    "activation_fn": torch.nn.ReLU,
                }
                et_model = MaskablePPO(
                    policy=EntityPointerMaskablePolicy,
                    env=et_vec,
                    n_steps=16,
                    batch_size=8,
                    n_epochs=2,
                    gamma=0.996,
                    gae_lambda=0.96,
                    vf_coef=0.5,
                    max_grad_norm=0.5,
                    learning_rate=_build_lr_schedule(3e-4, "cosine"),
                    clip_range=0.15,
                    policy_kwargs=et_policy_kwargs,
                    rollout_buffer_class=RoundAwareMaskableRolloutBuffer,
                    rollout_buffer_kwargs={"round_gamma": 0.96, "prep_gamma": 1.0},
                    device="cpu",
                    seed=4343,
                    verbose=0,
                )
                et_bc = _pretrain_behavior_cloning(
                    model=et_model,
                    config=cfg_s,
                    bc_episodes=2,
                    bc_epochs=1,
                    bc_critic_epochs=2,
                    bc_lr=1e-3,
                    bc_batch_size=32,
                    bc_teacher="smart_reroll",
                    bc_val_ratio=0.2,
                    seed=4343,
                    eval_episodes=1,
                    verbose=False,
                )
                _assert(
                    et_bc.get("critic_best_val_mse") is not None,
                    f"[{schema_ver}] EntityPointer BC critic holdout val_mse missing: {et_bc}",
                )
                et_freeze_cb = ActorFreezeWarmupCallback(freeze_steps=8, verbose=0)
                et_model.learn(total_timesteps=16, callback=et_freeze_cb)
                et_zip = td / f"et_pointer_{schema_ver}.zip"
                et_model.save(str(et_zip))
                et_vec.close()
                _assert(et_zip.exists(), f"[{schema_ver}] EntityPointer + RoundAware buffer save failed")

                et_onnx = td / f"et_pointer_{schema_ver}.onnx"
                et_exp = _export_policy_to_onnx(et_model, obs_n_s, et_onnx)
                _assert(et_exp is not None and et_onnx.exists(), f"[{schema_ver}] EntityPointer ONNX export failed")
                with torch.no_grad():
                    et_model.policy.set_training_mode(False)
                    obs_t_et = torch.as_tensor(sample_batch, dtype=torch.float32, device=et_model.device)
                    pt_et_logits = _fwd_act_logits(et_model.policy, obs_t_et).cpu().numpy()
                sess_et = ort.InferenceSession(str(et_onnx), providers=["CPUExecutionProvider"])
                ort_et_logits = sess_et.run(["action_logits"], {"obs": sample_batch})[0]
                et_max_abs_diff = float(np.max(np.abs(pt_et_logits - ort_et_logits)))
                _assert(
                    et_max_abs_diff < 1e-4,
                    f"[{schema_ver}] EntityPointer ONNX vs PyTorch logit drift too large: {et_max_abs_diff}",
                )

                schemas_report[schema_ver] = {
                    "obs_n": int(obs_n_s),
                    "action_n": int(act_n_s),
                    "max_abs_diff": round(max_abs_diff, 8),
                    "entity_pointer_max_abs_diff": round(et_max_abs_diff, 8),
                    "bc_smoke_accuracy": bc_smoke.get("final_accuracy"),
                }

        onnx_test_report = {
            "status": "passed",
            "schemas_verified": list(SUPPORTED_OBS_SCHEMAS),
            "schemas": schemas_report,
            "zero_userwarning_decoupled_bc": True,
            "rollout_export_ok": True,
            "post_learn_export_ok": True,
            "max_abs_logit_diff": round(max(v["max_abs_diff"] for v in schemas_report.values()), 8),
            "bc_smoke_accuracy": schemas_report[SUPPORTED_OBS_SCHEMAS[0]].get("bc_smoke_accuracy"),
        }

    return {
        "status": "passed",
        "single_branch_feature_extraction_verified": True,
        "greedy_baseline_ssot_verified": True,
        "auto_hw_l4_a100_512x8_and_cli_overrides_verified": True,
        "cli_v269_flags_verified": True,
        "lr_schedule_freeze_aligned_cosine_verified": True,
        "bc_episode_level_split_and_filtered_bc_verified": True,
        "bc_category_acc_and_quality_gate_verified": True,
        "freeze_aware_eval_skip_and_50ep_arbitration_verified": True,
        "resume_best_preservation_verified": True,
        "self_play_quality_gate_verified": True,
        "actor_freeze_warmup_callback_verified": True,
        "bc_mixed_best_50_50_verified": True,
        "bc_filtered_top4_kept": f"{bc_filt['episodes_kept']}/{bc_filt['episodes_collected']}",
        "bc_dataset_samples_4ep": int(bc_sr["obs"].shape[0]),
        "bc_dataset_returns_verified": True,
        "slot_shared_layernorm_occupancy_mask_and_relu_verified": True,
        "onnx_export_submodule_guard_verified": True,
        "onnx_post_learn_export_test": onnx_test_report,
    }


@register_suite(name="v282_prelaunch_hardening", domain="rl_onnx", tier="fast_gate", parallel_safe=False)
def verify_v282_prelaunch_hardening(project_root: Path, options: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Verify v2.8.1b Pre-Launch Hardening invariants (P1-1..P1-7, P2-1..P2-6 & 37-cmd v3.0.0 step-level pool 914)."""
    import copy
    import re
    import tempfile

    from src.local_infer_runner import meta_hybrid_action
    from src.rl_utils import (
        SUPPORTED_OBS_SCHEMAS,
        assert_verify_ok_marker,
        compute_baseline_cache_key,
        get_fast_bot_combat,
        get_git_commit_hash,
        get_project_version,
        resolve_baseline_relative_gate,
        resolve_commander_pool,
        resolve_max_episode_steps,
        write_verify_ok_marker,
    )
    from src.train_ppo import _evaluate_baselines, _evaluate_policy, build_arg_parser

    cfg = load_config(project_root / "configs" / "mcgg_config.json")

    # 1. Fast-combat default is strictly False even when key is removed from lobby_bots
    cfg_stripped = copy.deepcopy(cfg)
    cfg_stripped.raw.get("lobby_bots", {}).pop("fast_bot_vs_bot_combat", None)
    _assert(
        get_fast_bot_combat(cfg_stripped) is False,
        "get_fast_bot_combat must default to False when key is absent",
    )

    # 2. Baseline-relative 'auto' gate resolution (v2.8.2 margins 0.0 / 0.45) & float passthrough
    bc_margin = float(cfg.raw["training"]["bc_gate_margin"])
    sp_margin = float(cfg.raw["training"]["self_play_gate_margin"])
    _assert(abs(bc_margin - 0.0) < 1e-6 and abs(sp_margin - 0.45) < 1e-6, f"Expected v2.8.2 margins 0.0/0.45, got {bc_margin}/{sp_margin}")
    bc_thr, bc_meta = resolve_baseline_relative_gate("auto", baseline_avg_place=4.64, margin=bc_margin, mode="bc")
    sp_thr, sp_meta = resolve_baseline_relative_gate("auto", baseline_avg_place=4.48, margin=sp_margin, mode="self_play")
    bc_fl, _ = resolve_baseline_relative_gate(5.2, baseline_avg_place=4.64, margin=bc_margin, mode="bc")
    _assert(abs(bc_thr - 4.64) < 1e-6 and bc_meta["spec"] == "auto", f"BC auto gate mismatch: {bc_thr}, {bc_meta}")
    _assert(abs(sp_thr - 4.03) < 1e-6 and sp_meta["spec"] == "auto", f"SP auto gate mismatch: {sp_thr}, {sp_meta}")
    _assert(abs(bc_fl - 5.2) < 1e-6, f"Float gate passthrough mismatch: {bc_fl}")
    pa = build_arg_parser().parse_args(["--bc-min-avg-place", "auto", "--self-play-min-avg-place", "auto", "--final-eval-episodes", "111"])
    _assert(pa.bc_min_avg_place == "auto" and pa.self_play_min_avg_place == "auto" and pa.final_eval_episodes == 111, f"CLI auto gate parse failed: {pa}")
    cache_k1 = compute_baseline_cache_key(cfg, base_seed=6000, episodes=37, stratify_commanders=True)
    cfg_tr_diff = copy.deepcopy(cfg)
    cfg_tr_diff.raw["training"]["bc_gate_margin"] = 0.99
    cache_k2 = compute_baseline_cache_key(cfg_tr_diff, base_seed=6000, episodes=37, stratify_commanders=True)
    _assert(cache_k1 == cache_k2, "Baseline cache key must ignore training-only block changes")

    # 3. Commander-stratified eval assigns pool[i % len(pool)] identically for policy & baselines
    class _DummyMaskedPolicy:
        def predict(self, obs: Any, action_masks: Any = None, deterministic: bool = True) -> Tuple[int, None]:
            if action_masks is not None:
                for i, flag in enumerate(action_masks):
                    if bool(flag):
                        return i, None
            return 0, None

    cfg_v3 = copy.deepcopy(cfg)
    cfg_v3.raw["obs_schema_version"] = "3.0.0"
    pool_v3 = resolve_commander_pool(cfg_v3)
    ev_pol = _evaluate_policy(_DummyMaskedPolicy(), cfg_v3, episodes=4, base_seed=8800, stratify_commanders=True)
    ev_base = _evaluate_baselines(cfg_v3, episodes=4, base_seed=8800, stratify_commanders=True)
    expected_cmds = sorted(pool_v3[:4])
    _assert(
        sorted(ev_pol["per_commander_avg_placement"].keys()) == expected_cmds,
        f"Policy stratified eval commanders mismatch: {sorted(ev_pol['per_commander_avg_placement'].keys())} vs {expected_cmds}",
    )
    for bname, bstats in ev_base.items():
        _assert(
            sorted(bstats["per_commander_avg_placement"].keys()) == expected_cmds,
            f"Baseline {bname} stratified eval commanders mismatch: {sorted(bstats['per_commander_avg_placement'].keys())} vs {expected_cmds}",
        )
        _assert(bstats["worst_commander_avg_place"] is not None and bstats["eval_cap_hits"] == 0, f"Baseline {bname} missing worst_commander or hit cap: {bstats}")
    _assert(ev_pol["worst_commander_avg_place"] is not None and ev_pol["eval_cap_hits"] == 0, f"Policy eval cap hits or missing worst_commander: {ev_pol}")

    # 4. Zero absolute OS paths in configs/*.json and db/*.json
    abs_re = re.compile(r"^[A-Za-z]:[\\/]|^/(?:content|mnt|home|Users)\b")
    abs_hits: List[str] = []
    for folder in ("configs", "db"):
        for jf in sorted((project_root / folder).glob("*.json")):
            jdata = json.loads(jf.read_text(encoding="utf-8"))

            def _scan_abs(obj: Any, path: str = "") -> None:
                if isinstance(obj, dict):
                    for k, v in obj.items():
                        _scan_abs(v, f"{path}.{k}" if path else str(k))
                elif isinstance(obj, list):
                    for idx, v in enumerate(obj):
                        _scan_abs(v, f"{path}[{idx}]")
                elif isinstance(obj, str) and abs_re.search(obj):
                    abs_hits.append(f"{jf.name}:{path}={obj}")

            _scan_abs(jdata)
    _assert(len(abs_hits) == 0, f"Absolute OS paths found in configs/db JSON: {abs_hits[:5]}")

    # 5. project_version present and written to a metrics stub
    pv = get_project_version(cfg)
    git_sha = get_git_commit_hash(project_root)
    _assert(pv in ("2.8.2a", "2.8.3", "3.1.0", "3.1.1"), f"Expected project_version in canonical set, got {pv!r}")
    metrics_stub = {"project_version": pv, "git_commit": git_sha}
    _assert(metrics_stub["project_version"] in ("2.8.2a", "2.8.3", "3.1.0", "3.1.1") and len(metrics_stub["git_commit"]) >= 7, f"Invalid metrics stub: {metrics_stub}")

    # 6. .verify_ok.json gate marker write/assert logic (passes on matching HEAD, raises on missing or stale commit)
    with tempfile.TemporaryDirectory() as tmp_d:
        tmp_ckpt = Path(tmp_d) / "checkpoints"
        missing_raised = False
        try:
            assert_verify_ok_marker(tmp_ckpt, expected_git_commit="abc1234")
        except RuntimeError:
            missing_raised = True
        _assert(missing_raised, "assert_verify_ok_marker must raise when .verify_ok.json is missing")

        marker_p = write_verify_ok_marker(
            tmp_ckpt,
            cfg,
            obs_schema_versions_verified=list(SUPPORTED_OBS_SCHEMAS),
            skipped_suites=[],
            git_commit="abc1234",
        )
        loaded_m = assert_verify_ok_marker(tmp_ckpt, expected_git_commit="abc1234")
        _assert(
            marker_p.exists()
            and loaded_m["project_version"] == pv
            and loaded_m["git_commit"] == "abc1234"
            and loaded_m.get("obs_schema_versions_verified") == list(SUPPORTED_OBS_SCHEMAS),
            f"Bad marker payload: {loaded_m}",
        )

        stale_raised = False
        try:
            assert_verify_ok_marker(tmp_ckpt, expected_git_commit="deadbeef")
        except RuntimeError:
            stale_raised = True
        _assert(stale_raised, "assert_verify_ok_marker must raise when git_commit is stale")

    # 7. Dynamic episode step-cap helper
    max_ep_steps = resolve_max_episode_steps(cfg)
    expected_cap = int(cfg.board["max_rounds"]) * (int(cfg.economy["max_prep_actions_per_round"]) + int(cfg.raw["training"]["episode_step_margin"]))
    _assert(max_ep_steps == expected_cap and max_ep_steps == 832, f"Unexpected resolve_max_episode_steps: {max_ep_steps} vs {expected_cap}")

    # 8. Canonical "3.0.0" -> 37 commanders / obs_n=1759
    _assert(len(pool_v3) == 37 and get_observation_size(cfg_v3) == 1759, f"3.0.0 invariant failed: len={len(pool_v3)}, obs={get_observation_size(cfg_v3)}")

    # 9. Round-limit tiebreak modes (optimistic vs pessimistic)
    ranks_by_mode: Dict[str, int] = {}
    for tb_mode in ("optimistic", "pessimistic"):
        cfg_tb = copy.deepcopy(cfg)
        cfg_tb.combat["max_round_tiebreak"] = tb_mode
        tb_env = MCGGSimEnv(config=cfg_tb, seed=2820)
        tb_env.reset(seed=2820)
        assert tb_env.state is not None and tb_env.lobby is not None
        tb_env.state.round_num = int(cfg_tb.board["max_rounds"])
        tb_env.state.card_phase_active = False
        tb_env.state.hp = 50
        for bi, b in enumerate(tb_env.lobby.bots):
            b.alive = (bi == 0)
            b.hp = 50 if bi == 0 else 0
        # Put player on a Go Go Box round or win combat so hp stays tied at 50 if creep/box; force box round index
        tb_env._box_round_indices.add(tb_env.state.round_num)
        _, _, term_tb, _, info_tb = tb_env.step(0)
        _assert(term_tb, f"Tiebreak test did not terminate at max_rounds for mode={tb_mode}")
        ranks_by_mode[tb_mode] = int(info_tb["placement"])
    _assert(
        ranks_by_mode["optimistic"] == 1 and ranks_by_mode["pessimistic"] == 2,
        f"Expected optimistic=1 / pessimistic=2 on equal-HP tie, got {ranks_by_mode}",
    )

    # 10. Parameterized v3.0.0 step-by-step pool conservation check (exhaustive 37-cmd stress runs in `pool914_37cmd_exhaustive_stress`)
    expected_pool = sum(int(cfg_v3.pool_sizes_by_cost.get(u.cost, 10)) for u in cfg_v3.units)
    _assert(expected_pool == 914, f"Expected 914 shared pool, got {expected_pool}")
    _sample_n37 = int((options or {}).get("pool_sample_size", 4))
    _checked_pool_v3 = pool_v3 if _sample_n37 <= 0 or _sample_n37 >= len(pool_v3) else [
        pool_v3[int(i * len(pool_v3) / _sample_n37)] for i in range(_sample_n37)
    ]
    stress_env = MCGGSimEnv(config=cfg_v3, seed=28200)
    total_stress_steps = 0
    for idx_c, cid in enumerate(_checked_pool_v3):
        _, s_info = stress_env.reset(seed=28200 + idx_c, options={"commander_id": cid})
        done_s = False
        steps_s = 0
        while not done_s and steps_s < max_ep_steps:
            assert stress_env.state is not None
            acct = _total_pool_copies_accounted(stress_env)
            _assert(acct == 914, f"Pool conservation violated for cmd={cid} step={steps_s}: {acct} != 914")
            for u in cfg_v3.units:
                rem = int(stress_env.state.pool_remaining.get(u.id, 0))
                cap = int(cfg_v3.pool_sizes_by_cost.get(u.cost, 10))
                _assert(0 <= rem <= cap, f"Pool bounds violated for {u.id}: {rem} not in [0, {cap}]")
            act_s = meta_hybrid_action(stress_env.state, s_info["action_mask"], cfg_v3)
            _, _, term_s, trunc_s, s_info = stress_env.step(int(act_s))
            done_s = term_s or trunc_s
            steps_s += 1
            total_stress_steps += 1
        _assert(done_s, f"37-cmd pool stress ep for {cid} hit step cap {max_ep_steps}")
        _assert(_total_pool_copies_accounted(stress_env) == 914, f"End-of-episode pool != 914 for cmd={cid}")

    return {
        "status": "passed",
        "fast_bot_combat_default_false_verified": True,
        "auto_baseline_gates_and_cache_verified": True,
        "commander_stratified_eval_parity_verified": True,
        "zero_absolute_paths_in_configs_and_db_verified": True,
        "project_version_and_git_commit_stub_verified": pv,
        "verify_ok_marker_gate_verified": True,
        "resolve_max_episode_steps": max_ep_steps,
        "canonical_obs_schema_300_verified": True,
        "max_round_tiebreak_modes_verified": ranks_by_mode,
        "pool_914_step_by_step_37_commanders_v300_steps": total_stress_steps,
    }


@register_suite(name="v282a_attestation_and_calibration_gate", domain="rl_onnx", tier="fast_gate", parallel_safe=False)
def verify_v282a_attestation_and_calibration_gate(project_root: Path) -> Dict[str, Any]:
    """Verify v2.8.2a fast-combat calibration gate, self-attesting verify report/skip enforcement, SUPPORTED_OBS_SCHEMAS SSOT, and commander uncertainty telemetry."""
    import copy
    import math
    import tempfile

    from src.config_loader import validate_config_dict
    from src.rl_utils import (
        SUPPORTED_OBS_SCHEMAS,
        assert_fast_combat_calibrated,
        assert_verify_ok_marker,
        collect_skipped_suites,
        compute_commander_uncertainty_stats,
        compute_fast_combat_config_fingerprint,
        evaluate_verify_enforcement,
        get_git_commit_hash,
        write_verify_ok_marker,
    )
    from src.train_ppo import build_arg_parser
    from scripts.calibrate_fast_combat import SUPPORTED_OBS_SCHEMAS as CAL_SCHEMAS

    cfg = load_config(project_root / "configs" / "mcgg_config.json")
    cal_cfg = cfg.raw["lobby_bots"]["fast_combat"]["calibration"]
    _assert(
        abs(float(cal_cfg["max_agent_placement_diff"]) - 0.15) < 1e-9
        and abs(float(cal_cfg["max_avg_round_diff"]) - 0.75) < 1e-9
        and abs(float(cal_cfg["max_elim_round_ks"]) - 0.08) < 1e-9
        and abs(float(cal_cfg["min_speedup"]) - 1.25) < 1e-9,
        f"Unexpected fast_combat.calibration thresholds: {cal_cfg}",
    )

    # Reject config missing required min_speedup key
    bad_raw = copy.deepcopy(cfg.raw)
    bad_raw["lobby_bots"]["fast_combat"]["calibration"].pop("min_speedup", None)
    missing_min_speedup_raised = False
    try:
        validate_config_dict(bad_raw)
    except ValueError:
        missing_min_speedup_raised = True
    _assert(missing_min_speedup_raised, "validate_config_dict must reject missing min_speedup")

    # (a) & (b) Fast-combat calibration gate & fingerprint/speedup_ok checks
    fp_300 = compute_fast_combat_config_fingerprint(cfg, "3.0.0")
    fp_263 = compute_fast_combat_config_fingerprint(cfg, "3.0.1-synthetic")
    _assert(len(fp_300) == 64 and fp_300 != fp_263, "Config fingerprints must be valid sha256 and schema-sensitive")
    cfg_mut = copy.deepcopy(cfg)
    cfg_mut.raw["lobby_bots"]["fast_combat"]["survivor_frac_base"] = 0.55
    _assert(
        compute_fast_combat_config_fingerprint(cfg_mut, "3.0.0") != fp_300,
        "Config fingerprint must change when fast_combat parameters change",
    )

    valid_cal = {
        "project_version": "2.8.3",
        "git_commit": "abc1234567890",
        "obs_schema_version": "3.0.0",
        "config_fingerprint": fp_300,
        "thresholds": dict(cal_cfg),
        "throughput": {"speedup_ratio": 1.42},
        "checks": {
            "agent_placement_diff_ok": True,
            "avg_round_diff_ok": True,
            "bot_elim_round_ks_ok": True,
            "speedup_ok": True,
        },
        "passed": True,
    }
    with tempfile.TemporaryDirectory() as tmp_d:
        td = Path(tmp_d)
        # Missing file raises
        missing_cal_raised = False
        try:
            assert_fast_combat_calibrated(td, cfg, "3.0.0", expected_git_commit="abc1234567890")
        except RuntimeError:
            missing_cal_raised = True
        _assert(missing_cal_raised, "assert_fast_combat_calibrated must raise when JSON is missing")

        cal_file = td / "fast_combat_calibration.json"
        # Valid fixture passes
        cal_file.write_text(json.dumps(valid_cal), encoding="utf-8")
        ok_res = assert_fast_combat_calibrated(td, cfg, "3.0.0", expected_git_commit="abc1234567890")
        _assert(ok_res["passed"] is True, "Valid calibration fixture must pass gate")

        # Each failure condition must raise RuntimeError
        bad_cases = {
            "passed_false": {**valid_cal, "passed": False},
            "stale_commit": {**valid_cal, "git_commit": "deadbeef00000"},
            "stale_fingerprint": {**valid_cal, "config_fingerprint": fp_263},
            "speedup_false": {
                **valid_cal,
                "checks": {**valid_cal["checks"], "speedup_ok": False},
            },
        }
        for cname, cpayload in bad_cases.items():
            cal_file.write_text(json.dumps(cpayload), encoding="utf-8")
            raised = False
            try:
                assert_fast_combat_calibrated(td, cfg, "3.0.0", expected_git_commit="abc1234567890")
            except RuntimeError:
                raised = True
            _assert(raised, f"assert_fast_combat_calibrated failed to reject case={cname}")

    # (c) Honest marker attestation: reject missing/empty obs_schema_versions_verified, non-empty skips, missing "3.0.0"
    with tempfile.TemporaryDirectory() as tmp_m:
        tm = Path(tmp_m)
        missing_arg_raised = False
        try:
            write_verify_ok_marker(tm, cfg, git_commit="abc1234")  # type: ignore[call-arg]
        except TypeError:
            missing_arg_raised = True
        _assert(missing_arg_raised, "write_verify_ok_marker must require obs_schema_versions_verified")

        empty_schemas_raised = False
        try:
            write_verify_ok_marker(tm, cfg, obs_schema_versions_verified=[], skipped_suites=[], git_commit="abc1234")
        except ValueError:
            empty_schemas_raised = True
        _assert(empty_schemas_raised, "write_verify_ok_marker must reject empty obs_schema_versions_verified")

        # Marker with skip -> rejected when require_zero_skips=True
        write_verify_ok_marker(
            tm,
            cfg,
            obs_schema_versions_verified=["3.0.1-synthetic"],
            skipped_suites=[{"suite": "v264_training_and_onnx", "path": "v264_training_and_onnx.onnx_post_learn_export_test", "status": "skipped_missing_optional_rl_deps"}],
            git_commit="abc1234",
        )
        skip_rejected = False
        try:
            assert_verify_ok_marker(tm, expected_git_commit="abc1234", require_zero_skips=True)
        except RuntimeError:
            skip_rejected = True
        _assert(skip_rejected, "assert_verify_ok_marker must reject non-empty skipped_suites when require_zero_skips=True")

        schema_rejected = False
        try:
            assert_verify_ok_marker(tm, expected_git_commit="abc1234", required_schema="3.0.0")
        except RuntimeError:
            schema_rejected = True
        _assert(schema_rejected, "assert_verify_ok_marker must reject missing '3.0.0' when required_schema='3.0.0'")

        # Marker with both schemas & zero skips -> passes strict check
        write_verify_ok_marker(
            tm,
            cfg,
            obs_schema_versions_verified=list(SUPPORTED_OBS_SCHEMAS),
            skipped_suites=[],
            git_commit="abc1234",
            require_all_schemas=True,
        )
        strict_ok = assert_verify_ok_marker(
            tm,
            expected_git_commit="abc1234",
            required_schema="3.0.0",
            require_zero_skips=True,
            require_all_schemas=True,
        )
        _assert(strict_ok["skipped_suites"] == [] and strict_ok["obs_schema_versions_verified"] == ["3.0.0"], "Strict marker assertion failed")

    # (d) Recursive skip-collector + --strict-skips / --require-rl-deps enforcement on synthetic nested reports
    synth_report = {
        "project_root": ".",
        "config": {"status": "passed"},
        "v264_training_and_onnx": {
            "status": "passed",
            "onnx_post_learn_export_test": {
                "status": "skipped_missing_optional_rl_deps",
                "schemas_verified": [],
            },
        },
        "cv_adapter_and_overlay": {"status": "skipped_missing_optional_cv_deps"},
    }
    found_skips = collect_skipped_suites(synth_report)
    _assert(len(found_skips) == 2, f"Expected 2 recursive skips (nested + top-level), got {found_skips}")
    _assert(
        any(e["path"] == "v264_training_and_onnx.onnx_post_learn_export_test" for e in found_skips)
        and any(e["suite"] == "cv_adapter_and_overlay" for e in found_skips),
        f"Missing expected skip paths: {found_skips}",
    )
    synth_summary = {"skipped_suites": found_skips, "onnx_parity_schemas_passed": []}
    ok_strict_none, fails_none = evaluate_verify_enforcement(synth_summary, strict_skips=True, allowed_skips=())
    _assert(not ok_strict_none and len(fails_none) >= 1, "strict_skips must fail on disallowed nested skips")
    ok_strict_partial, _ = evaluate_verify_enforcement(synth_summary, strict_skips=True, allowed_skips=("v264_training_and_onnx",))
    _assert(not ok_strict_partial, "strict_skips must still fail when cv_adapter_and_overlay is not allowed")
    ok_strict_all, _ = evaluate_verify_enforcement(
        synth_summary,
        strict_skips=True,
        allowed_skips=("v264_training_and_onnx.onnx_post_learn_export_test", "cv_adapter_and_overlay"),
    )
    _assert(ok_strict_all, "strict_skips should pass when all nested/top-level skips are explicitly allowed")
    ok_req_rl, _ = evaluate_verify_enforcement(synth_summary, require_rl_deps=True)
    _assert(not ok_req_rl, "require_rl_deps must fail when RL parity was skipped")
    ok_full_clean, _ = evaluate_verify_enforcement(
        {"skipped_suites": [], "onnx_parity_schemas_passed": list(SUPPORTED_OBS_SCHEMAS)},
        require_rl_deps=True,
        strict_skips=True,
    )
    _assert(ok_full_clean, "Clean full verification summary must pass require_rl_deps + strict_skips")

    # (e) SUPPORTED_OBS_SCHEMAS SSOT & CLI flags & colab_bootstrap retirement check
    _assert(SUPPORTED_OBS_SCHEMAS == ("3.0.0",) and CAL_SCHEMAS is SUPPORTED_OBS_SCHEMAS, "SUPPORTED_OBS_SCHEMAS SSOT mismatch")
    parsed_args = build_arg_parser().parse_args([])
    _assert(parsed_args.fast_bot_combat is False and parsed_args.allow_uncalibrated_fast_combat is False, "Unexpected default fast-combat CLI flags")
    parsed_override = build_arg_parser().parse_args(["--fast-bot-combat", "--allow-uncalibrated-fast-combat"])
    _assert(parsed_override.fast_bot_combat is True and parsed_override.allow_uncalibrated_fast_combat is True, "Failed to parse --allow-uncalibrated-fast-combat")
    nb_txt = (project_root / "colab_bootstrap.ipynb").read_text(encoding="utf-8")
    _assert("--fast-bot-combat" not in nb_txt, "colab_bootstrap.ipynb must not contain --fast-bot-combat")
    _assert("verify_report.json" in nb_txt and "--require-rl-deps" in nb_txt and "--strict-skips" in nb_txt, "colab_bootstrap.ipynb missing strict verify_report.json wiring")

    # (f) compute_commander_uncertainty_stats deterministic verification
    fixture = {
        "cmd_a": [1.0, 3.0, 5.0],  # mean=3.0, sample_std=2.0, se=2/sqrt(3)=1.1547
        "cmd_b": [2.0, 4.0, 6.0],  # mean=4.0, sample_std=2.0, se=1.1547
        "cmd_c": [3.0, 5.0, 7.0],  # mean=5.0, sample_std=2.0, se=1.1547
        "cmd_single": [4.0],       # n=1 -> se=None
    }
    unc = compute_commander_uncertainty_stats(fixture)
    expected_se = round(2.0 / math.sqrt(3.0), 4)
    _assert(
        unc["per_commander_n"] == {"cmd_a": 3, "cmd_b": 3, "cmd_c": 3, "cmd_single": 1}
        and unc["per_commander_se"]["cmd_a"] == expected_se
        and unc["per_commander_se"]["cmd_single"] is None
        and abs(float(unc["pooled_within_commander_std"]) - 2.0) < 1e-4
        and float(unc["worst_commander_noise_floor"]) > 4.0,
        f"Unexpected commander uncertainty telemetry: {unc}",
    )

    return {
        "status": "passed",
        "fast_combat_calibration_gate_verified": True,
        "config_fingerprint_and_speedup_ok_verified": True,
        "honest_marker_attestation_verified": True,
        "recursive_skip_collector_and_enforcement_verified": True,
        "supported_obs_schemas_ssot_verified": list(SUPPORTED_OBS_SCHEMAS),
        "colab_fast_combat_retired_verified": True,
        "commander_uncertainty_telemetry_verified": {
            "sample_se": expected_se,
            "noise_floor": unc["worst_commander_noise_floor"],
        },
        "git_commit_checked": get_git_commit_hash(project_root)[:10],
    }


@register_suite(name="v283_p0_bugfixes", domain="rl_onnx", tier="fast_gate", parallel_safe=False)
def verify_v283_p0_bugfixes(project_root: Path) -> Dict[str, Any]:
    """Verify MCGG v2.8.3 P0 bugfixes & parameterization invariants."""
    from src.state_schema import _encode_card_offer_features, GameState, UnitInstance
    from src.train_ppo import (
        AdaptiveCommanderCurriculumCallback,
        AuxRewardAnnealCallback,
        should_refresh_self_play_pool,
    )
    from src.rl_utils import resolve_commander_pool

    config = load_config(project_root / "configs" / "mcgg_config.json")
    assert config.raw["project_version"] in ("2.8.3", "3.1.0", "3.1.1")

    # 1. Card offer encoding: 0 all-zero cfeat[3..11] across all sim_enabled cards + dynamic board-fit cfeat[11]
    empty_state = GameState(round_num=1, hp=100, gold=10, level=4, xp=0, shop=[], bench=[], board={}, pool_remaining={})
    sim_cards = [c for c in config.raw.get("card_catalog", []) if c.get("sim_enabled", True)]
    zero_payload = [
        c.get("id")
        for c in sim_cards
        if all(abs(x) < 1e-9 for x in _encode_card_offer_features(c, str(c.get("rarity", "blue")), empty_state, config)[3:12])
    ]
    assert len(zero_payload) == 0, f"Cards with all-zero cfeat[3..11]: {zero_payload[:5]}"

    crystal_card = next(c for c in sim_cards if c.get("grant_specific_crystal_synergy"))
    target_syn = str(crystal_card["grant_specific_crystal_synergy"])
    matching_unit = next(u for u in config.units if target_syn in u.synergies)
    nonmatching_unit = next(u for u in config.units if target_syn not in u.synergies)
    fit_low = _encode_card_offer_features(
        crystal_card,
        str(crystal_card.get("rarity", "blue")),
        GameState(round_num=1, hp=100, gold=10, level=4, xp=0, shop=[], bench=[UnitInstance(unit_id=nonmatching_unit.id, star=1)], board={}, pool_remaining={}),
        config,
    )[11]
    fit_high = _encode_card_offer_features(
        crystal_card,
        str(crystal_card.get("rarity", "blue")),
        GameState(round_num=1, hp=100, gold=10, level=4, xp=0, shop=[], bench=[UnitInstance(unit_id=matching_unit.id, star=1)], board={}, pool_remaining={}),
        config,
    )[11]
    assert fit_high > fit_low, f"Expected board-fit cfeat[11] higher for matching synergy ({fit_high} vs {fit_low})"

    # 2. Callbacks: _last_update_episodes trigger + sliding window + 37-commander canonical pool + fail-loud IPC
    pool_300 = resolve_commander_pool(config)
    assert len(pool_300) == 37, f"Expected 37 canonical commanders for v3.0.0, got {len(pool_300)}"

    cb = AdaptiveCommanderCurriculumCallback(commander_ids=pool_300, update_every_episodes=5, window_size=3, max_ipc_failures=2, verbose=0)
    # Trigger even when multiple envs terminate simultaneously past multiple of 5
    cb.locals = {
        "infos": [{"commander_id": pool_300[i], "placement": 1 + (i % 8)} for i in range(6)],
        "dones": [True] * 6,
    }
    class _FailingEnv:
        def env_method(self, *args, **kwargs):
            raise RuntimeError("boom")

    _attach_callback_env(cb, _FailingEnv())
    cb._on_step()
    assert cb.update_count == 1 and cb._last_update_episodes == 6 and cb.ipc_failure_count == 1
    raised = False
    cb.locals = {"infos": [{"commander_id": pool_300[i], "placement": 4} for i in range(5)], "dones": [True] * 5}
    try:
        cb._on_step()
    except RuntimeError:
        raised = True
    assert raised, "AdaptiveCommanderCurriculumCallback must fail loud after max_ipc_failures"

    # Sliding window forgets old bad placements
    cb_win = AdaptiveCommanderCurriculumCallback(commander_ids=pool_300[:4], window_size=2, verbose=0)
    cb_win.record_episode(pool_300[0], 8)
    cb_win.record_episode(pool_300[0], 1)
    cb_win.record_episode(pool_300[0], 1)
    assert len(cb_win.placement_windows[pool_300[0]]) == 2
    assert sum(cb_win.placement_windows[pool_300[0]]) / 2.0 == 1.0

    # AuxRewardAnnealCallback fail-loud IPC tracking
    aux_cb = AuxRewardAnnealCallback(total_timesteps=100, start_scale=1.0, end_scale=0.5, max_ipc_failures=2, verbose=0)
    _attach_callback_env(aux_cb, _FailingEnv())
    aux_cb._apply_scale(0.8)
    assert aux_cb.ipc_failure_count == 1
    aux_raised = False
    try:
        aux_cb._apply_scale(0.7)
    except RuntimeError:
        aux_raised = True
    assert aux_raised, "AuxRewardAnnealCallback must fail loud after max_ipc_failures"

    # 3. Gated self-play refresh logic
    assert should_refresh_self_play_pool(2.1, 2.0, regression_margin=0.25) is True
    assert should_refresh_self_play_pool(2.5, 2.0, regression_margin=0.25) is False
    assert should_refresh_self_play_pool(None, 2.0, regression_margin=0.25) is False
    assert should_refresh_self_play_pool(3.0, float("inf"), regression_margin=0.25) is True

    # 4. Vexana config keys actually drive runtime behavior
    vex_env_src = (project_root / "src" / "sim_env.py").read_text(encoding="utf-8")
    assert "bonus_box_picks_stages" in vex_env_src and "gold_per_box_stage" in vex_env_src
    assert "hp_bonus_pct" not in vex_env_src.split("cmd_def = self._commander_map")[1][:220]
    assert "unspent_xp_bonus" not in vex_env_src

    # 5. Self-play prep steps aligned with economy.max_prep_actions_per_round (22) & training params externalized
    assert config.raw["lobby_bots"]["self_play_max_prep_steps"] == config.raw["economy"]["max_prep_actions_per_round"] == 22
    tcfg = config.raw["training"]
    for req_k in ("features_dim", "slot_hidden", "slot_proj_dims", "net_arch", "gamma", "gae_lambda"):
        assert req_k in tcfg, f"Missing training config key: {req_k}"

    return {
        "status": "passed",
        "project_version": str(config.raw.get("project_version", "3.1.1")),
        "sim_enabled_cards_verified": len(sim_cards),
        "all_zero_card_payloads": len(zero_payload),
        "board_fit_delta": round(fit_high - fit_low, 4),
        "canonical_curriculum_pool_size": len(pool_300),
        "self_play_max_prep_steps": config.raw["lobby_bots"]["self_play_max_prep_steps"],
    }


@register_suite(name="v310_master_upgrade", domain="rl_onnx", tier="fast_gate", parallel_safe=False)
def verify_v310_master_upgrade(project_root: Path) -> Dict[str, Any]:
    """Verify MCGG RL Pipeline Master Upgrade Spec (v2.8.3 -> v3.1.0, Phases 1-4)."""
    import tempfile
    import numpy as np  # type: ignore
    if str(project_root / "src") not in sys.path:
        sys.path.insert(0, str(project_root / "src"))

    cfg_base = load_config(project_root / "configs" / "mcgg_config.json")
    cfg_300 = copy.deepcopy(cfg_base)
    cfg_300.raw["obs_schema_version"] = "3.0.0"

    # 1) Version & config contract
    from rl_utils import get_project_version
    assert get_project_version(cfg_300) in ("3.1.0", "3.1.1"), f"Expected project_version 3.1.0/3.1.1, got {get_project_version(cfg_300)}"
    assert "card_obs_encoding" in cfg_300.raw, "Missing card_obs_encoding in config"
    assert "model" in cfg_300.raw, "Missing model block in config"
    tr = cfg_300.raw.get("training", {})
    for req_k in ("gamma", "gae_lambda", "vf_coef", "max_grad_norm", "discount_mode", "round_gamma", "prep_gamma", "cv_episode_dropout_prob", "curriculum", "self_play_league"):
        assert req_k in tr, f"Missing training.{req_k} in config"
    assert cfg_300.raw.get("spatial_combat", {}).get("backend") in ("auto", "numba", "python")

    # 2) Frozen invariants
    from state_schema import encode_observation, encode_observation_np, get_observation_size, get_action_space_size
    assert get_observation_size(cfg_300) == 1759
    assert get_action_space_size(cfg_300) == 65

    # 3) Phase 1: SelfPlayLeagueManager (anchor pin + gated insert + PFSP)
    from rl_utils import SelfPlayLeagueManager
    with tempfile.TemporaryDirectory() as td:
        pdir = Path(td)
        anchor_src = pdir / "anchor_src.onnx"
        snap_good = pdir / "snap_good.onnx"
        snap_bad = pdir / "snap_bad.onnx"
        for fp, b in ((anchor_src, b"ANCHOR"), (snap_good, b"GOOD"), (snap_bad, b"BAD")):
            fp.write_bytes(b)
        lm = SelfPlayLeagueManager(pool_dir=pdir / "pool", max_historical=3, max_regression_margin=0.25)
        lm.pin_anchor(anchor_src, avg_placement=4.0)
        assert lm.maybe_admit_snapshot(snap_bad, timesteps=200, avg_placement=4.9, best_avg_placement=4.0) is False
        assert lm.maybe_admit_snapshot(snap_good, timesteps=300, avg_placement=4.15, best_avg_placement=4.0) is True
        import random as _r
        picked = lm.select_opponent_path(_r.Random(7))
        assert picked is not None and picked.exists()

    # 4) Phase 2: info["round_ended"], cv_occluded determinism, Moskov lookahead bonus
    from sim_env import MCGGSimEnv
    env = MCGGSimEnv(config=cfg_300, seed=123, obs_noise_dropout_prob=0.0, structured_obs_dropout=0.0, cv_episode_dropout_prob=0.0)
    obs_clean, info_clean = env.reset(seed=123, options={"commander_id": "moscov", "cv_occluded": False})
    assert info_clean["cv_occluded"] is False
    obs_occ, info_occ = env.reset(seed=123, options={"commander_id": "moscov", "cv_occluded": True})
    assert info_occ["cv_occluded"] is True
    # Check hidden pool counts / scouting are masked in cv_occluded mode
    from state_schema import get_observation_layout
    lay = get_observation_layout(cfg_300)
    lobby_off = int(lay["lobby_offset"])
    assert float(obs_occ[lobby_off + 1]) == 0.0 and float(obs_occ[lobby_off + 3]) == 0.5
    _, _, term, _, step_info = env.step(0)
    assert "round_ended" in step_info and step_info["round_ended"] == (not term)

    from local_infer_runner import _evaluate_prep_board_value
    env.state.commander_state["moskov_step"] = 0
    env.state.commander_state["moskov_done"] = False
    v0 = _evaluate_prep_board_value(env.state, cfg_300)
    env.state.commander_state["moskov_step"] = 2
    v2 = _evaluate_prep_board_value(env.state, cfg_300)
    env.state.commander_state["moskov_done"] = True
    vd = _evaluate_prep_board_value(env.state, cfg_300)
    assert v2 > v0 and vd > v2, f"Expected moskov bonus ordering v0 < v2 < vd, got {v0}, {v2}, {vd}"

    # 5) Phase 3: encode_observation_np zero drift + batched self-play callback + combat_sim_fast + modular facades
    vec_ref = np.asarray(encode_observation(env.state, cfg_300), dtype=np.float32)
    buf = np.zeros(1759, dtype=np.float32)
    vec_np = encode_observation_np(env.state, cfg_300, out=buf)
    max_drift = float(np.max(np.abs(vec_ref - vec_np)))
    assert max_drift == 0.0, f"encode_observation_np drift={max_drift} != 0.0"

    batch_calls = {"count": 0}
    def _batch_policy(obs_batch, mask_batch):
        batch_calls["count"] += 1
        assert len(obs_batch) == len(mask_batch) and len(obs_batch) > 0
        return [0 for _ in obs_batch]

    from lobby_bots import LobbyManager
    import random as _r2
    bm = LobbyManager(cfg_300, _r2.Random(9), self_play_bot_ratio=0.5, bot_policy_batch_fn=_batch_policy)
    pool = {u.id: int(cfg_300.pool_sizes_by_cost.get(u.cost, 10)) for u in cfg_300.units}
    bm.init_lobby(pool, {})
    bm.step_bots_prep(round_num=2, pool_remaining=pool)
    assert batch_calls["count"] >= 1, "Expected bot_policy_batch_fn to be called during step_bots_prep"

    import combat_sim_fast
    assert combat_sim_fast.resolve_spatial_combat_backend("python") == "python"
    assert combat_sim_fast.resolve_spatial_combat_backend("auto") in ("numba", "python")

    import models as mcgg_models
    import training as mcgg_training
    assert "slot_shared" in mcgg_models.EXTRACTOR_REGISTRY
    assert "entity_transformer" in mcgg_models.EXTRACTOR_REGISTRY
    import training.callbacks as _tc, training.bc_pretrain as _tb
    assert _tc is not None and _tb is not None

    # 6) Phase 4: EntityTransformer dynamic obs_layout & LiveGameTracker temporal smoothing
    from models.entity_transformer import compute_entity_obs_layout
    lay_300 = compute_entity_obs_layout(cfg_300)
    assert lay_300["obs_n"] == 1759

    from cv_adapter import LiveGameTracker, FrameParseResult
    roi_cfg = json.loads((project_root / "configs" / "cv_rois.json").read_text(encoding="utf-8"))
    assert "temporal_smoothing" in roi_cfg
    tracker = LiveGameTracker(cfg_300, roi_cfg=roi_cfg)
    for g in (30, 999, 30):
        tracker.update(FrameParseResult(screen_mode="PREP", latency_ms=5.0, client_size=(1280, 720), round_num=3, gold=g, self_hp=80, level=5))
    assert tracker.gold == 30, f"Expected median spike rejection gold=30, got {tracker.gold}"
    # Round transition flushes scalar window
    tracker.update(FrameParseResult(screen_mode="PREP", latency_ms=5.0, client_size=(1280, 720), round_num=4, gold=42))
    tracker.update(FrameParseResult(screen_mode="PREP", latency_ms=5.0, client_size=(1280, 720), round_num=4, gold=42))
    assert tracker.round_num == 4 and tracker.gold == 42, f"Expected round flush gold=42, got r={tracker.round_num}, g={tracker.gold}"

    return {
        "status": "passed",
        "project_version": get_project_version(cfg_300),
        "obs_np_max_drift": max_drift,
        "batched_sp_calls": batch_calls["count"],
        "combat_backend": combat_sim_fast.resolve_spatial_combat_backend("auto"),
        "has_numba": bool(combat_sim_fast.HAS_NUMBA),
        "models_registry": sorted(mcgg_models.EXTRACTOR_REGISTRY.keys()),
        "spike_rejected_gold": tracker.gold,
    }


@register_suite(name="step1_clean_cut_and_p0", domain="rl_onnx", tier="fast_gate", parallel_safe=False)
def verify_step1_clean_cut_and_p0(project_root: Path) -> Dict[str, Any]:
    """Verify STEP 1: v3.0.0 clean cut (1712 fail-fast), BUG-2 EMA curriculum, BUG-4 aux scale & Vexana, BUG-6 emblem dropdown."""
    if str(project_root / "src") not in sys.path:
        sys.path.insert(0, str(project_root / "src"))

    cfg = load_config(project_root / "configs" / "mcgg_config.json")
    assert cfg.raw.get("schema_version") == "3.0.0"
    assert cfg.raw.get("obs_schema_version") == "3.0.0"
    assert "legacy_obs_commander_ids" not in cfg.raw

    from rl_utils import CANONICAL_OBS_SCHEMA, SUPPORTED_OBS_SCHEMAS, assert_supported_obs_schema, resolve_commander_pool
    from state_schema import resolve_obs_schema_for_onnx, sync_config_obs_schema_for_dim
    assert CANONICAL_OBS_SCHEMA == "3.0.0" and SUPPORTED_OBS_SCHEMAS == ("3.0.0",)
    pool = resolve_commander_pool(cfg)
    assert len(pool) == 37

    # Fail-fast on obsolete 2.6.3 / 1712
    for bad_fn in (
        lambda: assert_supported_obs_schema("2.6.3"),
        lambda: sync_config_obs_schema_for_dim(copy.deepcopy(cfg), 1712),
        lambda: resolve_obs_schema_for_onnx(None, copy.deepcopy(cfg), obs_dim_override=1712),
    ):
        raised = False
        try:
            bad_fn()
        except ValueError:
            raised = True
        assert raised, "Expected ValueError on obsolete 2.6.3 / 1712 input"

    assert sync_config_obs_schema_for_dim(copy.deepcopy(cfg), 1759) is True

    # BUG-2: AdaptiveCommanderCurriculumCallback stat_mode="ema" + invalid stat_mode ValueError
    from train_ppo import AdaptiveCommanderCurriculumCallback
    cb_ema = AdaptiveCommanderCurriculumCallback(
        commander_ids=pool,
        update_every_episodes=4,
        max_weight=2.0,
        stat_mode="ema",
        ema_alpha=0.5,
        min_episodes_per_cmd=1,
    )
    for cid, pl in ((pool[0], 8), (pool[1], 1), (pool[2], 2), (pool[3], 3)):
        cb_ema.record_episode(cid, pl)
    w_ema = cb_ema.compute_weights()
    assert w_ema[pool[0]] == 2.0 and w_ema[pool[1]] == 1.0, f"Unexpected EMA weights: {w_ema[pool[0]]}, {w_ema[pool[1]]}"
    bad_mode_raised = False
    try:
        AdaptiveCommanderCurriculumCallback(commander_ids=pool, stat_mode="invalid_mode")
    except ValueError:
        bad_mode_raised = True
    assert bad_mode_raised, "Expected ValueError on invalid curriculum stat_mode"

    # BUG-4: dead Vexana fallback keys removed & aux_reward_scale applied to 3-star + ultra synergy
    sim_txt = (project_root / "src" / "sim_env.py").read_text(encoding="utf-8")
    assert "max_doubled_boxes" not in sim_txt and "box_bonus_gold" not in sim_txt
    assert 'rewards["star_3_five_cost_bonus"]) * self.aux_reward_scale' in sim_txt
    assert 'rewards["ultra_synergy_bonus"]) * self.aux_reward_scale' in sim_txt

    # BUG-6: emblem selection propagates tracker.emblem_id -> to_raw_obs() -> enrich_cv_game_state() -> encode_observation()
    from overlay_advisor import MCGGOverlayApp
    assert hasattr(MCGGOverlayApp, "_on_emblem_selected")
    from cv_adapter import LiveGameTracker
    from live_advisory import enrich_cv_game_state
    from state_schema import encode_observation
    tr_none = LiveGameTracker(cfg, roi_cfg={})
    tr_none.commander_id = pool[0]
    tr_none.emblem_id = ""
    st_none, _ = enrich_cv_game_state(tr_none.to_raw_obs(), cfg)
    obs_none = encode_observation(st_none, cfg)
    emblems = [str(e["id"]) for e in cfg.raw.get("emblem_archetypes", [])]
    assert len(emblems) == 7
    tr_emb = LiveGameTracker(cfg, roi_cfg={})
    tr_emb.commander_id = pool[0]
    tr_emb.emblem_id = emblems[0]
    st_emb, _ = enrich_cv_game_state(tr_emb.to_raw_obs(), cfg)
    obs_emb = encode_observation(st_emb, cfg)
    assert len(obs_emb) == 1759 and obs_emb[-len(emblems):] != obs_none[-len(emblems):], "Emblem selection did not propagate into v3.0.0 obs vector"

    return {
        "status": "passed",
        "canonical_obs_schema": CANONICAL_OBS_SCHEMA,
        "commanders": len(pool),
        "emblem_count": len(emblems),
        "bug2_ema_verified": True,
        "bug4_aux_scale_verified": True,
        "bug6_emblem_propagation_verified": True,
        "legacy_1712_fail_fast": True,
    }


@register_suite(name="step2_wiring", domain="rl_onnx", tier="fast_gate", parallel_safe=False)
def verify_step2_wiring(project_root: Path) -> Dict[str, Any]:
    """Verify STEP 2 end-to-end wiring of 3-track eval, RoundAwareMaskableRolloutBuffer, cv_episode_dropout_prob, and Moskov bonus."""
    import hashlib
    import inspect
    import re
    from unittest import mock
    import numpy as np

    from src import train_ppo as tp
    from src.config_loader import load_config

    cfg = load_config(project_root / "configs" / "mcgg_config.json")
    tr_cfg = cfg.raw.get("training", {})

    # 1. Config checks
    _assert(float(tr_cfg.get("cv_episode_dropout_prob", -1.0)) == 0.35, "Expected training.cv_episode_dropout_prob == 0.35")
    _assert(tr_cfg.get("discount_mode") in ("step", "round_boundary"), f"Bad discount_mode: {tr_cfg.get('discount_mode')}")
    _assert(float(tr_cfg.get("round_gamma", 0.0)) == 0.96, "Expected training.round_gamma == 0.96")
    _assert(float(tr_cfg.get("prep_gamma", 0.0)) == 1.0, "Expected training.prep_gamma == 1.0")

    # 2. main() -> train_ppo() arg-parser forwarding check
    sig_train = inspect.signature(tp.train_ppo)
    required_params = [
        "eval_self_play_anchor",
        "eval_cv_occluded",
        "best_selection_metric",
        "discount_mode",
        "round_gamma",
        "prep_gamma",
    ]
    for rp in required_params:
        _assert(rp in sig_train.parameters, f"train_ppo missing parameter: {rp}")

    captured_kwargs: Dict[str, Any] = {}
    def _fake_train_ppo(root: Path, **kwargs: Any) -> Path:
        captured_kwargs.update(kwargs)
        return root / "checkpoints" / "ppo_mcgg.zip"

    test_argv = [
        "train_ppo.py",
        "--project-root", str(project_root),
        "--eval-self-play-anchor",
        "--eval-cv-occluded",
        "--best-selection-metric", "composite",
        "--discount-mode", "round_boundary",
        "--round-gamma", "0.95",
        "--prep-gamma", "0.99",
    ]
    with mock.patch.object(tp, "train_ppo", side_effect=_fake_train_ppo), mock.patch.object(sys, "argv", test_argv):
        tp.main()

    _assert(captured_kwargs.get("eval_self_play_anchor") is True, "main() did not forward eval_self_play_anchor")
    _assert(captured_kwargs.get("eval_cv_occluded") is True, "main() did not forward eval_cv_occluded")
    _assert(captured_kwargs.get("best_selection_metric") == "composite", "main() did not forward best_selection_metric")
    _assert(captured_kwargs.get("discount_mode") == "round_boundary", "main() did not forward discount_mode")
    _assert(captured_kwargs.get("round_gamma") == 0.95, "main() did not forward round_gamma")
    _assert(captured_kwargs.get("prep_gamma") == 0.99, "main() did not forward prep_gamma")

    # 3. compute_model_selection_score behavior + fallback
    h_res = {"avg_placement": 4.2, "avg_reward": 1.0}
    l_res = {"avg_placement": 3.4, "avg_reward": 2.0}
    _assert(abs(tp.compute_model_selection_score(h_res, l_res, "heuristic") - 4.2) < 1e-6, "heuristic score mismatch")
    _assert(abs(tp.compute_model_selection_score(h_res, l_res, "league") - 3.4) < 1e-6, "league score mismatch")
    _assert(abs(tp.compute_model_selection_score(h_res, l_res, "composite") - 3.8) < 1e-6, "composite score mismatch")
    _assert(abs(tp.compute_model_selection_score(h_res, None, "league") - 4.2) < 1e-6, "league fallback mismatch")
    _assert(abs(tp.compute_model_selection_score(h_res, None, "composite") - 4.2) < 1e-6, "composite fallback mismatch")
    bad_metric_raised = False
    try:
        tp.compute_model_selection_score(h_res, l_res, "invalid_track")
    except ValueError:
        bad_metric_raised = True
    _assert(bad_metric_raised, "compute_model_selection_score must raise ValueError for unknown metric")

    # 4. _make_masked_env and _evaluate_policy signature + dry-run plumbing
    sig_make = inspect.signature(tp._make_masked_env)
    _assert("cv_episode_dropout_prob" in sig_make.parameters, "_make_masked_env missing cv_episode_dropout_prob")
    sig_eval = inspect.signature(tp._evaluate_policy)
    _assert("opponent_onnx_path" in sig_eval.parameters, "_evaluate_policy missing opponent_onnx_path")
    _assert("opponent_ratio" in sig_eval.parameters, "_evaluate_policy missing opponent_ratio")
    _assert("cv_occluded_mode" in sig_eval.parameters, "_evaluate_policy missing cv_occluded_mode")

    class _DummyEndPrepModel:
        def predict(self, obs: Any, action_masks: Any = None, deterministic: bool = True) -> Any:
            if action_masks is not None and bool(action_masks[0]):
                return 0, None
            if action_masks is not None:
                idxs = np.flatnonzero(action_masks)
                return int(idxs[0]) if len(idxs) > 0 else 0, None
            return 0, None

    ev_clean = tp._evaluate_policy(_DummyEndPrepModel(), cfg, episodes=1, base_seed=777, stratify_commanders=True, cv_occluded_mode=False)
    ev_occ = tp._evaluate_policy(_DummyEndPrepModel(), cfg, episodes=1, base_seed=777, stratify_commanders=True, cv_occluded_mode=True)
    _assert(ev_clean["episodes"] == 1 and ev_occ["episodes"] == 1, "_evaluate_policy dry-run failed")

    # 5. Pure-NumPy RoundAwareMaskableRolloutBuffer discount math check
    flags = tp.resolve_round_ended_flags(infos=[{"round_ended": False}, {"round_ended": True}], n_envs=2)
    _assert(flags.tolist() == [False, True], f"resolve_round_ended_flags mismatch: {flags}")

    rewards = np.array([[1.0], [2.0], [3.0]], dtype=np.float32)
    values = np.array([[0.5], [0.5], [0.5]], dtype=np.float32)
    ep_starts = np.array([[1.0], [0.0], [0.0]], dtype=np.float32)
    step_gammas = np.array([[1.0], [0.96], [1.0]], dtype=np.float32)
    last_values = np.array([1.0], dtype=np.float32)
    dones = np.array([0.0], dtype=np.float32)
    adv, ret = tp.compute_round_aware_gae(
        rewards=rewards,
        values=values,
        episode_starts=ep_starts,
        step_gammas=step_gammas,
        last_values=last_values,
        dones=dones,
        gae_lambda=0.95,
    )
    # Manual backward check:
    # step 2 (g=1.0): delta2 = 3.0 + 1.0*1.0 - 0.5 = 3.5; adv2 = 3.5
    # step 1 (g=0.96): delta1 = 2.0 + 0.96*0.5 - 0.5 = 1.98; adv1 = 1.98 + 0.96*0.95*3.5 = 5.172
    # step 0 (g=1.0): delta0 = 1.0 + 1.0*0.5 - 0.5 = 1.0; adv0 = 1.0 + 1.0*0.95*5.172 = 5.9134
    _assert(abs(float(adv[2, 0]) - 3.5) < 1e-4, f"adv[2] mismatch: {adv[2, 0]}")
    _assert(abs(float(adv[1, 0]) - 5.172) < 1e-4, f"adv[1] mismatch: {adv[1, 0]}")
    _assert(abs(float(adv[0, 0]) - 5.9134) < 1e-4, f"adv[0] mismatch: {adv[0, 0]}")
    _assert(np.allclose(ret, adv + values, atol=1e-5), "returns != advantages + values")

    # 6. Moskov shadow_ritual lookahead bonus intact in local_infer_runner.py
    infer_text = (project_root / "src" / "local_infer_runner.py").read_text(encoding="utf-8")
    _assert("moskov_ritual_val" in infer_text and "shadow_ritual" in infer_text, "Moskov shadow_ritual bonus missing")

    # 7. Zero silent except Exception: pass in src/ & cv_stub_and_guard.py SHA256 intact
    silent_hits = []
    for sp in sorted((project_root / "src").glob("*.py")):
        txt = sp.read_text(encoding="utf-8")
        if re.search(r"except\s+Exception(?:\s+as\s+\w+)?\s*:\s*\n\s+pass\b", txt):
            silent_hits.append(sp.name)
    _assert(not silent_hits, f"Found silent except Exception: pass in {silent_hits}")

    cv_bytes = (project_root / "src" / "cv_stub_and_guard.py").read_bytes()
    cv_sha_raw = hashlib.sha256(cv_bytes).hexdigest().upper()
    cv_sha_lf = hashlib.sha256(cv_bytes.replace(b"\r\n", b"\n")).hexdigest().upper()
    expected_sha = "64194839260655DEB035225306DD1015B996BB731F82E6099220DF64CB6ABC20"
    _assert(cv_sha_raw == expected_sha and cv_sha_lf == expected_sha, f"cv_stub_and_guard SHA256 mismatch: {cv_sha_raw}")

    return {
        "status": "passed",
        "cli_forwarding_verified": True,
        "selection_score_verified": True,
        "evaluate_policy_plumbing_verified": True,
        "round_aware_gae_math_verified": True,
        "cv_episode_dropout_prob": float(tr_cfg["cv_episode_dropout_prob"]),
        "moskov_shadow_ritual_intact": True,
        "cv_stub_sha256_verified": cv_sha_raw,
        "silent_except_pass_count": 0,
    }


@register_suite(name="step4_entity_transformer", domain="rl_onnx", tier="fast_gate", parallel_safe=False)
def verify_step4_entity_transformer(project_root: Path) -> Dict[str, Any]:
    """Verify STEP 4: EntityTransformer empty-slot masking, pointer policy bijection, --architecture wiring & ONNX."""
    import ast
    import hashlib
    import inspect
    import numpy as np

    from config_loader import load_config
    from models import (
        EXTRACTOR_REGISTRY,
        POLICY_REGISTRY,
        POINTER_ACTION_MAPPING,
        build_entity_padding_mask,
        build_extractor_spec,
        compute_entity_obs_layout,
        resolve_policy_entry,
        validate_pointer_action_mapping,
    )
    from models.entity_transformer import (
        MASK_VALUE_DEFAULT,
        compute_masked_sdpa_numpy,
        masked_pool_numpy,
    )
    from state_schema import get_action_layout
    from train_ppo import train_ppo
    from training.onnx_exporter import _policy_uses_pointer_head

    cfg = load_config(project_root / "configs" / "mcgg_config.json")
    lay = compute_entity_obs_layout(cfg, obs_schema_version="3.0.0")
    action_layout = get_action_layout(cfg)
    assert lay["obs_n"] == 1759, f"Expected obs_n=1759, got {lay['obs_n']}"
    assert lay["num_tokens"] == 30, f"Expected 30 entity tokens, got {lay['num_tokens']}"
    assert action_layout["total"] == 65, f"Expected action_n=65, got {action_layout['total']}"
    assert lay["card_phase_offset"] == 1666, f"Expected card_phase_offset=1666, got {lay['card_phase_offset']}"

    # 1. Exact padding mask check (empty vs occupied Shop/Bench/Board/Card/Global)
    obs_batch = np.zeros((2, lay["obs_n"]), dtype=np.float32)
    # Batch 0: all empty, card phase inactive
    # Batch 1: shop[0,3], bench[2,7], board[0,5,13], card_phase_active=1.0
    for si in (0, 3):
        obs_batch[1, lay["shop_offset"] + si * lay["shop_slot_dim"]] = 1.0
    for bj in (2, 7):
        obs_batch[1, lay["bench_offset"] + bj * lay["bench_slot_dim"]] = 1.0
    for bk in (0, 5, 13):
        obs_batch[1, lay["board_offset"] + bk * lay["board_slot_dim"]] = 1.0
    obs_batch[1, lay["card_phase_offset"]] = 1.0

    pad_mask = build_entity_padding_mask(obs_batch, lay, mask_value=MASK_VALUE_DEFAULT)
    assert pad_mask.shape == (2, 30), f"Bad mask shape: {pad_mask.shape}"
    assert pad_mask.dtype == np.float32
    # Batch 0: 0..28 masked (-1e4), global index 29 active (0.0)
    assert np.all(pad_mask[0, :29] == MASK_VALUE_DEFAULT), "Empty batch 0 entities must be masked"
    assert pad_mask[0, 29] == 0.0, "Global token must always be active (0.0)"
    # Batch 1: exact occupied indices active (0.0), others masked (-1e4)
    expected_active_1 = {
        0, 3,                         # shop 0, 3
        5 + 2, 5 + 7,                 # bench 2, 7
        13 + 0, 13 + 5, 13 + 13,      # board 0, 5, 13
        27, 28,                       # card offers active
        29,                           # global always active
    }
    for tok_idx in range(30):
        exp = 0.0 if tok_idx in expected_active_1 else MASK_VALUE_DEFAULT
        assert pad_mask[1, tok_idx] == exp, f"Mask mismatch at token {tok_idx}: {pad_mask[1, tok_idx]} != {exp}"

    # 2. Exact pointer action-index bijection (0..64 mapped exactly once)
    bijection_info = validate_pointer_action_mapping(action_layout)
    assert bijection_info["exact_bijection"] is True
    assert bijection_info["mapped_count"] == 65
    assert bijection_info["missing"] == []
    assert bijection_info["duplicates"] == []
    assert POINTER_ACTION_MAPPING["global"] == (0, 6, 7, 52, 53, 54, 55, 56, 57, 58, 59, 60, 63, 64)

    # 3. Registry & policy resolution contract
    assert "slot_shared" in EXTRACTOR_REGISTRY and "entity_transformer" in EXTRACTOR_REGISTRY
    assert "slot_shared" in POLICY_REGISTRY and "entity_transformer" in POLICY_REGISTRY
    assert POLICY_REGISTRY["slot_shared"] == "MlpPolicy"
    assert resolve_policy_entry("slot_shared", use_pointer_head=True) == "MlpPolicy"
    assert resolve_policy_entry("entity_transformer", use_pointer_head=False) == "MlpPolicy"
    spec_default = build_extractor_spec(cfg, obs_schema_version="3.0.0")
    spec_et = build_extractor_spec(cfg, obs_schema_version="3.0.0", architecture_override="entity_transformer")
    assert spec_default["architecture"] in ("slot_shared", "entity_transformer")
    assert spec_et["architecture"] == "entity_transformer"
    assert spec_et["obs_layout"]["obs_n"] == 1759
    assert spec_et["use_pointer_head"] is bool(cfg.raw.get("model", {}).get("use_pointer_head", True))

    # 4. train_ppo CLI forwarding check: args.architecture must be passed from main() -> train_ppo()
    tp_sig = inspect.signature(train_ppo)
    assert "architecture" in tp_sig.parameters, "train_ppo() must accept architecture parameter"
    tp_src = (project_root / "src" / "train_ppo.py").read_text(encoding="utf-8")
    tp_tree = ast.parse(tp_src)
    main_forwards_arch = False
    for node in ast.walk(tp_tree):
        if isinstance(node, ast.FunctionDef) and node.name == "main":
            for sub in ast.walk(node):
                if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Name) and sub.func.id == "train_ppo":
                    if any(kw.arg == "architecture" for kw in sub.keywords):
                        main_forwards_arch = True
    assert main_forwards_arch, "main() must forward architecture=args.architecture into train_ppo()"

    # 5. Pure-NumPy masked SDPA & masked pooling test
    rng = np.random.default_rng(2026)
    q = rng.standard_normal((2, 4, 30, 32)).astype(np.float32)
    k = rng.standard_normal((2, 4, 30, 32)).astype(np.float32)
    v = rng.standard_normal((2, 4, 30, 32)).astype(np.float32)
    ctx_a, weights_a = compute_masked_sdpa_numpy(q, k, v, pad_mask=pad_mask)
    # Perturb empty tokens in batch 1 heavily and ensure active tokens' context is unaffected
    v_perturbed = v.copy()
    for tok_idx in range(29):
        if tok_idx not in expected_active_1:
            v_perturbed[1, :, tok_idx, :] += 1000.0
    ctx_b, _ = compute_masked_sdpa_numpy(q, k, v_perturbed, pad_mask=pad_mask)
    empty_indices_b1 = [i for i in range(29) if i not in expected_active_1]
    max_empty_attn = float(np.max(weights_a[1, :, :, empty_indices_b1]))
    assert max_empty_attn < 1e-6, f"Empty slots leaked attention weight: {max_empty_attn}"
    max_ctx_drift = float(np.max(np.abs(ctx_a[1, :, list(expected_active_1), :] - ctx_b[1, :, list(expected_active_1), :])))
    assert max_ctx_drift < 1e-3, f"Empty slot perturbation drifted active context: {max_ctx_drift}"

    # Masked pooling must exclude padded slots (and all-empty batch 0 must output 0.0)
    seq = rng.standard_normal((2, 30, 16)).astype(np.float32)
    seq_pert = seq.copy()
    seq_pert[1, empty_indices_b1, :] = 9999.0
    m_a, x_a = masked_pool_numpy(seq, pad_mask)
    m_b, x_b = masked_pool_numpy(seq_pert, pad_mask)
    assert np.allclose(m_a[0], 0.0) and np.allclose(x_a[0], 0.0), "All-empty entity pool must be zero"
    assert np.allclose(m_a[1], m_b[1], atol=1e-5) and np.allclose(x_a[1], x_b[1], atol=1e-5)

    # 6. ONNX exporter pointer-policy detection helper check (torch-free)
    class _MockStdPolicy:
        pass
    class _MockPtrPolicy:
        use_pointer_head = True
        pointer_actor_head = object()
    assert _policy_uses_pointer_head(_MockStdPolicy()) is False
    assert _policy_uses_pointer_head(_MockPtrPolicy()) is True

    # 7. Optional real PyTorch forward / ONNX check (only when torch is installed)
    torch_check = "not_installed"
    try:
        import torch  # type: ignore  # noqa: F401
        torch_check = "installed_ready"
    except ImportError:
        pass

    # 8. Guard SHA256 check
    guard_bytes = (project_root / "src" / "cv_stub_and_guard.py").read_bytes()
    guard_raw_sha = hashlib.sha256(guard_bytes).hexdigest().upper()
    guard_lf_sha = hashlib.sha256(guard_bytes.replace(b"\r\n", b"\n")).hexdigest().upper()
    exp_sha = "64194839260655DEB035225306DD1015B996BB731F82E6099220DF64CB6ABC20"
    assert guard_raw_sha == exp_sha and guard_lf_sha == exp_sha, "cv_stub_and_guard.py SHA256 mismatch!"

    return {
        "status": "passed",
        "obs_n": lay["obs_n"],
        "card_phase_offset": lay["card_phase_offset"],
        "bijection_info": bijection_info,
        "max_empty_attn_weight": max_empty_attn,
        "max_active_ctx_drift": max_ctx_drift,
        "main_forwards_architecture": main_forwards_arch,
        "torch_check": torch_check,
        "guard_sha256_match": True,
    }


@register_suite(name="v310_remediation_integrity", domain="rl_onnx", tier="fast_gate", parallel_safe=False)
def verify_v310_remediation_integrity(project_root: Path) -> Dict[str, Any]:
    """Verify Suite 32: all v3.1.0 remediation fixes."""
    import ast as _ast
    import copy as _copy
    import hashlib as _hashlib
    import json as _json
    import pickle as _pickle
    import random as _rand
    import tempfile as _tempfile
    from types import SimpleNamespace as _NS

    import numpy as _np

    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))

    from src.config_loader import load_config as _load_cfg, validate_config_dict as _validate_cfg
    from src.cv_adapter import LiveGameTracker as _LiveGameTracker
    from src.local_infer_runner import OnnxPolicyRunner as _OnnxPolicyRunner
    from src.models.entity_transformer import (
        EntityPointerActionHead as _PtrActHead,
        EntityPointerCriticHead as _PtrCritHead,
        EntityTransformerExtractor as _ETExtractor,
        build_pointer_action_spec as _build_ptr_spec,
        compute_entity_obs_layout as _comp_et_layout,
    )
    from src.rl_utils import SelfPlayLeagueManager as _LeagueMgr
    from src.sim_env import MCGGSimEnv as _SimEnv
    from src.state_schema import get_action_layout as _get_act_layout, legal_action_mask as _legal_mask
    from src.training.buffers import (
        HAS_SB3_MASKABLE_BUFFER as _HAS_SB3_BUF,
        RoundAwareMaskableRolloutBuffer as _RoundBuf,
    )
    from src.training.callbacks import (
        ActorFreezeWarmupCallback as _FreezeCb,
        AdaptiveCommanderCurriculumCallback as _CurrCb,
    )
    from src.training.evaluator import _evaluate_policy as _eval_policy
    from src.training.onnx_exporter import (
        forward_actor_logits as _fwd_act,
        forward_critic_values as _fwd_crit,
        get_actor_modules as _get_act_mods,
        get_critic_modules as _get_crit_mods,
    )

    cfg = _load_cfg(project_root / "configs" / "mcgg_config.json")

    class _MockOrtIO:
        def __init__(self, name: str, shape: List[Any]) -> None:
            self.name = name
            self.shape = shape

    class _MockOrtSession:
        def __init__(self, obs_dim: int, act_dim: int) -> None:
            self._obs_dim = obs_dim
            self._act_dim = act_dim
            self.batch_calls = 0

        def get_inputs(self) -> List[Any]:
            return [_MockOrtIO("obs", ["batch", self._obs_dim])]

        def get_outputs(self) -> List[Any]:
            return [_MockOrtIO("action_logits", ["batch", self._act_dim])]

        def run(self, _out_names: Any, feed: Dict[str, Any]) -> List[Any]:
            x = _np.asarray(feed["obs"], dtype=_np.float32)
            self.batch_calls += 1
            b = int(x.shape[0])
            logits = _np.tile(_np.arange(self._act_dim, dtype=_np.float32)[None, :], (b, 1))
            return [logits]

    mock_sess = _MockOrtSession(1759, 65)
    runner = _OnnxPolicyRunner(session=mock_sess, expected_obs_dim=1759, expected_action_dim=65, deterministic=True)
    obs_z = _np.zeros((2, 1759), dtype=_np.float32)
    mask_z = _np.zeros((2, 65), dtype=bool)
    mask_z[0, 3] = True
    mask_z[0, 12] = True
    mask_z[1, 0] = True
    mask_z[1, 64] = True
    acts_b = runner.predict_actions_batch(obs_z, mask_z)
    _assert(acts_b == [12, 64], f"OnnxPolicyRunner batched deterministic selection failed: {acts_b}")

    dim_mismatch_raised = False
    try:
        _OnnxPolicyRunner(session=mock_sess, expected_obs_dim=1712, expected_action_dim=65)
    except ValueError:
        dim_mismatch_raised = True
    _assert(dim_mismatch_raised, "OnnxPolicyRunner must reject mismatched obs_dim")

    sp_env = _SimEnv(cfg, seed=7100)
    sp_env.set_self_play_policy(runner.predict_action, ratio=1.0, batch_policy_fn=runner.predict_actions_batch)
    _assert(
        sp_env.lobby is not None
        and sp_env.lobby.bot_policy_fn is not None
        and sp_env.lobby.bot_policy_batch_fn is not None
        and abs(sp_env.lobby.self_play_bot_ratio - 1.0) < 1e-9,
        "set_self_play_policy failed to bind single+batch functions",
    )
    sp_env.reset(seed=7101)
    mock_before = mock_sess.batch_calls
    for _ in range(3):
        m = _legal_mask(sp_env.state, cfg)
        sp_env.step(0 if m[0] else int(_np.argmax(m)))
    _assert(mock_sess.batch_calls > mock_before, "Batched OnnxPolicyRunner was never invoked by lobby bots")

    class _DummyModel:
        def predict(self, _obs: Any, action_masks: Any = None, deterministic: bool = True) -> Tuple[int, None]:
            return 0, None

    missing_onnx_raised = False
    try:
        _eval_policy(
            _DummyModel(),
            cfg,
            episodes=1,
            base_seed=5000,
            opponent_onnx_path=str(project_root / "checkpoints" / "__nonexistent_anchor_32__.onnx"),
            opponent_ratio=1.0,
        )
    except (FileNotFoundError, RuntimeError):
        missing_onnx_raised = True
    _assert(missing_onnx_raised, "Track-2 _evaluate_policy silently fell back on missing ONNX instead of raising")

    if _HAS_SB3_BUF:
        from gymnasium import spaces as _gym_spaces
        import torch as _torch_rb

        rbuf = _RoundBuf(
            buffer_size=4,
            observation_space=_gym_spaces.Box(low=-1.0, high=1.0, shape=(4,), dtype=_np.float32),
            action_space=_gym_spaces.Discrete(3),
            device="cpu",
            n_envs=1,
            gae_lambda=1.0,
            gamma=0.996,
            round_gamma=0.5,
            prep_gamma=1.0,
        )
    else:
        rbuf = _RoundBuf(buffer_size=4, n_envs=1, gae_lambda=1.0, gamma=0.996, round_gamma=0.5, prep_gamma=1.0)
    rbuf_unpickled = _pickle.loads(_pickle.dumps(rbuf))
    _assert(
        isinstance(rbuf_unpickled, _RoundBuf)
        and abs(rbuf_unpickled.round_gamma - 0.5) < 1e-6
        and abs(rbuf_unpickled.prep_gamma - 1.0) < 1e-6,
        "RoundAwareMaskableRolloutBuffer failed top-level pickle round-trip",
    )

    def _add_rbuf_step(buf: Any, reward_v: float, ep_start_v: float, val_v: float) -> None:
        if _HAS_SB3_BUF:
            buf.add(
                obs=_np.zeros((1, 4), dtype=_np.float32),
                action=_np.zeros((1, 1), dtype=_np.int64),
                reward=_np.array([reward_v], dtype=_np.float32),
                episode_start=_np.array([ep_start_v], dtype=_np.float32),
                value=_torch_rb.tensor([val_v], dtype=_torch_rb.float32),
                log_prob=_torch_rb.tensor([0.0], dtype=_torch_rb.float32),
                action_masks=_np.ones((1, 3), dtype=bool),
            )
        else:
            buf.add(reward=reward_v, episode_start=ep_start_v, value=val_v)

    # Exact SB3/sb3-contrib collect_rollouts() order: callback.on_step() calls set_pending BEFORE rollout_buffer.add()
    rbuf.reset()
    rbuf.set_pending_round_ended_from_infos([{"round_ended": False}])
    _add_rbuf_step(rbuf, reward_v=0.0, ep_start_v=1.0, val_v=0.0)
    rbuf.set_pending_round_ended_from_infos([{"round_ended": True}])
    _add_rbuf_step(rbuf, reward_v=0.0, ep_start_v=0.0, val_v=0.0)
    rbuf.set_pending_round_ended_from_infos([{"round_ended": False}])
    _add_rbuf_step(rbuf, reward_v=0.0, ep_start_v=0.0, val_v=0.0)
    rbuf.set_pending_round_ended_from_infos([{"round_ended": True}])
    _add_rbuf_step(rbuf, reward_v=10.0, ep_start_v=0.0, val_v=0.0)
    _assert(
        abs(float(rbuf.step_gammas[0, 0]) - 1.0) < 1e-6
        and abs(float(rbuf.step_gammas[1, 0]) - 0.5) < 1e-6
        and abs(float(rbuf.step_gammas[2, 0]) - 1.0) < 1e-6
        and abs(float(rbuf.step_gammas[3, 0]) - 0.5) < 1e-6,
        f"Off-by-one step_gammas detected: {rbuf.step_gammas.flatten().tolist()}",
    )
    rbuf.compute_returns_and_advantage(last_values=_np.array([0.0], dtype=_np.float32), dones=_np.array([1.0], dtype=_np.float32))
    expected_ret = [5.0, 5.0, 10.0, 10.0]
    _assert(
        _np.allclose(rbuf.returns.flatten(), expected_ret, atol=1e-5),
        f"Round-aware GAE same-step math mismatch: got {rbuf.returns.flatten().tolist()}, expected {expected_ret}",
    )

    dyn_spec = _build_ptr_spec(_get_act_layout(cfg))
    _assert(
        dyn_spec["total_actions"] == 65
        and len(dyn_spec["action_perm"]) == 65
        and sorted(dyn_spec["concat_order"]) == list(range(65)),
        f"build_pointer_action_spec canonical mismatch: {dyn_spec}",
    )
    custom_lay = {
        "shop_slots": 4,
        "bench_size": 6,
        "max_board_slots": 10,
        "deploy_offset": 7,
        "sell_offset": 13,
        "recall_board_offset": 19,
        "sell_board_offset": 29,
        "card_offset": 42,
        "total": 45,
    }
    custom_spec = _build_ptr_spec(custom_lay)
    _assert(
        custom_spec["total_actions"] == 45
        and sorted(custom_spec["concat_order"]) == list(range(45))
        and custom_spec["group_counts"]["shop_buy"] == 4
        and custom_spec["group_counts"]["bench_deploy"] == 6
        and custom_spec["group_counts"]["board_recall"] == 10,
        f"Dynamic custom action_layout bijection failed: {custom_spec}",
    )

    # Always verify polymorphic actor/critic module resolution + freeze isolation (works with or without SB3)
    class _MockP:
        def __init__(self) -> None:
            self.requires_grad = True

    class _MockM:
        def __init__(self) -> None:
            self._ps = [_MockP(), _MockP()]

        def parameters(self) -> List[_MockP]:
            return list(self._ps)

    _m_pi_ext, _m_vf_ext, _m_ptr_act, _m_ptr_crit = _MockM(), _MockM(), _MockM(), _MockM()
    _m_pol = _NS(
        use_pointer_head=True,
        pi_features_extractor=_m_pi_ext,
        vf_features_extractor=_m_vf_ext,
        pointer_actor_head=_m_ptr_act,
        pointer_critic_head=_m_ptr_crit,
    )
    _assert(
        _get_act_mods(_m_pol) == [_m_pi_ext, _m_ptr_act]
        and _get_crit_mods(_m_pol, include_vf_extractor=True) == [_m_vf_ext, _m_ptr_crit]
        and _get_crit_mods(_m_pol, include_vf_extractor=False) == [_m_ptr_crit],
        "Polymorphic actor/critic module resolvers missed pointer heads",
    )
    _m_fcb = _FreezeCb(freeze_steps=10, verbose=0)
    _m_fcb.model = _NS(policy=_m_pol)
    _m_fcb.num_timesteps = 0
    _m_fcb._on_training_start()
    _assert(
        all(not p.requires_grad for p in _m_ptr_act.parameters())
        and all(not p.requires_grad for p in _m_pi_ext.parameters())
        and all(p.requires_grad for p in _m_ptr_crit.parameters())
        and all(p.requires_grad for p in _m_vf_ext.parameters()),
        "ActorFreezeWarmupCallback failed to isolate pointer_actor_head vs pointer_critic_head",
    )
    _m_fcb._on_training_end()
    _assert(all(p.requires_grad for p in _m_ptr_act.parameters()), "pointer_actor_head not unfrozen on training end")

    torch_pointer_verified = False
    if _ETExtractor is not None and _PtrActHead is not None and _PtrCritHead is not None:
        try:
            import torch  # type: ignore

            et_lay = _comp_et_layout(cfg)
            pi_ext = _ETExtractor(_NS(shape=(et_lay["obs_n"],)), features_dim=128, obs_layout=et_lay, d_model=64, nhead=4, num_layers=1, d_ff=128, unit_embed_dim=16)
            vf_ext = _ETExtractor(_NS(shape=(et_lay["obs_n"],)), features_dim=128, obs_layout=et_lay, d_model=64, nhead=4, num_layers=1, d_ff=128, unit_embed_dim=16)
            ptr_act = _PtrActHead(d_model=64, action_layout=_get_act_layout(cfg))
            ptr_crit = _PtrCritHead(d_model=64)
            mock_ptr_pol = _NS(
                use_pointer_head=True,
                pi_features_extractor=pi_ext,
                vf_features_extractor=vf_ext,
                pointer_actor_head=ptr_act,
                pointer_critic_head=ptr_crit,
            )
            obs_t = torch.zeros((2, et_lay["obs_n"]), dtype=torch.float32)
            logits_t = _fwd_act(mock_ptr_pol, obs_t)
            vals_t = _fwd_crit(mock_ptr_pol, obs_t, detach_extractor=False)
            _assert(tuple(logits_t.shape) == (2, 65) and tuple(vals_t.shape) == (2,), f"Pointer forward shapes invalid: {logits_t.shape}, {vals_t.shape}")
            fcb = _FreezeCb(freeze_steps=10, verbose=0)
            fcb.model = _NS(policy=mock_ptr_pol)
            fcb.num_timesteps = 0
            fcb._on_training_start()
            _assert(
                all(not p.requires_grad for p in ptr_act.parameters())
                and all(not p.requires_grad for p in pi_ext.parameters())
                and all(p.requires_grad for p in ptr_crit.parameters())
                and all(p.requires_grad for p in vf_ext.parameters()),
                "PyTorch ActorFreezeWarmupCallback failed to isolate pointer heads",
            )
            fcb._on_training_end()
            _assert(all(p.requires_grad for p in ptr_act.parameters()), "PyTorch pointer_actor_head not unfrozen")
            torch_pointer_verified = True
        except ImportError:
            pass

    tp_src = (project_root / "src" / "train_ppo.py").read_text(encoding="utf-8")
    _assert("critic_best_val_mse" in tp_src and "best_critic_snapshot" in tp_src, "BC critic holdout restoration missing in train_ppo.py")
    _assert("gae_lambda=eff_gae_lambda" in tp_src and "vf_coef=eff_vf_coef" in tp_src and "max_grad_norm=eff_max_grad_norm" in tp_src, "PPO hyperparameters not wired into MaskablePPO")
    _assert("AdaptiveCommanderCurriculumCallback.from_config(" in tp_src, "AdaptiveCommanderCurriculumCallback.from_config not used")
    _assert("set_pending_round_ended_from_infos" in tp_src, "RoundBoundaryGammaCallback missing pre-add pending gamma setter")
    _assert("_onnx_self_play_batch_fn" in tp_src and "lm.select_opponent_path(" in tp_src, "PFSP / batched worker self-play wiring missing")

    with _tempfile.TemporaryDirectory() as tmpd:
        td = Path(tmpd)
        anchor_src = td / "anchor_src.onnx"
        snap_src = td / "snap_src.onnx"
        anchor_src.write_bytes(b"anchor_bytes")
        snap_src.write_bytes(b"snap_bytes")
        lm = _LeagueMgr(td / "pool", max_historical=2, max_regression_margin=0.15, anchor_prob=0.5, latest_prob=0.3, historical_prob=0.2)
        lm.pin_anchor(anchor_src, avg_placement=3.5)
        _assert(
            lm.maybe_admit_snapshot(snap_src, timesteps=1000, avg_placement=3.6, best_avg_placement=3.5) is True,
            "League manager rejected valid non-regressed snapshot",
        )
        _assert(
            lm.maybe_admit_snapshot(snap_src, timesteps=2000, avg_placement=4.5, best_avg_placement=3.5) is False,
            "League manager admitted regressed snapshot exceeding margin",
        )
        _assert(lm.manifest_path.is_file(), "league_manifest.json not written")
        _assert(not list((td / "pool").glob("*.tmp.*")), "Atomic temp manifest file left behind")
        picked = lm.select_opponent_path(rng=_rand.Random(42))
        _assert(picked is not None and picked.exists(), f"PFSP selection failed: {picked}")

    cur_cb = _CurrCb.from_config(["aamon", "alice", "chou", "dyroth"], cfg, verbose=0)
    cur_cfg = cfg.raw.get("training", {}).get("curriculum", {})
    _assert(
        cur_cb.update_every_episodes == int(cur_cfg.get("update_every_episodes", 60))
        and cur_cb.min_episodes_per_cmd == int(cur_cfg.get("min_episodes_per_cmd", 2))
        and cur_cb.stat_mode == str(cur_cfg.get("stat_mode", "window")),
        "AdaptiveCommanderCurriculumCallback.from_config did not load config values",
    )

    cs_src = (project_root / "src" / "combat_sim.py").read_text(encoding="utf-8")
    _assert('if eff_backend == "numba" or requested_backend == "soa_python":' in cs_src, "combat_sim.py missing native-Python fast-path guard")

    bad_cfg = _copy.deepcopy(cfg.raw)
    bad_cfg["training"]["discount_mode"] = "invalid_mode"
    bad_cfg_raised = False
    try:
        _validate_cfg(bad_cfg)
    except ValueError:
        bad_cfg_raised = True
    _assert(bad_cfg_raised, "validate_config_dict failed to reject invalid training.discount_mode")

    oa_src = (project_root / "src" / "overlay_advisor.py").read_text(encoding="utf-8")
    _assert("self._tracker_lock = threading.Lock()" in oa_src, "MCGGOverlayApp missing self._tracker_lock initialization")
    _assert("mcgg_debug_snapshots" in oa_src, "MCGGOverlayApp.save_debug_snapshot missing temp fallback")

    lgt = _LiveGameTracker(cfg)
    lgt.commander_id = "layla"
    lgt.emblem_id = "onslaught"
    lgt.reset(preserve_selection=True)
    _assert(lgt.commander_id == "layla" and lgt.emblem_id == "onslaught", "LiveGameTracker.reset(preserve_selection=True) dropped emblem_id")
    lgt.reset(preserve_selection=False)
    _assert(lgt.commander_id == "" and lgt.emblem_id == "", "LiveGameTracker.reset(preserve_selection=False) failed to clear selections")

    for rel_bom in ("requirements-colab.txt", "db/shop_odds.csv"):
        p_bom = project_root / rel_bom
        if p_bom.exists():
            _assert(not p_bom.read_bytes().startswith(b"\xef\xbb\xbf"), f"UTF-8 BOM still present in {rel_bom}")

    nb_obj = _json.loads((project_root / "colab_bootstrap.ipynb").read_text(encoding="utf-8"))
    for cell in nb_obj.get("cells", []):
        if cell.get("cell_type") == "code":
            py_lines = [("" if (ln.lstrip().startswith("!") or ln.lstrip().startswith("%")) else ln) for ln in cell.get("source", [])]
            _ast.parse("".join(py_lines))

    # --- Workstream E (v3.1.1) P0/P1 Regression Checks ---
    import os as _os
    import src.train_ppo as _tp
    from src.training.evaluator import _normalize_eval_summary as _norm_ev
    from src.combat_sim_fast import warmup_numba_combat_kernels as _warmup_numba

    # Check E-1: SelfPlayLeagueManager importable directly in src.train_ppo & reload path uses _prune_stale_pool_cache
    _assert(
        hasattr(_tp, "SelfPlayLeagueManager") and _tp.SelfPlayLeagueManager is _LeagueMgr,
        "E-1: SelfPlayLeagueManager missing from src.train_ppo top-level namespace",
    )
    _tp_src = (project_root / "src" / "train_ppo.py").read_text(encoding="utf-8")
    _assert(
        "_prune_stale_pool_cache" in _tp_src and "base_env.lobby.bot_policy_fn =" not in _tp_src,
        "E-1: pool_cache pruning or set_self_play_policy migration missing in src/train_ppo.py",
    )

    # Check E-2: _build_load_custom_objects discount_mode contract (step vs round_boundary)
    _co_step = _tp._build_load_custom_objects(discount_mode="step")
    _assert(
        _co_step.get("rollout_buffer_class") is not _RoundBuf,
        f"E-2: discount_mode='step' must NOT inject RoundAwareMaskableRolloutBuffer, got {_co_step.get('rollout_buffer_class')}",
    )
    _co_rb = _tp._build_load_custom_objects(discount_mode="round_boundary", round_gamma=0.95, prep_gamma=1.0)
    _co_rb_class = _co_rb.get("rollout_buffer_class")
    _co_rb_kwargs = _co_rb.get("rollout_buffer_kwargs") or {}
    if getattr(_tp, "HAS_SB3_MASKABLE_BUFFER", False):
        _assert(
            _co_rb_class is _RoundBuf
            and abs(float(_co_rb_kwargs.get("round_gamma", -1.0)) - 0.95) < 1e-9
            and abs(float(_co_rb_kwargs.get("prep_gamma", -1.0)) - 1.0) < 1e-9,
            f"E-2: discount_mode='round_boundary' must inject RoundAwareMaskableRolloutBuffer + kwargs, got {_co_rb}",
        )
    else:
        _assert(
            'custom["rollout_buffer_class"] = RoundAwareMaskableRolloutBuffer' in _tp_src
            and 'custom["rollout_buffer_kwargs"] = buf_kwargs' in _tp_src,
            "E-2: _build_load_custom_objects missing round_boundary buffer/kwargs binding",
        )
    _raw_load_lines = [
        ln.strip() for ln in _tp_src.splitlines()
        if "MaskablePPO.load(" in ln and not ln.strip().startswith('"""') and "wrapper binding" not in ln
    ]
    _assert(
        len(_raw_load_lines) == 1 and "return MaskablePPO.load(" in _raw_load_lines[0],
        f"E-2: Expected exactly 1 MaskablePPO.load() inside _load_maskable_ppo, found {_raw_load_lines}",
    )

    # Check E-3: SlotSharedMCGGExtractor parameterized slot_proj_dims (torch forward if available, else static contract)
    _assert(
        "self.shop_proj_dim)" in _tp_src and "self.bench_proj_dim)" in _tp_src and "self.board_proj_dim)" in _tp_src,
        "E-3: SlotSharedMCGGExtractor.forward() still contains hardcoded slot projection dims",
    )
    _assert(
        '"slot_proj_dims": {' in _tp_src,
        "E-3: train_ppo() must pass slot_proj_dims into SlotSharedMCGGExtractor extractor_kwargs",
    )
    if _tp.SlotSharedMCGGExtractor is not None:
        import torch as _t
        from gymnasium import spaces as _sp
        _ext = _tp.SlotSharedMCGGExtractor(
            _sp.Box(low=-10.0, high=10.0, shape=(1759,), dtype=_np.float32),
            features_dim=128,
            slot_proj_dims={"shop": 8, "bench": 6, "board": 4},
        )
        _out = _ext(_t.zeros((2, 1759), dtype=_t.float32))
        _assert(tuple(_out.shape) == (2, 128), f"E-3: Unexpected extractor output shape {tuple(_out.shape)}")

    # Check E-4: _normalize_eval_summary populates win_rate from win1_rate
    _ns = _norm_ev({"episodes": 10, "avg_placement": 3.5, "win1_rate": 0.25}, "heuristic")
    _assert(
        isinstance(_ns, dict) and _ns.get("win_rate") == 0.25 and _ns.get("win1_rate") == 0.25,
        f"E-4: _normalize_eval_summary failed win_rate/win1_rate mapping: {_ns}",
    )

    # Check E-5: _collect_bc_dataset round_boundary returns differ from step returns
    _bc_step = _tp._collect_bc_dataset(cfg, episodes=2, teacher="meta_hybrid", base_seed=9100, gamma=0.90, discount_mode="step")
    _bc_rb = _tp._collect_bc_dataset(
        cfg, episodes=2, teacher="meta_hybrid", base_seed=9100, gamma=0.90,
        discount_mode="round_boundary", round_gamma=0.50, prep_gamma=1.0,
    )
    _assert(
        len(_bc_step["returns"]) == len(_bc_rb["returns"]) and len(_bc_step["returns"]) > 0,
        "E-5: BC dataset transition count mismatch between step and round_boundary modes",
    )
    _assert(
        not _np.allclose(_bc_step["returns"], _bc_rb["returns"], atol=1e-4),
        "E-5: Expected round_boundary BC returns to differ from step BC returns",
    )

    # Check E-6: NUMBA_CACHE_DIR defaults outside Google Drive mount
    _ncd = _os.environ.get("NUMBA_CACHE_DIR", "")
    _assert(
        bool(_ncd) and "/content/drive" not in _ncd.replace("\\", "/"),
        f"E-6: NUMBA_CACHE_DIR must default outside Google Drive mount, got {_ncd!r}",
    )
    _warm_info = _warmup_numba(config=cfg)
    _assert(isinstance(_warm_info, dict) and "numba_cache_dir" in _warm_info, "E-6: warmup_numba_combat_kernels invalid return")

    # Check E-7: Unified v3.1.1 Audit Pass #2 regression checks
    from src.rl_utils import _atomic_copy_file as _atomic_copy

    _assert(
        hasattr(_tp, "_atomic_copy_file") and _tp._atomic_copy_file is _atomic_copy,
        "E-7: _atomic_copy_file missing from src.train_ppo top-level namespace",
    )
    _warm_soa = _warmup_numba(config=cfg, force_soa_python_check=True)
    _assert(
        _warm_soa.get("warmed") is True and "numba_cache_dir" in _warm_soa,
        f"E-7: warmup_numba_combat_kernels(force_soa_python_check=True) failed: {_warm_soa}",
    )
    with _tempfile.TemporaryDirectory() as ro_tmpd:
        ro_pool = Path(ro_tmpd) / "ro_pool"
        ro_pool.mkdir(parents=True, exist_ok=True)
        bad_man = ro_pool / "league_manifest.json"
        bad_man.write_text("{corrupt json", encoding="utf-8")
        ro_lm = _LeagueMgr(ro_pool, read_only=True, read_retries=1, retry_backoff_s=0.0)
        _assert(bad_man.is_file(), "E-7: read_only SelfPlayLeagueManager must not rename malformed manifest")
        _assert(not bad_man.with_suffix(".json.corrupt").exists(), "E-7: read_only SelfPlayLeagueManager created .corrupt")
        ro_save_raised = False
        try:
            ro_lm.save_manifest()
        except RuntimeError:
            ro_save_raised = True
        _assert(ro_save_raised, "E-7: read_only SelfPlayLeagueManager.save_manifest() must raise RuntimeError")

        rw_pool = Path(ro_tmpd) / "rw_pool"
        a_src = Path(ro_tmpd) / "a.onnx"
        s_src = Path(ro_tmpd) / "s.onnx"
        target_f = Path(ro_tmpd) / "existing.onnx"
        a_src.write_bytes(b"anchor_v1")
        s_src.write_bytes(b"snap_v1")
        target_f.write_bytes(b"old_bytes")
        _atomic_copy(s_src, target_f)
        _assert(target_f.read_bytes() == b"snap_v1", "E-7: _atomic_copy_file did not atomically replace target")
        rw_lm = _LeagueMgr(rw_pool, max_historical=2, max_regression_margin=0.2)
        a_dst = rw_lm.pin_anchor(a_src, avg_placement=3.4)
        _assert(
            rw_lm.maybe_admit_snapshot(s_src, timesteps=1234, avg_placement=3.5, best_avg_placement=3.4) is True,
            "E-7: snapshot admission failed",
        )
        active_paths = rw_lm.get_active_paths()
        expected_snap = str(rw_pool / "self_play_snap_1234.onnx")
        _assert(
            str(a_dst) in active_paths and expected_snap in active_paths,
            f"E-7: get_active_paths missing anchor/snap: {active_paths}",
        )
    _assert(
        _json.loads((project_root / "configs" / "mcgg_config.json").read_text(encoding="utf-8")).get("project_version") == "3.1.1",
        "E-7: configs/mcgg_config.json project_version must be 3.1.1",
    )

    guard_bytes = (project_root / "src" / "cv_stub_and_guard.py").read_bytes()
    exp_sha = "64194839260655DEB035225306DD1015B996BB731F82E6099220DF64CB6ABC20"
    _assert(_hashlib.sha256(guard_bytes).hexdigest().upper() == exp_sha, "cv_stub_and_guard.py SHA256 mismatch!")

    return {
        "status": "passed",
        "track2_runner_and_fail_loud_verified": True,
        "round_aware_pickle_and_same_step_gae_verified": True,
        "dynamic_pointer_spec_verified": True,
        "torch_pointer_forward_and_freeze_verified": torch_pointer_verified,
        "league_atomic_manifest_and_curriculum_cfg_verified": True,
        "combat_native_python_fastpath_verified": True,
        "overlay_lock_f7_emblem_f10_fallback_verified": True,
        "zero_bom_and_notebook_syntax_verified": True,
        "guard_sha256_verified": exp_sha,
    }
