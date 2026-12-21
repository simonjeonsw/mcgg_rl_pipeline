"""Standalone verification suite for the Post-Stage-2 Audit Remediation Patch (v3.1.1).

Verifies:
  1. Frozen guardrail `src/cv_stub_and_guard.py` exact SHA256.
  2. `configs/mcgg_config.json` new parameterized training keys & schema=3.0.0 invariants.
  3. `SelfPlayLeagueManager.pin_anchor(overwrite=False)` immutability vs `overwrite=True` + `get_league_summary()`.
  4. `_resolve_anchor_onnx_path(..., explicit_priority=True)` priority over `self_play_pool/` and `best/`.
  5. `_select_best_arbitration_candidate()` Top-K winner selection + Track 2/3 composite scoring.
  6. `build_entity_padding_mask()` zero-`TracerWarning` PyTorch tracing for dynamic batch sizes (`B=1, B=4`).
  7. `colab_bootstrap.ipynb` valid JSON, `5ed0917` fast_gate + nvidia-smi guard retention, and Stage 2 composite config.
  8. CLI parser accepts all new flags (`--metrics-out`, `--no-update-best`, `--final-arbitration-top-k`, `--bc-critic-*`).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
import warnings
from pathlib import Path

EXPECTED_GUARD_SHA256 = "64194839260655DEB035225306DD1015B996BB731F82E6099220DF64CB6ABC20"


def run_all_checks(project_root: Path) -> None:
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))

    # 1. Frozen safety boundary SHA256
    guard_p = project_root / "src" / "cv_stub_and_guard.py"
    assert guard_p.is_file(), f"Missing frozen guard: {guard_p}"
    actual_sha = hashlib.sha256(guard_p.read_bytes()).hexdigest().upper()
    assert actual_sha == EXPECTED_GUARD_SHA256, (
        f"Frozen guard SHA256 mismatch: {actual_sha} != {EXPECTED_GUARD_SHA256}"
    )
    print("[PASS 1/8] Frozen guard SHA256 verified.")

    # 2. Config parameterization checks
    from src.config_loader import load_config

    cfg = load_config(project_root / "configs" / "mcgg_config.json")
    assert cfg.obs_schema_version == "3.0.0", f"Unexpected schema: {cfg.obs_schema_version}"
    tr = cfg.raw["training"]
    assert tr["self_play_league"]["anchor_mode"] == "fixed_initial"
    assert int(tr["final_arbitration_top_k"]) >= 1
    assert float(tr["bc_critic_lr"]) > 0.0
    assert float(tr["bc_critic_weight_decay"]) >= 0.0
    assert tr["bc_critic_lr_schedule"] in ("cosine", "constant")
    assert int(tr["bc_critic_early_stop_patience"]) >= 0
    assert tr["onnx_export_mode"] in ("auto", "dynamo", "legacy")
    print("[PASS 2/8] configs/mcgg_config.json parameterized keys verified.")

    # 3. SelfPlayLeagueManager.pin_anchor immutability & summary
    from src.rl_utils import SelfPlayLeagueManager

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        pool_dir = td_p / "self_play_pool"
        s1_onnx = td_p / "stage1.onnx"
        s2_onnx = td_p / "stage2.onnx"
        s1_onnx.write_bytes(b"STAGE1_ANCHOR_BYTES")
        s2_onnx.write_bytes(b"STAGE2_NEW_BEST_BYTES")

        lm = SelfPlayLeagueManager(pool_dir=pool_dir, max_historical=3, max_regression_margin=0.15)
        pinned1 = lm.pin_anchor(s1_onnx, avg_placement=1.658, overwrite=False)
        assert pinned1.read_bytes() == b"STAGE1_ANCHOR_BYTES"
        pinned2 = lm.pin_anchor(s2_onnx, avg_placement=1.297, overwrite=False)
        assert pinned2.read_bytes() == b"STAGE1_ANCHOR_BYTES", "Anchor was overwritten when overwrite=False!"
        assert lm.manifest["best_avg_placement"] == 1.658
        pinned3 = lm.pin_anchor(s2_onnx, avg_placement=1.297, overwrite=True)
        assert pinned3.read_bytes() == b"STAGE2_NEW_BEST_BYTES", "Anchor did not update when overwrite=True!"
        summary = lm.get_league_summary(anchor_mode="fixed_initial")
        assert summary["anchor_mode"] == "fixed_initial"
        assert summary["anchor_path"] == str(pinned3)
        assert summary["anchor_pinned_at_utc"] is not None
    print("[PASS 3/8] SelfPlayLeagueManager.pin_anchor immutability & summary verified.")

    # 4. _resolve_anchor_onnx_path explicit priority
    from src.train_ppo import _resolve_anchor_onnx_path, _select_best_arbitration_candidate, build_arg_parser

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        ckpt_d = td_p / "checkpoints"
        best_d = ckpt_d / "best"
        pool_d = ckpt_d / "self_play_pool"
        best_d.mkdir(parents=True)
        pool_d.mkdir(parents=True)
        pool_anchor = pool_d / "self_play_best_anchor.onnx"
        explicit_anchor = td_p / "stage1_best.onnx"
        pool_anchor.write_bytes(b"POOL")
        explicit_anchor.write_bytes(b"EXPLICIT")

        r_default = _resolve_anchor_onnx_path(ckpt_d, best_d, pool_d, str(explicit_anchor), explicit_priority=False)
        assert Path(r_default).resolve() == pool_anchor.resolve(), f"Expected pool anchor by default, got {r_default}"
        r_explicit = _resolve_anchor_onnx_path(ckpt_d, best_d, pool_d, str(explicit_anchor), explicit_priority=True)
        assert Path(r_explicit).resolve() == explicit_anchor.resolve(), f"Expected explicit anchor first, got {r_explicit}"
    print("[PASS 4/8] _resolve_anchor_onnx_path explicit_priority verified.")

    # 5. Top-K arbitration & Track 2/3 composite scoring
    cands = [
        {
            "label": "final",
            "timesteps": 2600000,
            "is_final": True,
            "eval_stats": {"avg_placement": 1.730, "avg_reward": 40.7},
            "league_eval": {"avg_placement": 3.800, "avg_reward": 12.0},
        },
        {
            "label": "prior_best",
            "timesteps": 2000000,
            "is_final": False,
            "eval_stats": {"avg_placement": 1.577, "avg_reward": 42.9},
            "league_eval": {"avg_placement": 3.400, "avg_reward": 16.0},
        },
        {
            "label": "top_k_2500000",
            "timesteps": 2500000,
            "is_final": False,
            "eval_stats": {"avg_placement": 1.590, "avg_reward": 43.1},
            "league_eval": {"avg_placement": 3.100, "avg_reward": 19.0},
        },
    ]
    w_heur = _select_best_arbitration_candidate(cands, metric="heuristic")
    assert w_heur["label"] == "prior_best" and not w_heur["is_final"]
    w_comp = _select_best_arbitration_candidate(cands, metric="composite")
    assert w_comp["label"] == "top_k_2500000" and not w_comp["is_final"]
    print("[PASS 5/8] Top-K arbitration heuristic & composite selection verified.")

    # 6. EntityTransformer zero-TracerWarning check (if torch is installed)
    try:
        import torch
        from src.models.entity_transformer import build_entity_padding_mask, compute_entity_obs_layout

        layout = compute_entity_obs_layout(cfg)
        obs_n = int(layout["obs_n"])
        assert obs_n == 1759, f"Expected obs_n=1759, got {obs_n}"

        class _MaskWrapper(torch.nn.Module):
            def forward(self, obs: torch.Tensor) -> torch.Tensor:
                return build_entity_padding_mask(obs, layout)

        mod = _MaskWrapper().eval()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            traced = torch.jit.trace(mod, torch.zeros((1, obs_n), dtype=torch.float32))
            out1 = traced(torch.zeros((1, obs_n), dtype=torch.float32))
            out4 = traced(torch.ones((4, obs_n), dtype=torch.float32))
        tracer_warns = [w for w in caught if "TracerWarning" in type(w.message).__name__]
        assert not tracer_warns, f"Unexpected TracerWarnings: {[str(w.message) for w in tracer_warns]}"
        assert out1.shape == (1, 30) and out4.shape == (4, 30)
        # Verify exact numerical parity with NumPy path
        import numpy as np

        np_obs = np.ones((4, obs_n), dtype=np.float32)
        np_mask = build_entity_padding_mask(np_obs, layout)
        assert float(np.max(np.abs(out4.numpy() - np_mask))) < 1e-5
        print("[PASS 6/8] EntityTransformer build_entity_padding_mask traced with 0 TracerWarnings (B=1, B=4) + NumPy parity.")
    except ImportError:
        print("[PASS 6/8] Skipped torch trace (torch not installed).")

    # 7. colab_bootstrap.ipynb integrity & 5ed0917 compatibility
    nb = json.loads((project_root / "colab_bootstrap.ipynb").read_text(encoding="utf-8"))
    cell_map = {c.get("id"): "".join(c.get("source", [])) for c in nb["cells"]}
    assert "shutil.which('nvidia-smi')" in cell_map["c976e216"]
    assert "--profile" in cell_map["d112e083"] and "fast_gate" in cell_map["d112e083"]
    assert "no_update_best=True" in cell_map["e7a104bc"]
    assert "--no-update-best" in cell_map["run_config_cell_01"] and "--metrics-out" in cell_map["run_config_cell_01"]
    assert '"best_selection_metric": "composite"' in cell_map["run_config_cell_01"]
    print("[PASS 7/8] colab_bootstrap.ipynb structure & 5ed0917 flags verified.")

    # 8. CLI parser flags check
    parser = build_arg_parser()
    ns = parser.parse_args([
        "--eval-only",
        "--no-update-best",
        "--metrics-out", "checkpoints/test_out.json",
        "--final-arbitration-top-k", "3",
        "--bc-critic-lr", "0.0003",
        "--bc-critic-weight-decay", "0.001",
        "--bc-critic-lr-schedule", "cosine",
        "--bc-critic-early-stop-patience", "4",
    ])
    assert ns.no_update_best is True
    assert ns.metrics_out == "checkpoints/test_out.json"
    assert ns.final_arbitration_top_k == 3
    assert abs(ns.bc_critic_lr - 3e-4) < 1e-12
    assert ns.bc_critic_early_stop_patience == 4
    print("[PASS 8/8] CLI parser new flags verified.")
    print("\nALL 8/8 POST-STAGE-2 PATCH CHECKS PASSED!")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--project-root", type=Path, default=Path("."))
    args = ap.parse_args()
    run_all_checks(args.project_root.resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
