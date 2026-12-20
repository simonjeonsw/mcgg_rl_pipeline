"""Standalone verification CLI entrypoint for MCGG RL Pipeline (v3.1.1 modular architecture).

Thin, 100% backward-compatible orchestrator over domain-modular suites under `verification/`:
- `suites_config_data.py`  (domain=`config_data`, parallel_safe=True)
- `suites_sim_combat.py`   (domain=`sim_combat`, parallel_safe=True)
- `suites_cv_overlay.py`   (domain=`cv_overlay`, parallel_safe=True)
- `suites_rl_onnx.py`      (domain=`rl_onnx`, parallel_safe=False; Torch/SB3/ONNX serial lane)
- `suites_benchmarks.py`   (domain=`benchmarks`, tier=`stress`; sharded 37-cmd pool & 3x30ep baselines)

Usage examples:
    python verification/verify_pipeline.py --project-root . --require-rl-deps --strict-skips
    python verification/verify_pipeline.py --project-root . --profile fast_gate --workers auto --compact-stdout
    python verification/verify_pipeline.py --project-root . --profile full --workers auto
    python verification/verify_pipeline.py --domains sim_combat,cv_overlay --workers 4
    python verification/verify_pipeline.py --list-suites
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

# Ensure project root is importable when run as `python verification/verify_pipeline.py`
_THIS_DIR = Path(__file__).resolve().parent
_DEFAULT_ROOT = _THIS_DIR.parent
if str(_DEFAULT_ROOT) not in sys.path:
    sys.path.insert(0, str(_DEFAULT_ROOT))

from src.config_loader import load_config, resolve_project_root
from verification.common import _assert, _attach_callback_env, _run_baseline, _total_pool_copies_accounted
from verification.registry import DEFAULT_REGISTRY

# Import domain modules to register all suites in deterministic order & preserve legacy re-exports
from verification.suites_config_data import (
    verify_config_and_feature_flags,
    verify_safe_extractor,
    verify_v277_dec16_patch_and_full_cards_db,
    verify_v278_hotfix_invariants,
    verify_v279_card_and_teacher_calibration,
    verify_v281_golden_freeze,
)
from verification.suites_sim_combat import (
    verify_simulation_env,
    verify_step3_fast_combat_and_modules,
    verify_v25_combat_scouting_and_names,
    verify_v270_emblems_cards_rewards_and_hybrid,
    verify_v271_late_game_freeze,
    verify_v273_realism_parity_and_synergy_exp,
    verify_v274_combat_bots_lookahead_and_rare_search,
    verify_v275_gated_priors_alice_merge_and_kagura_cmd_save,
    verify_v276_commander_aware_lookahead_and_board_power,
    verify_v280_v30_prep_suite,
    verify_v2_mechanics_and_baselines,
)
from verification.suites_cv_overlay import (
    verify_cv_adapter_and_overlay,
    verify_safety_guard_and_inference,
    verify_v266_replay_extractor,
    verify_v282_live_cv_obs_integrity,
    verify_v282c_addendum_quick_wins,
    verify_v282c_visual_db_and_hud,
)
from verification.suites_rl_onnx import (
    verify_step1_clean_cut_and_p0,
    verify_step2_wiring,
    verify_step4_entity_transformer,
    verify_v264_training_and_onnx,
    verify_v282_prelaunch_hardening,
    verify_v282a_attestation_and_calibration_gate,
    verify_v283_p0_bugfixes,
    verify_v310_master_upgrade,
    verify_v310_remediation_integrity,
)
from verification.suites_benchmarks import (
    verify_baseline_benchmark_suite,
    verify_pool914_37cmd_exhaustive_stress,
)


def _pre_warm_numba_once(project_root: Path) -> None:
    """Warm up Numba JIT cache once in the main process before spawning parallel CPU workers."""
    try:
        from src.combat_sim_fast import HAS_NUMBA, warmup_numba_combat_kernels

        if HAS_NUMBA:
            cfg = load_config(project_root / "configs" / "mcgg_config.json")
            warmup_numba_combat_kernels(config=cfg)
    except Exception:
        pass


def _extract_onnx_parity_schemas(report: Dict[str, Any]) -> List[str]:
    """Extract verified ONNX parity schemas from `v264_training_and_onnx` (or any suite reporting them)."""
    onnx_sub = report.get("v264_training_and_onnx", {}).get("onnx_post_learn_export_test", {})
    if isinstance(onnx_sub, dict) and onnx_sub.get("status") == "passed":
        return list(onnx_sub.get("schemas_verified", []))
    for key, val in report.items():
        if key == "project_root" or not isinstance(val, dict):
            continue
        sub = val.get("onnx_post_learn_export_test")
        if isinstance(sub, dict) and sub.get("status") == "passed":
            return list(sub.get("schemas_verified", []))
    return []


def _parse_csv_list(raw_values: List[str]) -> List[str]:
    out: List[str] = []
    for item in raw_values or []:
        for tok in str(item).split(","):
            t = tok.strip()
            if t:
                out.append(t)
    return out


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Modular, parameterized, parallel verification runner for MCGG RL Pipeline (v3.1.1)."
    )
    parser.add_argument("--project-root", type=str, default=None)
    parser.add_argument(
        "--report-path",
        type=str,
        default=None,
        help="Path to write structured verify_report.json (default <project_root>/checkpoints/verify_report.json).",
    )
    parser.add_argument(
        "--require-rl-deps",
        action="store_true",
        help="Fail with non-zero exit if RL/ONNX parity was skipped or did not verify all SUPPORTED_OBS_SCHEMAS.",
    )
    parser.add_argument(
        "--strict-skips",
        action="store_true",
        help="Fail with non-zero exit if ANY suite or nested check reports a skipped_* status not listed in --allowed-skips.",
    )
    parser.add_argument(
        "--allowed-skips",
        action="append",
        default=[],
        help="Comma-separated or repeated suite/check names permitted when --strict-skips is enabled.",
    )
    parser.add_argument(
        "--profile",
        type=str,
        choices=("fast_gate", "full"),
        default="fast_gate",
        help="Execution profile: 'fast_gate' (all 32 core/RL/ONNX/CV suites, fast sampled stress) or 'full' (+ sharded 37-cmd pool & 3x30ep baseline stress).",
    )
    parser.add_argument(
        "--domains",
        action="append",
        default=[],
        help="Optional comma-separated domain filter (config_data, sim_combat, cv_overlay, rl_onnx, benchmarks).",
    )
    parser.add_argument(
        "--suites",
        action="append",
        default=[],
        help="Optional comma-separated explicit suite names to execute.",
    )
    parser.add_argument(
        "--workers",
        type=str,
        default="auto",
        help="Parallel CPU workers for parallel_safe suites and sharded benchmarks ('auto' or integer >= 1).",
    )
    parser.add_argument(
        "--pool-sample-size",
        type=int,
        default=4,
        help="Number of representative commanders sampled in fast_gate unit pool checks (0 = all 37).",
    )
    parser.add_argument(
        "--baseline-episodes",
        type=int,
        default=30,
        help="Episodes per baseline policy in `baseline_benchmark_suite` (`--profile full`).",
    )
    parser.add_argument(
        "--list-suites",
        action="store_true",
        help="Print registered suites with domain, tier, and parallel_safe metadata and exit 0.",
    )
    parser.add_argument(
        "--compact-stdout",
        action="store_true",
        help="Print concise per-suite status and wall-clock timing table instead of full verbose JSON report.",
    )
    return parser


def main() -> None:
    from src.rl_utils import (
        collect_skipped_suites,
        evaluate_verify_enforcement,
        get_git_commit_hash,
        get_project_version,
    )

    parser = build_arg_parser()
    args = parser.parse_args()

    if args.list_suites:
        specs = DEFAULT_REGISTRY.list_specs()
        print(f"Registered verification suites ({len(specs)} total):")
        print(f"{'NAME':52s} {'DOMAIN':12s} {'TIER':10s} {'PARALLEL':8s}")
        print("-" * 86)
        for sp in specs:
            print(f"{sp.name:52s} {sp.domain:12s} {sp.tier:10s} {str(sp.parallel_safe):8s}")
        return

    allowed_skips = _parse_csv_list(args.allowed_skips)
    domains = _parse_csv_list(args.domains)
    suites = _parse_csv_list(args.suites)
    project_root = resolve_project_root(args.project_root)

    t_total_start = time.perf_counter()
    report, suite_timings, eff_workers = DEFAULT_REGISTRY.run(
        project_root,
        profile=args.profile,
        domains=domains or None,
        suites=suites or None,
        workers=args.workers,
        options={
            "pool_sample_size": int(args.pool_sample_size),
            "baseline_episodes": int(args.baseline_episodes),
        },
        pre_parallel_hook=_pre_warm_numba_once,
    )
    total_elapsed = round(time.perf_counter() - t_total_start, 3)

    cfg = load_config(project_root / "configs" / "mcgg_config.json")
    suite_keys = [k for k in report.keys() if k != "project_root"]
    suite_statuses = {
        k: str(report[k].get("status", "unknown")) if isinstance(report[k], dict) else "unknown"
        for k in suite_keys
    }
    skipped_suites = collect_skipped_suites(report)
    onnx_parity_schemas_passed = _extract_onnx_parity_schemas(report)

    summary_payload: Dict[str, Any] = {
        "project_version": get_project_version(cfg),
        "git_commit": get_git_commit_hash(project_root),
        "utc_time": datetime.now(timezone.utc).isoformat(),
        "profile": args.profile,
        "workers": eff_workers,
        "total_elapsed_sec": total_elapsed,
        "total_suites": len(suite_keys),
        "suite_statuses": suite_statuses,
        "suite_timings_sec": suite_timings,
        "skipped_suites": skipped_suites,
        "onnx_parity_schemas_passed": onnx_parity_schemas_passed,
    }
    enforced_ok, enforce_failures = evaluate_verify_enforcement(
        summary_payload,
        require_rl_deps=bool(args.require_rl_deps),
        strict_skips=bool(args.strict_skips),
        allowed_skips=allowed_skips,
    )
    summary_payload["enforcement_flags"] = {
        "require_rl_deps": bool(args.require_rl_deps),
        "strict_skips": bool(args.strict_skips),
        "allowed_skips": allowed_skips,
    }
    summary_payload["enforcement_failures"] = enforce_failures
    summary_payload["passed"] = bool(enforced_ok)

    report_path = Path(args.report_path) if args.report_path else (project_root / "checkpoints" / "verify_report.json")
    if not report_path.is_absolute():
        report_path = (project_root / report_path).resolve()
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(summary_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    if args.compact_stdout:
        print(
            f"[verify_pipeline] profile={args.profile} | workers={eff_workers} | "
            f"suites={len(suite_keys)} | elapsed={total_elapsed:.2f}s | passed={enforced_ok}"
        )
        for k in suite_keys:
            print(f"  - {k:52s} {suite_statuses[k]:12s} {suite_timings.get(k, 0.0):6.2f}s")
    else:
        print(json.dumps(report, indent=2, ensure_ascii=False))

    if not enforced_ok:
        for msg in enforce_failures:
            print(f"[verify_pipeline] ERROR: {msg}", file=sys.stderr)
        sys.exit(1)


__all__ = [
    "_assert",
    "_attach_callback_env",
    "_run_baseline",
    "_total_pool_copies_accounted",
    "DEFAULT_REGISTRY",
    "build_arg_parser",
    "main",
    "verify_baseline_benchmark_suite",
    "verify_config_and_feature_flags",
    "verify_cv_adapter_and_overlay",
    "verify_pool914_37cmd_exhaustive_stress",
    "verify_safe_extractor",
    "verify_safety_guard_and_inference",
    "verify_simulation_env",
    "verify_step1_clean_cut_and_p0",
    "verify_step2_wiring",
    "verify_step3_fast_combat_and_modules",
    "verify_step4_entity_transformer",
    "verify_v25_combat_scouting_and_names",
    "verify_v264_training_and_onnx",
    "verify_v266_replay_extractor",
    "verify_v270_emblems_cards_rewards_and_hybrid",
    "verify_v271_late_game_freeze",
    "verify_v273_realism_parity_and_synergy_exp",
    "verify_v274_combat_bots_lookahead_and_rare_search",
    "verify_v275_gated_priors_alice_merge_and_kagura_cmd_save",
    "verify_v276_commander_aware_lookahead_and_board_power",
    "verify_v277_dec16_patch_and_full_cards_db",
    "verify_v278_hotfix_invariants",
    "verify_v279_card_and_teacher_calibration",
    "verify_v280_v30_prep_suite",
    "verify_v281_golden_freeze",
    "verify_v282_live_cv_obs_integrity",
    "verify_v282_prelaunch_hardening",
    "verify_v282a_attestation_and_calibration_gate",
    "verify_v282c_addendum_quick_wins",
    "verify_v282c_visual_db_and_hud",
    "verify_v283_p0_bugfixes",
    "verify_v2_mechanics_and_baselines",
    "verify_v310_master_upgrade",
    "verify_v310_remediation_integrity",
]


if __name__ == "__main__":
    main()
