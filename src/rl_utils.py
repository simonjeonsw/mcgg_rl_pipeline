"""Pure, torch-free RL utility helpers for MCGG RL pipeline.

Centralizes schedule math, commander-pool resolution, episode step-cap
calculation, baseline-relative quality gates, verify-marker checks,
BC episode splitting, replay NPZ loading, and teacher observability diagnostics
so both `src/train_ppo.py` and `verification/verify_pipeline.py` can import
them cleanly without requiring PyTorch or SB3.
"""

from __future__ import annotations

import copy
import hashlib
import json
import logging
import os
import time
import logging
import math
import statistics
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

from src.config_loader import MCGGConfig, get_fast_bot_combat

logger = logging.getLogger(__name__)

CANONICAL_OBS_SCHEMA: str = "3.0.0"
SUPPORTED_OBS_SCHEMAS: Tuple[str, ...] = (CANONICAL_OBS_SCHEMA,)


def assert_supported_obs_schema(obs_schema_version: str) -> str:
    """Fail fast if an obsolete or unsupported observation schema version is requested."""
    ver = str(obs_schema_version or "").strip()
    if ver not in SUPPORTED_OBS_SCHEMAS:
        raise ValueError(
            f"Unsupported obs_schema_version={ver!r}. "
            f"Only canonical schema {SUPPORTED_OBS_SCHEMAS} (obs_n=1759, 37 commanders) is supported."
        )
    return ver


def resolve_commander_pool(config: MCGGConfig) -> List[str]:
    """Return all 37 configured commander IDs for canonical obs_schema_version == '3.0.0'."""
    assert_supported_obs_schema(config.obs_schema_version)
    return [str(c["id"]) for c in config.raw.get("commander_archetypes", []) if isinstance(c, dict) and "id" in c]


def resolve_max_episode_steps(config: MCGGConfig) -> int:
    """Compute safe episode step cap from config: `max_rounds * (max_prep_actions_per_round + episode_step_margin)`."""
    max_rounds = int(config.board["max_rounds"])
    max_prep = int(config.economy["max_prep_actions_per_round"])
    margin = int(config.raw.get("training", {}).get("episode_step_margin", 4))
    return max(1, max_rounds * (max_prep + max(1, margin)))


def get_project_version(config: MCGGConfig) -> str:
    """Return machine-readable `project_version` from `configs/mcgg_config.json`."""
    ver = config.raw.get("project_version")
    return str(ver).strip() if ver else "unknown"


def get_git_commit_hash(project_root: Optional[Path] = None) -> str:
    """Return current `git rev-parse HEAD` hash or `'unknown'` if unavailable."""
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(project_root) if project_root is not None else None,
            capture_output=True,
            text=True,
            check=False,
            timeout=5,
        )
        if proc.returncode == 0:
            sha = proc.stdout.strip()
            if sha:
                return sha
    except Exception as exc:
        logger.debug("git rev-parse HEAD unavailable: %s", exc)
    return "unknown"


def compute_fast_combat_config_fingerprint(
    config: MCGGConfig | Dict[str, Any],
    obs_schema_version: str,
) -> str:
    """Compute canonical sha256 fingerprint of fast-combat + combat config and obs schema version."""
    raw = config.raw if hasattr(config, "raw") else config
    payload = {
        "fast_combat": raw.get("lobby_bots", {}).get("fast_combat", {}),
        "combat": raw.get("combat", {}),
        "obs_schema_version": str(obs_schema_version),
    }
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def assert_fast_combat_calibrated(
    ckpt_dir: Path,
    config: MCGGConfig,
    obs_schema_version: str,
    project_root: Optional[Path] = None,
    expected_git_commit: Optional[str] = None,
) -> Dict[str, Any]:
    """Enforce code-level calibration gate before allowing `--fast-bot-combat` during training."""
    cal_path = ckpt_dir / "fast_combat_calibration.json"
    if not cal_path.exists():
        raise RuntimeError(
            f"Fast-combat calibration gate failed: missing {cal_path}. "
            "Run `python scripts/calibrate_fast_combat.py --project-root . --episodes 300 "
            f"--obs-schema-version {obs_schema_version}` or disable `--fast-bot-combat`."
        )
    try:
        payload = json.loads(cal_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise RuntimeError(f"Fast-combat calibration gate failed: unable to parse {cal_path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise RuntimeError(f"Fast-combat calibration gate failed: {cal_path} is not a JSON object.")

    if payload.get("passed") is not True:
        raise RuntimeError(
            f"Fast-combat calibration gate failed: {cal_path} has passed={payload.get('passed')!r} "
            f"(checks={payload.get('checks')}). Do not train with uncalibrated fast combat."
        )

    cur_sha = expected_git_commit if expected_git_commit is not None else get_git_commit_hash(project_root)
    cal_sha = str(payload.get("git_commit", "")).strip()
    if not cal_sha or (cur_sha != "unknown" and cal_sha != cur_sha):
        raise RuntimeError(
            f"Fast-combat calibration gate failed: stale git_commit={cal_sha!r} != HEAD {cur_sha!r} in {cal_path}. "
            "Re-run scripts/calibrate_fast_combat.py on the current commit."
        )

    expected_fp = compute_fast_combat_config_fingerprint(config, obs_schema_version)
    actual_fp = str(payload.get("config_fingerprint", "")).strip()
    if actual_fp != expected_fp:
        raise RuntimeError(
            f"Fast-combat calibration gate failed: config_fingerprint mismatch ({actual_fp!r} != {expected_fp!r}) "
            f"for obs_schema_version={obs_schema_version!r}. Re-run scripts/calibrate_fast_combat.py."
        )

    checks = payload.get("checks")
    if not isinstance(checks, dict) or checks.get("speedup_ok") is not True:
        raise RuntimeError(
            f"Fast-combat calibration gate failed: checks.speedup_ok is not True "
            f"(checks={checks}, throughput={payload.get('throughput')})."
        )

    return payload


def collect_skipped_suites(
    report: Dict[str, Any],
    exclude_keys: Sequence[str] = ("project_root",),
) -> List[Dict[str, str]]:
    """Recursively scan verification suite result dicts (including nested dicts) for `status` starting with `'skipped'`."""
    skipped: List[Dict[str, str]] = []
    excluded = set(exclude_keys)

    def _walk(suite_name: str, obj: Any, path: str) -> None:
        if isinstance(obj, dict):
            status = obj.get("status")
            if isinstance(status, str) and status.startswith("skipped"):
                skipped.append({"suite": suite_name, "path": path, "status": status})
            for k, v in obj.items():
                if isinstance(v, (dict, list)):
                    _walk(suite_name, v, f"{path}.{k}")
        elif isinstance(obj, list):
            for idx, item in enumerate(obj):
                if isinstance(item, (dict, list)):
                    _walk(suite_name, item, f"{path}[{idx}]")

    for suite_key, val in report.items():
        if suite_key in excluded:
            continue
        _walk(str(suite_key), val, str(suite_key))
    return skipped


def evaluate_verify_enforcement(
    report_summary: Dict[str, Any],
    require_rl_deps: bool = False,
    strict_skips: bool = False,
    allowed_skips: Sequence[str] = (),
) -> Tuple[bool, List[str]]:
    """Evaluate `--require-rl-deps` and `--strict-skips` / `--allowed-skips` enforcement on a verify_report summary."""
    failures: List[str] = []
    skipped_entries = list(report_summary.get("skipped_suites") or [])
    onnx_passed = list(report_summary.get("onnx_parity_schemas_passed") or [])
    allowed_set = {str(s).strip() for s in allowed_skips if str(s).strip()}

    if require_rl_deps:
        missing_schemas = [s for s in SUPPORTED_OBS_SCHEMAS if s not in onnx_passed]
        if missing_schemas:
            failures.append(
                f"--require-rl-deps failed: missing PyTorch/ONNX parity for schemas {missing_schemas} "
                f"(verified={onnx_passed})"
            )
        rl_skips = [
            e for e in skipped_entries
            if e.get("suite") == "v264_training_and_onnx" or "rl_deps" in str(e.get("status", ""))
        ]
        if rl_skips:
            failures.append(f"--require-rl-deps failed: RL/ONNX suite reported skips: {rl_skips}")

    if strict_skips:
        disallowed = [
            e for e in skipped_entries
            if str(e.get("suite", "")) not in allowed_set and str(e.get("path", "")) not in allowed_set
        ]
        if disallowed:
            failures.append(
                f"--strict-skips failed: disallowed skipped check(s) {disallowed} (allowed={sorted(allowed_set)})"
            )

    return len(failures) == 0, failures


def compute_commander_uncertainty_stats(
    per_commander_placements: Dict[str, Sequence[float]],
) -> Dict[str, Any]:
    """Compute per-commander sample counts, SEs, pooled within-commander std, and worst-commander noise floor.

    Uses Blom's (1958) order-statistic normal approximation for the expected maximum of K i.i.d.
    standard normals: `E[max(Z_1..Z_K)] ~= Phi^{-1}((K - 0.375) / (K + 0.25))` via stdlib
    `statistics.NormalDist().inv_cdf(...)` (zero scipy dependency).
    """
    per_cmd_n: Dict[str, int] = {}
    per_cmd_se: Dict[str, Optional[float]] = {}
    all_vals: List[float] = []
    ss_within = 0.0
    df_within = 0
    inv_n_sum = 0.0
    k_nonempty = 0

    for cid, raw_ps in sorted(per_commander_placements.items()):
        ps = [float(x) for x in raw_ps]
        n = len(ps)
        per_cmd_n[str(cid)] = n
        if n == 0:
            per_cmd_se[str(cid)] = None
            continue
        k_nonempty += 1
        inv_n_sum += 1.0 / n
        all_vals.extend(ps)
        if n >= 2:
            mean_c = sum(ps) / n
            ss_c = sum((x - mean_c) ** 2 for x in ps)
            var_c = ss_c / (n - 1)
            per_cmd_se[str(cid)] = round(math.sqrt(var_c / n), 4)
            ss_within += ss_c
            df_within += n - 1
        else:
            per_cmd_se[str(cid)] = None

    if k_nonempty == 0 or not all_vals or df_within <= 0:
        return {
            "per_commander_n": per_cmd_n,
            "per_commander_se": per_cmd_se,
            "pooled_within_commander_std": None,
            "pooled_commander_se": None,
            "expected_max_z": None,
            "worst_commander_noise_floor": None,
        }

    overall_mean = sum(all_vals) / len(all_vals)
    pooled_std = math.sqrt(ss_within / df_within)
    n_eff = k_nonempty / max(1e-12, inv_n_sum)
    pooled_se = pooled_std / math.sqrt(n_eff)
    if k_nonempty <= 1:
        z_max = 0.0
    else:
        p = (k_nonempty - 0.375) / (k_nonempty + 0.25)
        z_max = statistics.NormalDist().inv_cdf(p)
    noise_floor = overall_mean + z_max * pooled_se
    return {
        "per_commander_n": per_cmd_n,
        "per_commander_se": per_cmd_se,
        "pooled_within_commander_std": round(pooled_std, 4),
        "pooled_commander_se": round(pooled_se, 4),
        "expected_max_z": round(z_max, 4),
        "worst_commander_noise_floor": round(noise_floor, 3),
    }


def write_verify_ok_marker(
    ckpt_dir: Path,
    config: MCGGConfig,
    obs_schema_versions_verified: Sequence[str],
    skipped_suites: Sequence[Any],
    project_root: Optional[Path] = None,
    git_commit: Optional[str] = None,
    require_all_schemas: bool = False,
) -> Path:
    """Write `checkpoints/.verify_ok.json` with explicit attested schemas and skipped_suites (zero hardcoded defaults)."""
    if (
        obs_schema_versions_verified is None
        or isinstance(obs_schema_versions_verified, (str, bytes))
        or not isinstance(obs_schema_versions_verified, Sequence)
    ):
        raise ValueError(
            "obs_schema_versions_verified must be a non-empty sequence of schema version strings."
        )
    verified_list = [str(s).strip() for s in obs_schema_versions_verified if str(s).strip()]
    if not verified_list:
        raise ValueError("obs_schema_versions_verified cannot be empty.")
    if require_all_schemas:
        missing = [s for s in SUPPORTED_OBS_SCHEMAS if s not in verified_list]
        if missing:
            raise ValueError(
                f"obs_schema_versions_verified is missing required schemas {missing} "
                f"(got {verified_list}, expected all of {list(SUPPORTED_OBS_SCHEMAS)})."
            )

    if (
        skipped_suites is None
        or isinstance(skipped_suites, (str, bytes))
        or not isinstance(skipped_suites, Sequence)
    ):
        raise ValueError("skipped_suites must be a sequence (e.g. list of skipped suite dicts).")
    skipped_list = list(skipped_suites)

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    marker_path = ckpt_dir / ".verify_ok.json"
    payload = {
        "project_version": get_project_version(config),
        "git_commit": git_commit if git_commit is not None else get_git_commit_hash(project_root),
        "utc_time": datetime.now(timezone.utc).isoformat(),
        "obs_schema_versions_verified": verified_list,
        "skipped_suites": skipped_list,
    }
    marker_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return marker_path


def assert_verify_ok_marker(
    ckpt_dir: Path,
    project_root: Optional[Path] = None,
    expected_git_commit: Optional[str] = None,
    required_schema: Optional[str] = None,
    require_zero_skips: bool = False,
    require_all_schemas: bool = False,
) -> Dict[str, Any]:
    """Validate `checkpoints/.verify_ok.json` exists, matches HEAD, and satisfies optional schema/skip attestation."""
    marker_path = ckpt_dir / ".verify_ok.json"
    if not marker_path.exists():
        raise RuntimeError(
            f"Verification gate marker missing: {marker_path}. "
            "Run verification/verify_pipeline.py cell successfully before starting training."
        )
    try:
        payload = json.loads(marker_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise RuntimeError(f"Failed to parse verification gate marker {marker_path}: {exc}") from exc

    cur_sha = expected_git_commit if expected_git_commit is not None else get_git_commit_hash(project_root)
    marker_sha = str(payload.get("git_commit", "")).strip()
    if cur_sha != "unknown" and marker_sha != cur_sha:
        raise RuntimeError(
            f"Verification gate marker is stale: marker git_commit={marker_sha!r} != HEAD {cur_sha!r}. "
            "Re-run the verification cell after syncing code."
        )
    if not marker_sha:
        raise RuntimeError(f"Verification gate marker {marker_path} is missing git_commit.")

    if require_zero_skips:
        skips = payload.get("skipped_suites")
        if not isinstance(skips, list) or len(skips) > 0:
            raise RuntimeError(
                f"Verification gate marker {marker_path} failed zero-skip check: skipped_suites={skips!r}. "
                "Re-run verify_pipeline.py with --require-rl-deps --strict-skips."
            )

    verified = payload.get("obs_schema_versions_verified")
    if required_schema is not None:
        if not isinstance(verified, list) or str(required_schema) not in verified:
            raise RuntimeError(
                f"Verification gate marker {marker_path} does not attest required schema {required_schema!r} "
                f"(verified={verified!r}). Re-run verify_pipeline.py with --require-rl-deps."
            )

    if require_all_schemas:
        if not isinstance(verified, list) or any(s not in verified for s in SUPPORTED_OBS_SCHEMAS):
            raise RuntimeError(
                f"Verification gate marker {marker_path} does not attest all supported schemas "
                f"{list(SUPPORTED_OBS_SCHEMAS)} (verified={verified!r})."
            )

    return payload


def _build_lr_schedule(
    base_lr: float,
    schedule_type: str = "constant",
    freeze_frac: float = 0.0,
    resume_start_frac: float = 0.0,
) -> Callable[[float], float]:
    """Return an SB3-compatible `progress_remaining -> lr` callable (`constant` or stage-aligned `cosine` to 0.1x)."""
    lr_f = float(base_lr)
    ff = max(0.0, min(0.95, float(freeze_frac)))
    rsf = max(0.0, min(0.9999, float(resume_start_frac)))
    if schedule_type == "constant":
        return lambda _progress_remaining: lr_f
    if schedule_type == "cosine":
        eta_min = lr_f * 0.1

        def _cos_lr(progress_remaining: float) -> float:
            done = max(0.0, min(1.0, 1.0 - float(progress_remaining)))
            if rsf > 0.0:
                stage_done = max(0.0, min(1.0, (done - rsf) / max(1e-8, 1.0 - rsf)))
            else:
                stage_done = done
            if stage_done <= ff:
                return lr_f
            phase = (stage_done - ff) / max(1e-8, 1.0 - ff)
            phase = max(0.0, min(1.0, phase))
            return eta_min + 0.5 * (lr_f - eta_min) * (1.0 + math.cos(math.pi * phase))

        return _cos_lr
    raise ValueError(f"Unsupported lr_schedule: {schedule_type}")


def parse_gate_spec(raw: Any) -> str | float:
    """Parse CLI gate spec (`'auto'` or float threshold)."""
    if isinstance(raw, (int, float)):
        return float(raw)
    s = str(raw).strip().lower()
    if s == "auto":
        return "auto"
    return float(s)


def resolve_baseline_relative_gate(
    spec: str | float,
    baseline_avg_place: float,
    margin: float,
    mode: str,
) -> Tuple[float, Dict[str, Any]]:
    """Resolve a numeric or `'auto'` baseline-relative quality gate threshold.

    - `mode == 'bc'`: `'auto'` -> `GreedyEconomy avg_place + margin`
    - `mode == 'self_play'`: `'auto'` -> `SmartReroll avg_place - margin`
    """
    parsed = parse_gate_spec(spec)
    if parsed == "auto":
        if mode == "bc":
            resolved = round(float(baseline_avg_place) + float(margin), 4)
            formula = f"GreedyEconomy({baseline_avg_place:.3f}) + bc_gate_margin({margin:.3f})"
        elif mode == "self_play":
            resolved = round(float(baseline_avg_place) - float(margin), 4)
            formula = f"SmartReroll({baseline_avg_place:.3f}) - self_play_gate_margin({margin:.3f})"
        else:
            raise ValueError(f"Unknown gate resolution mode: {mode}")
        return resolved, {
            "spec": "auto",
            "mode": mode,
            "baseline_avg_place": float(baseline_avg_place),
            "margin": float(margin),
            "formula": formula,
            "resolved_threshold": resolved,
        }
    val = float(parsed)
    return val, {
        "spec": val,
        "mode": mode,
        "baseline_avg_place": float(baseline_avg_place),
        "margin": float(margin),
        "formula": "explicit_float",
        "resolved_threshold": val,
    }


def compute_baseline_cache_key(
    config: MCGGConfig,
    base_seed: int,
    episodes: int,
    stratify_commanders: bool = True,
) -> str:
    """Compute deterministic sha256 key for baseline eval caching (config.raw minus `training`, seeds, schema)."""
    cfg_clean = copy.deepcopy(config.raw)
    cfg_clean.pop("training", None)
    cfg_clean.setdefault("lobby_bots", {})["fast_bot_vs_bot_combat"] = False
    payload = {
        "config": cfg_clean,
        "base_seed": int(base_seed),
        "episodes": int(episodes),
        "obs_schema_version": config.obs_schema_version,
        "stratify_commanders": bool(stratify_commanders),
    }
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def _check_bc_quality_gate(
    pre_ppo_eval: Optional[Dict[str, Any]],
    bc_min_avg_place: float,
) -> Dict[str, Any]:
    """Evaluate Pre-PPO BC quality gate so Stage 2 PPO aborts early if BC collapsed."""
    enabled = float(bc_min_avg_place) > 0.0 and isinstance(pre_ppo_eval, dict)
    obs_p = (
        float(pre_ppo_eval["avg_placement"])
        if isinstance(pre_ppo_eval, dict) and "avg_placement" in pre_ppo_eval
        else None
    )
    passed = (not enabled) or (obs_p is not None and obs_p <= float(bc_min_avg_place))
    return {
        "enabled": enabled,
        "passed": passed,
        "threshold": float(bc_min_avg_place),
        "observed_avg_placement": obs_p,
    }


def _check_self_play_quality_gate(
    ckpt_dir: Path,
    self_play_model: Optional[str],
    self_play_ratio: float,
    min_avg_place: float = 4.8,
    verbose: bool = True,
    fallback_metrics_paths: Optional[Sequence[Path]] = None,
) -> Tuple[Optional[str], float, Dict[str, Any]]:
    """Gate Self-Play against train_metrics.json (with fallback paths) so PPO never self-plays against a weak policy."""
    gate_info: Dict[str, Any] = {
        "enabled": bool(self_play_model) and float(self_play_ratio) > 0.0,
        "gated": False,
        "threshold": float(min_avg_place),
        "observed_best_avg_placement": None,
        "metrics_source": None,
    }
    if not self_play_model or float(self_play_ratio) <= 0.0 or float(min_avg_place) <= 0.0:
        return self_play_model, float(self_play_ratio), gate_info

    candidates: List[Path] = [ckpt_dir / "train_metrics.json"]
    if fallback_metrics_paths:
        seen = {str(candidates[0])}
        for fp in fallback_metrics_paths:
            p = Path(fp)
            key = str(p)
            if key not in seen:
                seen.add(key)
                candidates.append(p)

    best_p: Optional[float] = None
    source_path: Optional[Path] = None
    for metrics_path in candidates:
        if not metrics_path.exists():
            continue
        try:
            data = json.loads(metrics_path.read_text(encoding="utf-8"))
        except Exception:
            continue
        best_val = data.get("best_eval_avg_placement")
        if best_val is None:
            best_val = (data.get("post_train_eval_50_episodes") or {}).get("avg_placement")
        if best_val is None:
            continue
        try:
            best_p = float(best_val)
            source_path = metrics_path
            break
        except (TypeError, ValueError):
            continue

    if best_p is None:
        return self_play_model, float(self_play_ratio), gate_info

    gate_info["observed_best_avg_placement"] = best_p
    gate_info["metrics_source"] = str(source_path) if source_path is not None else None
    if best_p > float(min_avg_place):
        gate_info["gated"] = True
        if verbose:
            print(
                f"[train_ppo] WARNING: Self-Play Quality Gate triggered! "
                f"Observed best_eval_avg_placement={best_p:.3f} > --self-play-min-avg-place={min_avg_place:.3f}. "
                f"Falling back to self_play_ratio=0.0 (standard bot lobby)."
            )
        return None, 0.0, gate_info

    return self_play_model, float(self_play_ratio), gate_info


def _load_bc_replay_npz(
    npz_path: Path,
    obs_n: int,
    action_n: int,
) -> Dict[str, Any]:
    """Load and validate an offline replay `.npz` BC dataset `(obs, masks, actions, returns)`."""
    import numpy as np  # type: ignore

    if not npz_path.exists():
        raise FileNotFoundError(f"--bc-replay-npz file not found: {npz_path}")

    with np.load(str(npz_path)) as data:
        for req_key in ("obs", "masks", "actions", "returns"):
            if req_key not in data:
                raise KeyError(f"Missing required array '{req_key}' in {npz_path}")
        obs = np.asarray(data["obs"], dtype=np.float32)
        masks = np.asarray(data["masks"], dtype=bool)
        actions = np.asarray(data["actions"], dtype=np.int64)
        returns = np.asarray(data["returns"], dtype=np.float32)

    if obs.ndim != 2 or obs.shape[1] != int(obs_n):
        raise ValueError(f"Replay NPZ obs shape {obs.shape} does not match expected (*, {obs_n})")
    if masks.ndim != 2 or masks.shape != (obs.shape[0], int(action_n)):
        raise ValueError(f"Replay NPZ masks shape {masks.shape} does not match expected ({obs.shape[0]}, {action_n})")
    if actions.shape != (obs.shape[0],) or returns.shape != (obs.shape[0],):
        raise ValueError(
            f"Replay NPZ actions/returns shapes {actions.shape}/{returns.shape} mismatch obs count {obs.shape[0]}"
        )

    valid = (actions >= 0) & (actions < int(action_n)) & np.isfinite(returns)
    if obs.shape[0] > 0:
        clipped_acts = np.clip(actions, 0, int(action_n) - 1)
        valid &= masks[np.arange(obs.shape[0]), clipped_acts]

    return {
        "obs": obs[valid],
        "masks": masks[valid],
        "actions": actions[valid],
        "returns": returns[valid],
        "raw_samples": int(obs.shape[0]),
        "valid_samples": int(valid.sum()),
    }


def _split_bc_train_val_indices(
    episode_ids: Any,
    val_ratio: float = 0.1,
    seed: int = 42,
) -> Tuple[Any, Any, List[int], List[int]]:
    """Deterministically split transition indices into train/val at episode boundaries (zero trajectory leakage)."""
    import numpy as np  # type: ignore

    ep_arr = np.asarray(episode_ids, dtype=np.int64)
    n = int(ep_arr.shape[0])
    if n == 0:
        empty = np.zeros((0,), dtype=np.int64)
        return empty, empty, [], []

    vr = max(0.0, min(0.4, float(val_ratio)))
    unique_eps = np.unique(ep_arr)
    if vr <= 0.0 or len(unique_eps) < 2:
        return np.arange(n, dtype=np.int64), np.zeros((0,), dtype=np.int64), [int(x) for x in unique_eps], []

    rng = np.random.default_rng(int(seed) + 7919)
    perm_eps = rng.permutation(unique_eps)
    n_val_eps = max(1, min(len(unique_eps) - 1, int(round(len(unique_eps) * vr))))
    val_eps_arr = perm_eps[:n_val_eps]
    train_eps_arr = perm_eps[n_val_eps:]

    val_mask = np.isin(ep_arr, val_eps_arr)
    val_idx = np.nonzero(val_mask)[0].astype(np.int64)
    train_idx = np.nonzero(~val_mask)[0].astype(np.int64)
    return train_idx, val_idx, [int(x) for x in train_eps_arr], [int(x) for x in val_eps_arr]


def _should_skip_periodic_eval(actor_freeze_cb: Optional[Any]) -> bool:
    """Return True if periodic policy evaluation should be skipped because the actor is currently frozen."""
    return bool(actor_freeze_cb is not None and getattr(actor_freeze_cb, "is_frozen", False))


def _arbitrate_final_best(
    final_eval_50: Dict[str, Any],
    prior_best_eval_50: Optional[Dict[str, Any]],
) -> bool:
    """Return True if final_eval_50 beats (or replaces missing) prior_best_eval_50 on the exact same seeds."""
    if prior_best_eval_50 is None:
        return True
    fp = float(final_eval_50["avg_placement"])
    fr = float(final_eval_50["avg_reward"])
    bp = float(prior_best_eval_50["avg_placement"])
    br = float(prior_best_eval_50["avg_reward"])
    return (fp < bp) or (abs(fp - bp) < 1e-6 and fr > br)


def inspect_teacher_privileged_step(
    state: Any,
    action: int,
    config: MCGGConfig,
    action_layout: Dict[str, Any],
) -> List[str]:
    """Return list of state fields not directly observed in the active obs schema that influence this teacher decision.

    Purely diagnostic (P2-5): never alters teacher behavior.
    """
    absent: List[str] = []
    obs_ver = config.obs_schema_version
    cmd_skill_idx = int(action_layout["cmd_skill_idx"])
    card_offset = int(action_layout["card_offset"])
    card_actions = (card_offset, card_offset + 1, card_offset + 2)
    shop_slots = int(action_layout["shop_slots"])
    buy_start = 1
    buy_end = buy_start + shop_slots

    if getattr(state, "card_phase_active", False) and action in card_actions:
        if obs_ver != CANONICAL_OBS_SCHEMA:
            absent.append("current_card_offer_ids_fine_effects")
        else:
            # v3.0.0 encodes 2x12 offer features, but exact hero/synergy-scoped card targets are summarized
            offers = getattr(state, "current_card_offer_ids", [])
            if offers:
                cat_map = {str(c.get("id", "")): c for c in config.raw.get("card_catalog", [])}
                if any(
                    cat_map.get(cid, {}).get("hero_modifier") or cat_map.get(cid, {}).get("synergy_modifier")
                    for cid in offers
                ):
                    absent.append("card_offer_specific_hero_or_synergy_target")

    # Commander internal state counters used by active commander playbooks (e.g. alice_fav_uid, brody_used_uids)
    if action == cmd_skill_idx:
        cs = getattr(state, "commander_state", None)
        if isinstance(cs, dict) and any(k in cs for k in ("alice_fav_uid", "brody_used_uids", "johnson_johnny_uid")):
            absent.append("commander_state_internal_targets")

    # Match-random bonus synergies on shop heroes not yet owned (e.g. Fairy Tail/Starbelle random bonus)
    if buy_start <= action < buy_end:
        slot_i = action - buy_start
        shop = getattr(state, "shop", [])
        mbs = getattr(state, "match_bonus_synergies", {})
        if slot_i < len(shop) and shop[slot_i] and mbs.get(shop[slot_i]):
            absent.append("shop_unit_match_bonus_synergies")

    if obs_ver != CANONICAL_OBS_SCHEMA and getattr(state, "emblem_id", ""):
        absent.append("emblem_id")

    return absent


def _sha256_short(path: Path, n_chars: int = 12) -> str:
    """Compute short uppercase SHA256 hex digest of a file using stdlib hashlib."""
    import hashlib

    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest().upper()[:n_chars]


def resolve_default_onnx_path(
    project_root: Path,
    explicit_onnx: "Optional[str | Path]" = None,
    prefer_best: bool = True,
    *,
    best_relpath: str = "checkpoints/best/ppo_mcgg_best.onnx",
    final_relpath: str = "checkpoints/ppo_mcgg.onnx",
    logger: "Optional[Any]" = None,
) -> Path:
    """Resolve the active ONNX model path with deterministic best-model preference.

    - If `explicit_onnx` is provided, return it (resolved against `project_root` if relative).
    - Otherwise, when `prefer_best=True`, prefer `checkpoints/best/ppo_mcgg_best.onnx`
      over `checkpoints/ppo_mcgg.onnx` if present.
    - When BOTH files exist and their SHA256 digests differ, emit a single-line notice
      showing the active file and short SHA256 digest so Stage 2 Final is never silently
      evaluated instead of Stage 2 Best.
    """
    log_fn = logger if callable(logger) else print
    if explicit_onnx is not None and str(explicit_onnx).strip() != "":
        p = Path(explicit_onnx)
        return p if p.is_absolute() else (project_root / p)

    best_path = project_root / best_relpath
    final_path = project_root / final_relpath
    best_exists = best_path.exists()
    final_exists = final_path.exists()

    if prefer_best:
        chosen = best_path if best_exists else (final_path if final_exists else best_path)
    else:
        chosen = final_path if final_exists else (best_path if best_exists else final_path)

    if best_exists and final_exists:
        best_hash = _sha256_short(best_path)
        final_hash = _sha256_short(final_path)
        if best_hash != final_hash:
            active_hash = best_hash if chosen == best_path else final_hash
            active_rel = best_relpath if chosen == best_path else final_relpath
            other_rel = final_relpath if chosen == best_path else best_relpath
            other_hash = final_hash if chosen == best_path else best_hash
            log_fn(
                f"[resolve_default_onnx_path] Active ONNX: {active_rel} (sha256={active_hash}) "
                f"[prefer_best={bool(prefer_best)}; differs from {other_rel} (sha256={other_hash})]"
            )
    return chosen


def _atomic_copy_file(src: Path, dst: Path) -> Path:
    """Atomically copy `src` to `dst` via a same-directory temp file + `os.replace`."""
    import shutil

    src_p = Path(src)
    dst_p = Path(dst)
    dst_p.parent.mkdir(parents=True, exist_ok=True)
    if src_p.resolve() == dst_p.resolve():
        return dst_p
    tmp_p = dst_p.with_name(f"{dst_p.name}.tmp.{os.getpid()}")
    try:
        shutil.copy2(str(src_p), str(tmp_p))
        os.replace(str(tmp_p), str(dst_p))
    except Exception:
        if tmp_p.exists():
            try:
                tmp_p.unlink()
            except OSError:
                pass
        raise
    return dst_p


class SelfPlayLeagueManager:
    """Torch-free gated & anchored PFSP self-play opponent pool manager.

    Persists pool state in `<pool_dir>/league_manifest.json`:
      - Permanent anchor slot (`anchor_path`) is NEVER evicted.
      - New candidate snapshots are admitted only when
        `avg_placement <= best_avg_placement + max_regression_margin`.
      - `select_opponent_path(rng)` samples according to PFSP probabilities:
        `(anchor_prob, latest_prob, historical_prob)`.
    """

    def __init__(
        self,
        pool_dir: Path,
        anchor_path: Optional[Path] = None,
        *,
        max_historical: int = 4,
        max_regression_margin: float = 0.15,
        anchor_prob: float = 0.35,
        latest_prob: float = 0.35,
        historical_prob: float = 0.30,
        read_only: bool = False,
        read_retries: int = 3,
        retry_backoff_s: float = 0.05,
    ) -> None:
        self.pool_dir = Path(pool_dir)
        self.manifest_path = self.pool_dir / "league_manifest.json"
        self.anchor_path = Path(anchor_path) if anchor_path is not None else (self.pool_dir / "self_play_best_anchor.onnx")
        self.max_historical = max(1, int(max_historical))
        self.max_regression_margin = max(0.0, float(max_regression_margin))
        self.read_only = bool(read_only)
        self.read_retries = max(1, int(read_retries))
        self.retry_backoff_s = max(0.0, float(retry_backoff_s))
        total_p = float(anchor_prob) + float(latest_prob) + float(historical_prob)
        if total_p <= 0.0:
            self.anchor_prob, self.latest_prob, self.historical_prob = 0.35, 0.35, 0.30
        else:
            self.anchor_prob = float(anchor_prob) / total_p
            self.latest_prob = float(latest_prob) / total_p
            self.historical_prob = float(historical_prob) / total_p
        self.manifest: Dict[str, Any] = self._load_manifest()

    def _load_manifest(self) -> Dict[str, Any]:
        if self.manifest_path.is_file():
            last_exc: Optional[Exception] = None
            for attempt in range(self.read_retries):
                try:
                    data = json.loads(self.manifest_path.read_text(encoding="utf-8"))
                    if isinstance(data, dict):
                        data.setdefault("anchor", str(self.anchor_path))
                        data.setdefault("best_avg_placement", None)
                        data.setdefault("snapshots", [])
                        data.setdefault("accepted_count", 0)
                        data.setdefault("rejected_count", 0)
                        return data
                    break
                except (json.JSONDecodeError, OSError) as exc:
                    last_exc = exc
                    if attempt + 1 < self.read_retries and self.retry_backoff_s > 0.0:
                        time.sleep(self.retry_backoff_s)
                except Exception as exc:
                    last_exc = exc
                    break
            if last_exc is not None:
                if self.read_only:
                    logger.warning(
                        "Failed reading league manifest %s in read-only mode (%s); skipping corrupt rename.",
                        self.manifest_path,
                        last_exc,
                    )
                else:
                    corrupt_path = self.manifest_path.with_suffix(self.manifest_path.suffix + ".corrupt")
                    try:
                        self.manifest_path.replace(corrupt_path)
                        logger.warning(
                            "Backed up corrupted league manifest %s -> %s (%s)",
                            self.manifest_path,
                            corrupt_path,
                            last_exc,
                        )
                    except OSError as move_exc:
                        logger.warning(
                            "Failed to back up corrupted league manifest %s (%s; move_err=%s)",
                            self.manifest_path,
                            last_exc,
                            move_exc,
                        )
        return {
            "anchor": str(self.anchor_path),
            "best_avg_placement": None,
            "snapshots": [],
            "accepted_count": 0,
            "rejected_count": 0,
        }

    def get_active_paths(self) -> Set[str]:
        """Return canonical set of existing string paths for anchor and admitted snapshots."""
        active: Set[str] = set()
        anchor_raw = self.manifest.get("anchor")
        if anchor_raw:
            ap = Path(str(anchor_raw))
            if ap.exists():
                active.add(str(ap))
        for s in self.manifest.get("snapshots", []):
            p_raw = s.get("path") if isinstance(s, dict) else None
            if p_raw:
                sp = Path(str(p_raw))
                if sp.exists():
                    active.add(str(sp))
        return active

    def save_manifest(self) -> None:
        if self.read_only:
            raise RuntimeError(f"Cannot save league manifest in read-only mode: {self.manifest_path}")
        self.pool_dir.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(self.manifest, indent=2, ensure_ascii=False) + "\n"
        tmp_path = self.manifest_path.with_name(f"{self.manifest_path.name}.tmp.{os.getpid()}")
        try:
            tmp_path.write_text(payload, encoding="utf-8")
            os.replace(str(tmp_path), str(self.manifest_path))
        except Exception:
            if tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError as rm_exc:
                    logger.debug("Temp manifest cleanup ignored: %s", rm_exc)
            raise

    def pin_anchor(
        self,
        src_onnx_path: Path,
        avg_placement: Optional[float] = None,
        *,
        overwrite: bool = False,
    ) -> Path:
        """Copy `src_onnx_path` into the permanent un-evictable anchor slot.

        When `overwrite=False` (default for `anchor_mode='fixed_initial'`), an existing
        anchor ONNX file is strictly preserved so PFSP opponents and Track-2 evaluation
        share an immutable baseline throughout Stage 2.
        """
        from datetime import datetime, timezone

        self.pool_dir.mkdir(parents=True, exist_ok=True)
        dst = self.pool_dir / "self_play_best_anchor.onnx"
        src_p = Path(src_onnx_path)
        anchor_exists = dst.is_file()
        should_write = (not anchor_exists) or bool(overwrite)
        if should_write and src_p.exists() and src_p.resolve() != dst.resolve():
            _atomic_copy_file(src_p, dst)
            self.manifest["anchor_pinned_at_utc"] = datetime.now(timezone.utc).isoformat()
            self.manifest["anchor_source"] = str(src_p)
        elif not anchor_exists and src_p.exists() and src_p.resolve() == dst.resolve():
            self.manifest.setdefault("anchor_pinned_at_utc", datetime.now(timezone.utc).isoformat())
            self.manifest.setdefault("anchor_source", str(src_p))
        self.anchor_path = dst
        self.manifest["anchor"] = str(dst)
        if avg_placement is not None:
            cur_best = self.manifest.get("best_avg_placement")
            if cur_best is None or (should_write and float(avg_placement) < float(cur_best)):
                self.manifest["best_avg_placement"] = float(avg_placement)
        self.save_manifest()
        return dst

    def get_league_summary(self, anchor_mode: str = "fixed_initial") -> Dict[str, Any]:
        """Return structured league audit telemetry for train_metrics.json."""
        snaps = [s for s in self.manifest.get("snapshots", []) if isinstance(s, dict)]
        active_snaps = [s for s in snaps if s.get("path") and Path(str(s["path"])).exists()]
        return {
            "anchor_mode": str(anchor_mode),
            "anchor_path": str(self.anchor_path) if self.anchor_path.exists() else None,
            "anchor_source": self.manifest.get("anchor_source"),
            "anchor_pinned_at_utc": self.manifest.get("anchor_pinned_at_utc"),
            "accepted_count": int(self.manifest.get("accepted_count", 0)),
            "rejected_count": int(self.manifest.get("rejected_count", 0)),
            "active_snapshot_count": len(active_snaps),
            "best_avg_placement": self.manifest.get("best_avg_placement"),
        }

    def maybe_admit_snapshot(
        self,
        src_onnx_path: Path,
        timesteps: int,
        avg_placement: float,
        best_avg_placement: Optional[float] = None,
    ) -> bool:
        """Gate snapshot admission by `avg_placement <= best + max_regression_margin`."""
        import shutil
        from datetime import datetime, timezone

        ref_best = best_avg_placement
        if ref_best is None:
            ref_best = self.manifest.get("best_avg_placement")
        if ref_best is not None and float(avg_placement) > float(ref_best) + self.max_regression_margin:
            self.manifest["rejected_count"] = int(self.manifest.get("rejected_count", 0)) + 1
            self.save_manifest()
            return False

        self.pool_dir.mkdir(parents=True, exist_ok=True)
        dst = self.pool_dir / f"self_play_snap_{int(timesteps)}.onnx"
        if Path(src_onnx_path).resolve() != dst.resolve():
            _atomic_copy_file(Path(src_onnx_path), dst)
        entry = {
            "path": str(dst),
            "timesteps": int(timesteps),
            "avg_placement": round(float(avg_placement), 4),
            "admitted_utc": datetime.now(timezone.utc).isoformat(),
        }
        snaps: List[Dict[str, Any]] = list(self.manifest.get("snapshots", []))
        snaps = [s for s in snaps if s.get("path") != str(dst)]
        snaps.append(entry)
        # Evict oldest historical snapshots beyond cap; NEVER touch anchor
        while len(snaps) > self.max_historical:
            oldest = snaps.pop(0)
            old_p = Path(str(oldest.get("path", "")))
            if old_p.exists() and old_p.resolve() != self.anchor_path.resolve():
                try:
                    old_p.unlink()
                except OSError:
                    pass
        self.manifest["snapshots"] = snaps
        self.manifest["accepted_count"] = int(self.manifest.get("accepted_count", 0)) + 1
        cur_best = self.manifest.get("best_avg_placement")
        if cur_best is None or float(avg_placement) < float(cur_best):
            self.manifest["best_avg_placement"] = float(avg_placement)
        self.save_manifest()
        return True

    def select_opponent_path(self, rng: Any) -> Optional[Path]:
        """Sample an opponent ONNX path using PFSP mixture weights."""
        anchor_ok = self.anchor_path.exists()
        snaps = [Path(s["path"]) for s in self.manifest.get("snapshots", []) if Path(s.get("path", "")).exists()]
        latest = snaps[-1] if snaps else None
        historical = snaps[:-1] if len(snaps) > 1 else snaps

        u = float(rng.random()) if hasattr(rng, "random") else 0.0
        if u < self.anchor_prob and anchor_ok:
            return self.anchor_path
        if u < self.anchor_prob + self.latest_prob and latest is not None:
            return latest
        if historical:
            idx = int(rng.randrange(len(historical))) if hasattr(rng, "randrange") else int(rng.integers(0, len(historical)))
            return historical[idx]
        if latest is not None:
            return latest
        return self.anchor_path if anchor_ok else None
