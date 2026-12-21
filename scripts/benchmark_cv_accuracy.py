"""Offline Real-Client CV Accuracy, Latency & Fault-Injection Benchmark Harness.

Evaluates `MCGGCVAdapter.parse_frame()` and `LiveGameTracker` on real or synthetic
MCGG client screenshots without requiring a live game window. Strictly advisory/read-only.

Usage:
    python scripts/benchmark_cv_accuracy.py --snapshots-dir ./screenshots --report-out cv_audit.json
    python scripts/benchmark_cv_accuracy.py --snapshots-dir ./screenshots --dump-roi-debug ./roi_debug --fault-injection
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config_loader import load_config
from src.cv_adapter import FrameParseResult, LiveGameTracker, MCGGCVAdapter
from src.state_schema import encode_observation, legal_action_mask


def _draw_roi_boxes(adapter: MCGGCVAdapter, bgr: np.ndarray, parsed: FrameParseResult) -> np.ndarray:
    vis = adapter.draw_debug_overlay(bgr, parsed)
    h, w = vis.shape[:2]
    palette = {
        "round_pill": (0, 255, 255),
        "gold_circle": (0, 215, 255),
        "gold_digits": (0, 165, 255),
        "level_text": (255, 220, 0),
        "xp_cost_text": (255, 180, 0),
        "shop_icon_strip": (255, 128, 0),
        "bench_icon_strip": (0, 255, 128),
        "board_icon_region": (180, 255, 0),
        "scout_return_button": (0, 255, 255),
        "card_left_art": (255, 0, 255),
        "card_right_art": (255, 0, 255),
        "card_left_white_box": (255, 180, 255),
        "card_right_white_box": (255, 180, 255),
        "equipment_choice_region": (255, 255, 255),
        "gogo_box_arena": (255, 140, 60),
    }
    for name, color in palette.items():
        box = adapter.rois.get(name)
        if not isinstance(box, list) or len(box) != 4:
            continue
        x1, y1, x2, y2 = [int(round(box[0] * w)), int(round(box[1] * h)), int(round(box[2] * w)), int(round(box[3] * h))]
        cv2.rectangle(vis, (x1, y1), (x2, y2), color, 1)
        cv2.putText(vis, name, (x1 + 2, max(12, y1 + 11)), cv2.FONT_HERSHEY_SIMPLEX, 0.32, color, 1, cv2.LINE_AA)
    return vis


def run_fault_injection_checks(config: Any) -> Dict[str, Any]:
    """Perturb parsed GameStates (gold +/-2, dropped bench unit, missed card_phase_active)
    and verify legal_action_mask & observation encoding stay 100% valid, finite, and non-empty.
    """
    tracker = LiveGameTracker(config=config)
    scenarios: List[Tuple[str, FrameParseResult]] = [
        ("baseline_prep", FrameParseResult(latency_ms=1.0, client_size=(1280, 720), screen_mode="PREP", round_num=5, gold=14, level=5, self_hp=88, alive_bots_count=7)),
        ("gold_misread_minus2", FrameParseResult(latency_ms=1.0, client_size=(1280, 720), screen_mode="PREP", round_num=5, gold=0, level=5, self_hp=88, alive_bots_count=7)),
        ("gold_misread_plus2_overflow", FrameParseResult(latency_ms=1.0, client_size=(1280, 720), screen_mode="PREP", round_num=5, gold=99, level=5, self_hp=88, alive_bots_count=7)),
        ("dropped_bench_and_board", FrameParseResult(latency_ms=1.0, client_size=(1280, 720), screen_mode="PREP", round_num=8, gold=10, level=6, self_hp=72, alive_bots_count=6, bench_units=[], board_units=[])),
        ("missed_card_phase_active", FrameParseResult(latency_ms=1.0, client_size=(1280, 720), screen_mode="GOGO_CARD_SELECT", round_num=7, gold=12, level=6, self_hp=78, card_phase_active=False, card_titles=[], card_archetypes=[])),
        ("active_card_phase_unknown_ids", FrameParseResult(latency_ms=1.0, client_size=(1280, 720), screen_mode="GOGO_CARD_SELECT", round_num=7, gold=12, level=6, self_hp=78, card_phase_active=True, card_titles=["Unknown Card", "Unknown Card"], card_archetypes=["economy", "combat_buff"], card_offer_ids=[None, None], card_offer_confidences=[0.0, 0.0], card_rerolls_left=2)),
    ]
    results: List[Dict[str, Any]] = []
    all_passed = True
    for name, frame in scenarios:
        tracker.update(frame)
        gs = tracker.to_game_state()
        mask = legal_action_mask(gs, config)
        obs = encode_observation(gs, config)
        obs_arr = np.asarray(obs, dtype=np.float32)
        n_legal = int(sum(1 for m in mask if int(m) == 1))
        finite = bool(np.all(np.isfinite(obs_arr)))
        ok = (n_legal >= 1) and finite and (len(mask) == 65) and (obs_arr.shape[0] == 1759)
        if not ok:
            all_passed = False
        results.append(
            {
                "scenario": name,
                "legal_actions": n_legal,
                "obs_dim": int(obs_arr.shape[0]),
                "obs_finite": finite,
                "passed": ok,
            }
        )
    return {"passed": all_passed, "scenarios": results}


def run_benchmark(
    snapshots_dir: Path,
    project_root: Path,
    config_path: Optional[Path] = None,
    cv_rois_path: Optional[Path] = None,
    dump_roi_debug: Optional[Path] = None,
    fault_injection: bool = False,
    repeat_pass_for_cache: bool = True,
    cv_conf_threshold: float = 0.55,
) -> Dict[str, Any]:
    cfg_p = config_path or (project_root / "configs" / "mcgg_config.json")
    cfg = load_config(cfg_p)
    adapter = MCGGCVAdapter(project_root=project_root, config=cfg, roi_config_path=cv_rois_path)
    tracker = LiveGameTracker(config=cfg, roi_cfg=adapter.roi_cfg)

    exts = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
    img_paths = sorted([p for p in snapshots_dir.iterdir() if p.is_file() and p.suffix.lower() in exts])
    if dump_roi_debug is not None:
        dump_roi_debug.mkdir(parents=True, exist_ok=True)

    cold_latencies: List[float] = []
    warm_latencies: List[float] = []
    per_frame: List[Dict[str, Any]] = []
    mode_counts: Dict[str, int] = {}
    gt_scores: Dict[str, List[int]] = {k: [] for k in ("screen_mode", "gold", "hp", "level", "round", "card_phase_active")}
    legal_valid_count = 0
    low_conf_count = 0

    for p in img_paths:
        bgr = cv2.imread(str(p))
        if bgr is None:
            continue
        t0 = time.perf_counter()
        parsed = adapter.parse_frame(bgr)
        cold_ms = (time.perf_counter() - t0) * 1000.0
        cold_latencies.append(cold_ms)

        warm_ms = cold_ms
        if repeat_pass_for_cache:
            t1 = time.perf_counter()
            _ = adapter.parse_frame(bgr)
            warm_ms = (time.perf_counter() - t1) * 1000.0
            warm_latencies.append(warm_ms)

        tracker.update(parsed)
        gs = tracker.to_game_state()
        mask = legal_action_mask(gs, cfg)
        if sum(1 for m in mask if int(m) == 1) >= 1:
            legal_valid_count += 1

        icon_confs = [float(s.confidence) for s in parsed.shop_slots if s.unit_id] + [float(u.confidence) for u in parsed.board_units + parsed.bench_units]
        frame_conf = (sum(icon_confs) / len(icon_confs)) if icon_confs else (1.0 if parsed.screen_mode in ("GO_GO_BOX", "SCOUTING_ENEMY", "GOGO_CARD_SELECT") else 0.50)
        if frame_conf < float(cv_conf_threshold):
            low_conf_count += 1

        mode_counts[parsed.screen_mode] = mode_counts.get(parsed.screen_mode, 0) + 1

        gt_path = p.with_suffix(".json")
        gt_eval: Dict[str, Any] = {}
        if gt_path.exists():
            try:
                gt = json.loads(gt_path.read_text(encoding="utf-8"))
                for gk, pred_v in [
                    ("screen_mode", parsed.screen_mode),
                    ("gold", parsed.gold),
                    ("hp", parsed.self_hp),
                    ("level", parsed.level),
                    ("round", parsed.round_num),
                    ("card_phase_active", parsed.card_phase_active),
                ]:
                    if gk in gt and gt[gk] is not None:
                        hit = int(pred_v == gt[gk])
                        gt_scores[gk].append(hit)
                        gt_eval[gk] = {"gt": gt[gk], "pred": pred_v, "exact": bool(hit)}
            except Exception as exc:
                gt_eval["error"] = str(exc)

        if dump_roi_debug is not None:
            vis = _draw_roi_boxes(adapter, bgr, parsed)
            cv2.imwrite(str(dump_roi_debug / f"debug_{p.stem}.png"), vis)

        per_frame.append(
            {
                "file": p.name,
                "client_size": list(parsed.client_size),
                "screen_mode": parsed.screen_mode,
                "cold_ms": round(cold_ms, 2),
                "warm_ms": round(warm_ms, 2),
                "gold": parsed.gold,
                "level": parsed.level,
                "hp": parsed.self_hp,
                "round_num": parsed.round_num,
                "card_phase_active": parsed.card_phase_active,
                "shop_detected": len([s for s in parsed.shop_slots if s.unit_id]),
                "bench_detected": len(parsed.bench_units),
                "board_detected": len(parsed.board_units),
                "proxy_confidence": round(frame_conf, 3),
                "gt_eval": gt_eval,
            }
        )

    n_frames = len(per_frame)
    gt_accuracy = {k: round(sum(v) / len(v), 4) if v else None for k, v in gt_scores.items()}
    return {
        "snapshots_dir": str(snapshots_dir),
        "frames_evaluated": n_frames,
        "mode_distribution": mode_counts,
        "latency_cold_ms": {
            "mean": round(float(np.mean(cold_latencies)), 2) if cold_latencies else 0.0,
            "p50": round(float(np.percentile(cold_latencies, 50)), 2) if cold_latencies else 0.0,
            "p95": round(float(np.percentile(cold_latencies, 95)), 2) if cold_latencies else 0.0,
            "max": round(float(np.max(cold_latencies)), 2) if cold_latencies else 0.0,
        },
        "latency_warm_cached_ms": {
            "mean": round(float(np.mean(warm_latencies)), 2) if warm_latencies else 0.0,
            "p50": round(float(np.percentile(warm_latencies, 50)), 2) if warm_latencies else 0.0,
            "p95": round(float(np.percentile(warm_latencies, 95)), 2) if warm_latencies else 0.0,
            "max": round(float(np.max(warm_latencies)), 2) if warm_latencies else 0.0,
        },
        "profiler_stage_totals_ms": adapter.profiler.as_dict(),
        "legal_mask_validity_rate": round(legal_valid_count / max(1, n_frames), 4),
        "low_cv_conf_rate": round(low_conf_count / max(1, n_frames), 4),
        "ground_truth_exact_accuracy": gt_accuracy,
        "fault_injection": run_fault_injection_checks(cfg) if fault_injection else None,
        "frames": per_frame,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="MCGG Real-Client CV Accuracy & Latency Benchmark")
    parser.add_argument("--snapshots-dir", type=str, required=True, help="Directory containing .png/.jpg client screenshots.")
    parser.add_argument("--project-root", type=str, default=str(PROJECT_ROOT))
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--cv-rois", type=str, default=None)
    parser.add_argument("--dump-roi-debug", type=str, default=None, help="Optional dir to save ROI-annotated debug PNGs.")
    parser.add_argument("--fault-injection", action="store_true", help="Run mask/obs fault-injection stress checks.")
    parser.add_argument("--report-out", type=str, default=None, help="Optional JSON output report path.")
    args = parser.parse_args()

    rep = run_benchmark(
        snapshots_dir=Path(args.snapshots_dir),
        project_root=Path(args.project_root),
        config_path=Path(args.config) if args.config else None,
        cv_rois_path=Path(args.cv_rois) if args.cv_rois else None,
        dump_roi_debug=Path(args.dump_roi_debug) if args.dump_roi_debug else None,
        fault_injection=bool(args.fault_injection),
    )
    print(f"=== CV Benchmark Summary ({rep['frames_evaluated']} frames) ===")
    print("Modes:", rep["mode_distribution"])
    print("Cold Latency (ms):", rep["latency_cold_ms"])
    print("Warm Cached Latency (ms):", rep["latency_warm_cached_ms"])
    print("Legal Mask Validity:", f"{rep['legal_mask_validity_rate']*100:.1f}%")
    if rep["fault_injection"] is not None:
        print("Fault Injection Passed:", rep["fault_injection"]["passed"])
    if args.report_out:
        out_p = Path(args.report_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(rep, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"Saved report -> {out_p}")


if __name__ == "__main__":
    main()
