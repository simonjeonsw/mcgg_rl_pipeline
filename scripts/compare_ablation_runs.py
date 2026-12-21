"""Compare Multiple 3-Track Evaluation / Ablation Runs Side-by-Side.

Usage:
    python scripts/compare_ablation_runs.py --run base=eval_stage2_best_3track.json --run cand=eval_stage2_final_3track.json
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


def _paired_ttest(a: np.ndarray, b: np.ndarray) -> Tuple[float, float, Optional[float], int, int, int]:
    """Return (mean_diff_a_minus_b, t_stat, two_sided_p, wins_a, ties, losses_a) where lower is better."""
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    n = int(diff.size)
    mean_d = float(diff.mean()) if n > 0 else 0.0
    wins = int(np.sum(diff < -1e-9))
    ties = int(np.sum(np.abs(diff) <= 1e-9))
    losses = int(np.sum(diff > 1e-9))
    if n < 2:
        return mean_d, 0.0, None, wins, ties, losses
    sd = float(diff.std(ddof=1))
    if sd <= 1e-12:
        return mean_d, 0.0, 1.0, wins, ties, losses
    t_stat = mean_d / (sd / math.sqrt(n))
    try:
        from scipy import stats  # type: ignore

        _, p_raw = stats.ttest_rel(a, b)
        p_val: Optional[float] = float(p_raw)
    except Exception:
        p_val = float(math.erfc(abs(t_stat) / math.sqrt(2.0)))
    return mean_d, float(t_stat), p_val, wins, ties, losses


def compare_runs(run_specs: List[Tuple[str, Path]]) -> Dict[str, Any]:
    loaded: List[Tuple[str, Path, Dict[str, Any]]] = []
    for label, path in run_specs:
        loaded.append((label, path, json.loads(path.read_text(encoding="utf-8"))))

    anchors = {str(d.get("track2_anchor_onnx_path") or "") for _, _, d in loaded if d.get("league_eval_summary")}
    anchor_parity_ok = len(anchors) <= 1
    rows: List[Dict[str, Any]] = []
    base_label, _, base_data = loaded[0]

    for label, path, d in loaded:
        h = d.get("final_eval_summary") or {}
        l = d.get("league_eval_summary") or {}
        c = d.get("cv_occluded_eval_summary") or {}
        t1 = h.get("avg_placement")
        t2 = l.get("avg_placement")
        t3 = c.get("avg_placement")
        comp = d.get("best_selection_score")
        if comp is None and t1 is not None and t2 is not None:
            comp = round(0.5 * float(t1) + 0.5 * float(t2), 4)

        paired_vs_base: Dict[str, Any] = {}
        if label != base_label:
            for tk, tname in [
                ("post_train_eval_50_episodes", "track1"),
                ("league_eval_50_episodes", "track2"),
                ("cv_occluded_eval_50_episodes", "track3"),
            ]:
                p_base = (base_data.get(tk) or {}).get("per_commander_avg_placement") or {}
                p_cur = (d.get(tk) or {}).get("per_commander_avg_placement") or {}
                common = sorted(set(p_base.keys()) & set(p_cur.keys()))
                if common:
                    va = np.array([float(p_cur[k]) for k in common])
                    vb = np.array([float(p_base[k]) for k in common])
                    md, ts, pv, w, ti, lo = _paired_ttest(va, vb)
                    deltas = sorted([(float(p_cur[k]) - float(p_base[k]), k) for k in common])
                    paired_vs_base[tname] = {
                        "n_commanders": len(common),
                        "delta_vs_base": round(md, 4),
                        "t_stat": round(ts, 4),
                        "p_value": round(pv, 4) if pv is not None else None,
                        "wtl": f"{w}W/{ti}T/{lo}L",
                        "top3_improved": [(k, round(dv, 3)) for dv, k in deltas[:3]],
                        "top3_regressed": [(k, round(dv, 3)) for dv, k in deltas[-3:][::-1]],
                    }

        rows.append(
            {
                "label": label,
                "path": str(path),
                "architecture": d.get("architecture"),
                "discount_mode": d.get("discount_mode"),
                "track1_avg_pl": t1,
                "track1_top4": h.get("top4_rate"),
                "track1_win1": h.get("win1_rate"),
                "track2_avg_pl": t2,
                "track2_top4": l.get("top4_rate"),
                "track2_win1": l.get("win1_rate"),
                "track3_avg_pl": t3,
                "sim_to_real_drop": d.get("sim_to_real_drop"),
                "composite": comp,
                "track2_anchor": d.get("track2_anchor_onnx_path"),
                "paired_vs_base": paired_vs_base,
            }
        )

    return {
        "baseline_label": base_label,
        "anchor_parity_ok": anchor_parity_ok,
        "anchors_seen": sorted(a for a in anchors if a),
        "runs": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare MCGG 3-Track Ablation Runs")
    parser.add_argument("--run", action="append", required=True, help="Run spec in form label=path/to/eval.json (first is baseline).")
    parser.add_argument("--json-out", type=str, default=None, help="Optional JSON output report path.")
    args = parser.parse_args()

    specs: List[Tuple[str, Path]] = []
    for item in args.run:
        if "=" not in item:
            raise ValueError(f"Invalid --run {item!r}; expected label=path")
        lbl, p_str = item.split("=", 1)
        specs.append((lbl.strip(), Path(p_str.strip())))

    res = compare_runs(specs)
    print(f"=== MCGG 3-Track Ablation Comparison (baseline={res['baseline_label']}, anchor_parity={res['anchor_parity_ok']}) ===")
    print(f"{'Label':<22} | {'Arch':<18} | {'Disc':<14} | {'T1_Heur':>7} | {'T2_AI':>7} | {'T2_Win1':>7} | {'T3_CV':>7} | {'Drop':>7} | {'Comp':>7}")
    for r in res["runs"]:
        t1 = f"{r['track1_avg_pl']:.3f}" if r["track1_avg_pl"] is not None else "N/A"
        t2 = f"{r['track2_avg_pl']:.3f}" if r["track2_avg_pl"] is not None else "N/A"
        w2 = f"{r['track2_win1']*100:5.1f}%" if r["track2_win1"] is not None else "N/A"
        t3 = f"{r['track3_avg_pl']:.3f}" if r["track3_avg_pl"] is not None else "N/A"
        dr = f"{r['sim_to_real_drop']:+.3f}" if r["sim_to_real_drop"] is not None else "N/A"
        cp = f"{r['composite']:.4f}" if r["composite"] is not None else "N/A"
        print(f"{r['label']:<22} | {str(r['architecture'] or '?'):<18} | {str(r['discount_mode'] or '?'):<14} | {t1:>7} | {t2:>7} | {w2:>7} | {t3:>7} | {dr:>7} | {cp:>7}")
        for tk, st in r["paired_vs_base"].items():
            print(f"    vs {res['baseline_label']} [{tk}]: delta={st['delta_vs_base']:+.4f}, t={st['t_stat']:+.3f}, p={st['p_value']}, {st['wtl']}")

    if args.json_out:
        out_p = Path(args.json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"Saved comparison JSON -> {out_p}")


if __name__ == "__main__":
    main()
