"""Advisory-only real-time HUD overlay for Magic Chess: Go Go (v2).

Strict Safety Policy:
- Passive screen capture via `MCGGScreenCapturer` (`mss` + Win32 client rect).
- ZERO process memory reading, ZERO DLL injection, ZERO input automation.
- Always-on-top semi-transparent HUD with toggleable Win32 click-through (`F8`).
"""

from __future__ import annotations

import argparse
import ctypes
import json
import logging

logger = logging.getLogger(__name__)
import queue
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

try:
    import cv2  # type: ignore
except ImportError:  # pragma: no cover
    cv2 = None  # type: ignore
import numpy as np

from src.config_loader import MCGGConfig, load_config, resolve_project_root
import tempfile
from src.visual_db import detect_onnx_obs_schema, load_visual_db_config
from src.cv_adapter import FrameParseResult, LiveGameTracker, MCGGCVAdapter, MCGGScreenCapturer
from src.cv_stub_and_guard import DEFAULT_SAFETY_POLICY, assert_advisory_only
from src.live_advisory import enrich_cv_game_state, recommend_action_for_state
from src.local_infer_runner import load_commander_synergy_priors, recommend_action
from src.meta_comps import load_meta_comps, match_best_meta_comps
from src.state_schema import (
    compute_active_synergies,
    get_action_space_size,
    get_observation_size,
    resolve_obs_schema_for_onnx,
)


# Win32 constants for click-through & global hotkeys
_GWL_EXSTYLE = -20
_WS_EX_LAYERED = 0x00080000
_WS_EX_TRANSPARENT = 0x00000020
_VK_F7 = 0x76
_VK_F8 = 0x77
_VK_F9 = 0x78
_VK_F10 = 0x79


def compute_frame_cv_confidence(parsed: Any) -> float:
    """Compute normalized [0.0, 1.0] CV recognition confidence from a parsed frame.

    Combines HUD signal completeness (gold, round, level, hp) with mean detection
    confidences across recognized shop/board/bench slots so low-confidence frames
    can safely bypass 1-step lookahead and display `[LOW CV CONF]`.
    """
    hud_fields = (
        getattr(parsed, "gold", None),
        getattr(parsed, "round_num", None),
        getattr(parsed, "level", None),
        getattr(parsed, "self_hp", None),
    )
    hud_score = sum(1.0 for v in hud_fields if v is not None) / 4.0
    det_confs: List[float] = []
    for sl in getattr(parsed, "shop_slots", []) or []:
        if getattr(sl, "unit_id", None) is not None:
            det_confs.append(float(getattr(sl, "confidence", 0.0)))
    for u in getattr(parsed, "board_units", []) or []:
        det_confs.append(float(getattr(u, "confidence", 0.0)))
    for u in getattr(parsed, "bench_units", []) or []:
        det_confs.append(float(getattr(u, "confidence", 0.0)))
    if not det_confs:
        return round(0.5 * hud_score, 4)
    det_mean = sum(max(0.0, min(1.0, c)) for c in det_confs) / len(det_confs)
    return round(max(0.0, min(1.0, 0.4 * hud_score + 0.6 * det_mean)), 4)


def load_validated_onnx_session(onnx_path: Path, config: MCGGConfig) -> Tuple[Optional[Any], str]:
    """Load ONNX Runtime session once if file exists and matches current v2 obs_n/action_n."""
    if not onnx_path.exists():
        return None, "HEURISTIC (no ppo_mcgg.onnx)"
    try:
        import onnxruntime as ort  # type: ignore

        sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        in_shape = sess.get_inputs()[0].shape
        out_shape = sess.get_outputs()[0].shape
        exp_obs = get_observation_size(config)
        exp_act = get_action_space_size(config)
        in_dim = in_shape[-1] if isinstance(in_shape, list) and len(in_shape) >= 2 else None
        out_dim = out_shape[-1] if isinstance(out_shape, list) and len(out_shape) >= 2 else None
        explicit_ver = getattr(config, "explicit_obs_schema_version", None)
        det = (
            detect_onnx_obs_schema(
                onnx_path,
                config=config,
                explicit_version=explicit_ver,
                known_in_dim=in_dim,
                known_out_dim=out_dim,
            )
            if in_dim is not None
            else None
        )
        resolve_obs_schema_for_onnx(onnx_path, config, onnx_session=sess)
        exp_obs = get_observation_size(config)
        if in_dim != exp_obs or out_dim != exp_act:
            return None, f"HEURISTIC (ONNX mismatch {in_dim}->{out_dim} != {exp_obs}->{exp_act})"
        if det is not None:
            return sess, det["hud_badge"]
        return sess, f"ONNX v{config.obs_schema_version}"
    except Exception as exc:
        return None, f"HEURISTIC ({exc.__class__.__name__})"


def run_headless_image(
    project_root: Path,
    image_path: Path,
    onnx_path: Optional[Path] = None,
    cv_confidence_threshold: float = 0.55,
) -> Dict[str, Any]:
    """Run full CV -> Tracker -> Inference pipeline on an offline image without opening a GUI."""
    assert_advisory_only(DEFAULT_SAFETY_POLICY)
    config = load_config(project_root / "configs" / "mcgg_config.json")
    adapter = MCGGCVAdapter(project_root=project_root, config=config)
    tracker = LiveGameTracker(config, roi_cfg=adapter.roi_cfg)
    resolved_onnx = onnx_path or (project_root / "checkpoints" / "ppo_mcgg.onnx")
    sess, backend_label = load_validated_onnx_session(resolved_onnx, config)

    bgr = cv2.imdecode(np.fromfile(str(image_path), dtype=np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")

    parsed = adapter.parse_frame(bgr)
    raw_obs = tracker.update(parsed)
    cv_conf = compute_frame_cv_confidence(parsed)
    low_cv_conf = cv_conf < float(cv_confidence_threshold)
    state_now, enrich_meta = enrich_cv_game_state(raw_obs, config, roi_cfg=adapter.roi_cfg)
    low_card_ocr = bool(enrich_meta.get("low_card_ocr", False))
    rec = recommend_action_for_state(
        state_now,
        config,
        onnx_session=sess,
        lookahead_k=(1 if (low_cv_conf or low_card_ocr) else 3),
        low_card_ocr=low_card_ocr,
    )
    eq_rec = adapter.recommend_equipment_choice(parsed.equipment_choices, raw_obs["board"]) if parsed.equipment_choices else None
    meta_comps = load_meta_comps(config, project_root=project_root)
    comp_guide = match_best_meta_comps(
        state_now.board,
        state_now.bench,
        config,
        meta_comps=meta_comps,
        commander_id=tracker.commander_id,
        top_k=2,
    )

    return {
        "advisory_only": True,
        "image": str(image_path),
        "backend_status": backend_label,
        "screen_mode": parsed.screen_mode,
        "latency_ms": parsed.latency_ms,
        "cv_confidence": cv_conf,
        "low_cv_conf": low_cv_conf,
        "low_card_ocr": low_card_ocr,
        "card_enrichment": enrich_meta,
        "hud": {
            "stage_round": tracker.stage_round_label,
            "round_num": tracker.round_num,
            "hp": tracker.hp,
            "gold": tracker.gold,
            "level": tracker.level,
            "alive_bots_count": tracker.alive_bots_count,
        },
        "shop_slots": [
            {
                "slot": sl.slot_index + 1,
                "unit_id": sl.unit_id,
                "unit_name": sl.unit_name,
                "cost": sl.cost,
                "pool": f"{sl.pool_remaining}/{sl.pool_total}" if sl.pool_remaining is not None else None,
                "alert": sl.alert,
            }
            for sl in tracker.last_shop_slots
        ],
        "bench_count": len(raw_obs["bench"]),
        "board_count": len(raw_obs["board"]),
        "cards": {
            "active": tracker.card_phase_active,
            "titles": tracker.card_titles,
            "archetypes": tracker.card_offers,
            "rerolls_left": tracker.card_rerolls_left,
        },
        "equipment_choices": parsed.equipment_choices,
        "equipment_recommendation": eq_rec,
        "meta_comp_guide": comp_guide,
        "recommendation": rec,
    }


class MCGGOverlayApp:
    """Always-on-top dark transparent advisory HUD with background CV polling & Win32 click-through."""

    def __init__(
        self,
        project_root: Path,
        onnx_path: Optional[Path] = None,
        interval_ms: int = 350,
        pos_x: int = 16,
        pos_y: int = 60,
        preview_image: Optional[Path] = None,
        cv_confidence_threshold: Optional[float] = None,
        hud_width: int = 460,
        hud_font_scale: float = 1.0,
        hud_max_height_ratio: float = 0.90,
        ocr_threads: int = 2,
        lookahead_skip_prob: float = 0.85,
        snapshot_fresh_capture: bool = True,
        obs_schema_version: Optional[str] = None,
    ) -> None:
        assert_advisory_only(DEFAULT_SAFETY_POLICY)
        import tkinter as tk

        self.tk = tk
        self.project_root = project_root
        self.hud_width = max(320, int(hud_width))
        self.hud_font_scale = max(0.7, min(1.8, float(hud_font_scale)))
        self.hud_max_height_ratio = max(0.5, min(0.98, float(hud_max_height_ratio)))
        self.ocr_threads = max(1, int(ocr_threads))
        self.lookahead_skip_prob = max(0.0, min(1.0, float(lookahead_skip_prob)))
        self.snapshot_fresh_capture = bool(snapshot_fresh_capture)
        self.config = load_config(project_root / "configs" / "mcgg_config.json")
        if obs_schema_version is not None:
            self.config.raw["obs_schema_version"] = str(obs_schema_version)
        self.adapter = MCGGCVAdapter(project_root=project_root, config=self.config)
        if hasattr(self.adapter, "set_ocr_threads"):
            self.adapter.set_ocr_threads(self.ocr_threads)
        tpl_dir_s = getattr(self.adapter, "_template_dir_resolved", None)
        print(
            f"[overlay_advisor] templates={len(self.adapter.templates)}/{len(self.config.synergies)} "
            f"(dir={tpl_dir_s}) | card_visual_db={len(getattr(self.adapter.card_visual_db, '_entries', {}))} "
            f"| digit_db={len(self.adapter.digit_db.templates)}"
        )
        self.tracker = LiveGameTracker(self.config, roi_cfg=self.adapter.roi_cfg)
        self.capturer = MCGGScreenCapturer(self.adapter.roi_cfg.get("window_title_keywords"))
        cfg_cv_thresh = float(self.adapter.roi_cfg.get("matching", {}).get("cv_confidence_threshold", 0.55))
        self.cv_confidence_threshold = (
            float(cv_confidence_threshold) if cv_confidence_threshold is not None else cfg_cv_thresh
        )

        resolved_onnx = onnx_path or (project_root / "checkpoints" / "ppo_mcgg.onnx")
        self.onnx_session, self.backend_label = load_validated_onnx_session(resolved_onnx, self.config)
        self.meta_comps = load_meta_comps(self.config, project_root=self.project_root)
        self.commander_synergy_priors = load_commander_synergy_priors(self.project_root)
        self.commander_synergy_display = self._load_commander_synergy_display(self.project_root)

        self.interval_s = max(0.15, interval_ms / 1000.0)
        self.preview_image = preview_image
        self.paused = False
        self.click_through = False
        self.stop_event = threading.Event()
        self.ui_queue: "queue.Queue[Dict[str, Any]]" = queue.Queue(maxsize=4)
        self._last_frame_lock = threading.Lock()
        self._tracker_lock = threading.Lock()
        self._last_bgr: Optional[np.ndarray] = None
        self._last_parsed: Optional[FrameParseResult] = None
        self._prev_key_down: Dict[int, bool] = {_VK_F7: False, _VK_F8: False, _VK_F9: False, _VK_F10: False}
        self._drag_offset = (0, 0)

        self._build_ui(pos_x, pos_y)
        self._worker_thread = threading.Thread(target=self._poll_loop, daemon=True)
        self._worker_thread.start()

    def _build_ui(self, pos_x: int, pos_y: int) -> None:
        enable_windows_dpi_awareness()
        tk = self.tk
        self.root = tk.Tk()
        self.root.title("MCGG RL Advisor Overlay")
        self.root.overrideredirect(True)
        self.root.attributes("-topmost", True)
        self.root.attributes("-alpha", 0.89)
        self.root.configure(bg="#0F172A")
        hud_w = int(getattr(self, "hud_width", 460))
        max_h = int(self.root.winfo_screenheight() * float(getattr(self, "hud_max_height_ratio", 0.90)))
        self.root.geometry(f"{hud_w}x{min(680, max(480, max_h))}+{pos_x}+{pos_y}")

        # Outer border frame
        outer = tk.Frame(self.root, bg="#1E293B", padx=1, pady=1)
        outer.pack(fill="both", expand=True)
        body = tk.Frame(outer, bg="#0F172A", padx=10, pady=8)
        body.pack(fill="both", expand=True)

        # Draggable header
        hdr = tk.Frame(body, bg="#1E293B", padx=8, pady=5)
        hdr.pack(fill="x")
        hdr.bind("<ButtonPress-1>", self._start_drag)
        hdr.bind("<B1-Motion>", self._do_drag)

        title_lbl = tk.Label(
            hdr, text="MCGG Advisor (Read-Only)", fg="#38BDF8", bg="#1E293B", font=("Segoe UI", 10, "bold")
        )
        title_lbl.pack(side="left")
        title_lbl.bind("<ButtonPress-1>", self._start_drag)
        title_lbl.bind("<B1-Motion>", self._do_drag)

        is_onnx = self.onnx_session is not None
        onnx_tag = f"ONNX v{self.config.schema_version}"
        self.backend_lbl = tk.Label(
            hdr,
            text=f"[{onnx_tag if is_onnx else 'HEURISTIC'}]",
            fg="#34D399" if is_onnx else "#FBBF24",
            bg="#1E293B",
            font=("Consolas", 8, "bold"),
        )
        self.backend_lbl.pack(side="right")

        # Commander selector row (passes selected commander_id into LiveGameTracker)
        cmd_row = tk.Frame(body, bg="#0F172A")
        cmd_row.pack(fill="x", pady=(4, 0))
        tk.Label(cmd_row, text="Commander:", fg="#94A3B8", bg="#0F172A", font=("Segoe UI", 8, "bold")).pack(side="left")
        cmd_entries = self.config.raw.get("commander_archetypes", [])
        self._cmd_label_to_id: Dict[str, str] = {"(Auto / None)": ""}
        cmd_labels: List[str] = ["(Auto / None)"]
        for c_raw in cmd_entries:
            cid = str(c_raw.get("id", ""))
            cname = str(c_raw.get("name", cid))
            if cid:
                self._cmd_label_to_id[cname] = cid
                cmd_labels.append(cname)
        self._cmd_var = tk.StringVar(value=cmd_labels[0])
        cmd_menu = tk.OptionMenu(cmd_row, self._cmd_var, *cmd_labels, command=self._on_commander_selected)
        cmd_menu.config(
            bg="#1E293B", fg="#E2E8F0", activebackground="#334155", activeforeground="#FFFFFF",
            bd=0, highlightthickness=0, font=("Segoe UI", 8), padx=6, pady=1,
        )
        cmd_menu["menu"].config(bg="#1E293B", fg="#E2E8F0", font=("Segoe UI", 8))
        cmd_menu.pack(side="left", padx=(6, 0))
        tk.Label(cmd_row, text="Emblem:", fg="#94A3B8", bg="#0F172A", font=("Segoe UI", 8, "bold")).pack(side="left", padx=(10, 0))
        emb_entries = self.config.raw.get("emblem_archetypes", [])
        self._emblem_label_to_id: Dict[str, str] = {"None": ""}
        emb_labels: List[str] = ["None"]
        for e_raw in emb_entries:
            eid = str(e_raw.get("id", ""))
            ename = str(e_raw.get("name", eid))
            if eid:
                self._emblem_label_to_id[ename] = eid
                emb_labels.append(ename)
        self._emblem_var = tk.StringVar(value=emb_labels[0])
        emb_menu = tk.OptionMenu(cmd_row, self._emblem_var, *emb_labels, command=self._on_emblem_selected)
        emb_menu.config(
            bg="#1E293B", fg="#E2E8F0", activebackground="#334155", activeforeground="#FFFFFF",
            bd=0, highlightthickness=0, font=("Segoe UI", 8), padx=6, pady=1,
        )
        emb_menu["menu"].config(bg="#1E293B", fg="#E2E8F0", font=("Segoe UI", 8))
        emb_menu.pack(side="left", padx=(6, 0))

        # Commander empirical Top-3 synergy bar (loaded from checkpoints/synergy_experiment.json if present)
        self.cmd_syn_lbl = tk.Label(
            body,
            text="Best Synergies: Select Commander to view Top-3 CRN synergies",
            fg="#A7F3D0",
            bg="#0F172A",
            font=("Consolas", 8),
            anchor="w",
        )
        self.cmd_syn_lbl.pack(fill="x", pady=(2, 0))

        # Telemetry bar (dynamic wraplength prevents right-edge clipping of [LOW CV CONF])
        _wrap_px = max(300, hud_w - 34)
        self.status_lbl = tk.Label(
            body,
            text="Waiting for MagicChessGoGo window...",
            fg="#E2E8F0",
            bg="#0F172A",
            font=("Consolas", max(7, int(round(8.5 * getattr(self, "hud_font_scale", 1.0))))),
            anchor="w",
            justify="left",
            wraplength=_wrap_px,
        )
        self.status_lbl.pack(fill="x", pady=(6, 4))

        # Optional [ITEM PICK] advisory banner (shown when 3-choice equipment popup is visible)
        self.item_pick_lbl = tk.Label(
            body,
            text="",
            fg="#34D399",
            bg="#064E3B",
            font=("Consolas", 8, "bold"),
            anchor="w",
            padx=6,
            pady=3,
        )

        # Top-3 Recommendations Section
        tk.Label(
            body, text="TOP-3 RECOMMENDED ACTIONS", fg="#94A3B8", bg="#0F172A", font=("Segoe UI", 8, "bold"), anchor="w"
        ).pack(fill="x")

        self.rec_rows: List[Tuple[Any, Any]] = []
        rec_frame = tk.Frame(body, bg="#111827", padx=6, pady=5)
        rec_frame.pack(fill="x", pady=(2, 6))
        for i in range(3):
            row = tk.Frame(rec_frame, bg="#111827")
            row.pack(fill="x", pady=1)
            lbl = tk.Label(
                row,
                text=f"#{i + 1} -",
                fg="#F8FAFC" if i == 0 else "#CBD5E1",
                bg="#111827",
                font=("Consolas", 9, "bold" if i == 0 else "normal"),
                anchor="w",
            )
            lbl.pack(side="left", fill="x", expand=True)
            pct = tk.Label(
                row,
                text="",
                fg="#34D399" if i == 0 else "#64748B",
                bg="#111827",
                font=("Consolas", 9, "bold"),
                width=7,
                anchor="e",
            )
            pct.pack(side="right")
            self.rec_rows.append((lbl, pct))

        # Shop / Go Go Cards Section
        self.context_hdr = tk.Label(
            body, text="SHOP SLOTS & MERGE ALERTS", fg="#94A3B8", bg="#0F172A", font=("Segoe UI", 8, "bold"), anchor="w"
        )
        self.context_hdr.pack(fill="x")

        shop_frame = tk.Frame(body, bg="#111827", padx=6, pady=5)
        shop_frame.pack(fill="x", pady=(2, 6))
        self.shop_rows: List[Tuple[Any, Any]] = []
        for i in range(5):
            row = tk.Frame(shop_frame, bg="#111827")
            row.pack(fill="x", pady=1)
            left_l = tk.Label(row, text=f"[{i + 1}] -", fg="#E2E8F0", bg="#111827", font=("Consolas", 9), anchor="w")
            left_l.pack(side="left", fill="x", expand=True)
            right_l = tk.Label(row, text="", fg="#FACC15", bg="#111827", font=("Consolas", 8, "bold"), anchor="e")
            right_l.pack(side="right")
            self.shop_rows.append((left_l, right_l))

        # Board, Bench & Synergies Summary
        tk.Label(
            body, text="BOARD / BENCH / SYNERGIES", fg="#94A3B8", bg="#0F172A", font=("Segoe UI", 8, "bold"), anchor="w"
        ).pack(fill="x")
        self.roster_lbl = tk.Label(
            body,
            text="Board: -\nBench: -\nSynergies: -",
            fg="#CBD5E1",
            bg="#111827",
            font=("Consolas", 8),
            anchor="nw",
            justify="left",
            padx=6,
            pady=5,
            wraplength=340,
        )
        self.roster_lbl.pack(fill="both", expand=True, pady=(2, 6))

        # Goal Meta Comp & Positioning Guide (Season 8 configs/meta_comps.json)
        tk.Label(
            body, text="GOAL COMP & POSITIONING GUIDE", fg="#38BDF8", bg="#0F172A", font=("Segoe UI", 8, "bold"), anchor="w"
        ).pack(fill="x")
        self.comp_guide_lbl = tk.Label(
            body,
            text="Matching Season 8 meta comp...",
            fg="#E2E8F0",
            bg="#111827",
            font=("Consolas", 8),
            anchor="nw",
            justify="left",
            padx=6,
            pady=5,
            wraplength=_wrap_px,
        )
        self.comp_guide_lbl.pack(fill="x", pady=(2, 6))

        # Controls bar
        ctrl = tk.Frame(body, bg="#0F172A")
        ctrl.pack(fill="x")
        btn_style = {"bg": "#1E293B", "fg": "#E2E8F0", "activebackground": "#334155", "activeforeground": "#FFFFFF", "bd": 0, "font": ("Segoe UI", 8), "padx": 5, "pady": 3}
        tk.Button(ctrl, text="F7 Reset", command=self.reset_match, **btn_style).pack(side="left", padx=(0, 3))
        self.lock_btn = tk.Button(ctrl, text="F8 Lock", command=self.toggle_click_through, **btn_style)
        self.lock_btn.pack(side="left", padx=3)
        self.pause_btn = tk.Button(ctrl, text="F9 Pause", command=self.toggle_pause, **btn_style)
        self.pause_btn.pack(side="left", padx=3)
        tk.Button(ctrl, text="F10 Snap", command=self.save_debug_snapshot, **btn_style).pack(side="left", padx=3)
        tk.Button(ctrl, text="Quit", command=self.shutdown, bg="#7F1D1D", fg="#FEE2E2", bd=0, font=("Segoe UI", 8), padx=7, pady=3).pack(side="right")

        self.footer_note = tk.Label(
            body,
            text=f"Backend: {self.backend_label}",
            fg="#64748B",
            bg="#0F172A",
            font=("Segoe UI", 7),
            anchor="w",
        )
        self.footer_note.pack(fill="x", pady=(4, 0))

        self.root.after(100, self._ui_tick)

    @staticmethod
    def _load_commander_synergy_display(project_root: Path) -> Dict[str, List[Dict[str, Any]]]:
        """Load per-commander Top-3 display synergies preferring reliable activation (>= 40%)."""
        exp_path = Path(project_root) / "checkpoints" / "synergy_experiment.json"
        if not exp_path.exists():
            return {}
        try:
            data = json.loads(exp_path.read_text(encoding="utf-8"))
        except Exception:
            return {}

        rows_by_cmd: Dict[str, List[Dict[str, Any]]] = {}
        full_matrix = data.get("phase2_full_matrix")
        if isinstance(full_matrix, list) and full_matrix:
            for row in full_matrix:
                if isinstance(row, dict) and row.get("commander_id"):
                    rows_by_cmd.setdefault(str(row["commander_id"]), []).append(row)
        else:
            top3 = data.get("phase2_commander_best_synergies_top3")
            if isinstance(top3, dict):
                for cid, entries in top3.items():
                    if isinstance(entries, list):
                        rows_by_cmd[str(cid)] = [r for r in entries if isinstance(r, dict)]

        display: Dict[str, List[Dict[str, Any]]] = {}
        for cid, entries in rows_by_cmd.items():
            reliable = [r for r in entries if float(r.get("target_active_rate", 0.0)) >= 0.40]
            pool = reliable if reliable else entries
            pool.sort(
                key=lambda r: (
                    0
                    if (
                        float(r.get("delta_vs_free", 0.0)) >= 0.15
                        and float(r.get("t_stat_vs_free", 0.0)) >= 1.50
                    )
                    else 1,
                    -float(r.get("t_stat_vs_free", 0.0))
                    if (
                        float(r.get("delta_vs_free", 0.0)) >= 0.15
                        and float(r.get("t_stat_vs_free", 0.0)) >= 1.50
                    )
                    else float(r.get("avg_placement", 9.0)),
                    float(r.get("avg_placement", 9.0)),
                )
            )
            display[cid] = pool[:3]
        return display

    def _format_commander_top_synergies(self, cid: str) -> str:
        if not cid:
            return "Best Synergies: (no CRN data for selected Commander)"
        top3 = self.commander_synergy_display.get(cid) or self.commander_synergy_priors.get(cid, [])
        top3 = top3[:3]
        if not top3:
            return "Best Synergies: (no CRN data for selected Commander)"
        parts = []
        for e in top3:
            is_sig = (
                float(e.get("delta_vs_free", 0.0)) >= 0.15
                and float(e.get("t_stat_vs_free", 0.0)) >= 1.50
            )
            tag = "[+Δ]" if is_sig else ""
            parts.append(
                f"{e.get('synergy_name', e.get('target_synergy', '?'))} ({float(e.get('avg_placement', 0.0)):.2f}){tag}"
            )
        return "Best Synergies: " + " | ".join(parts)

    def _on_commander_selected(self, label: str) -> None:
        cid = self._cmd_label_to_id.get(label, "")
        lock = getattr(self, "_tracker_lock", None)
        if lock is not None:
            with lock:
                self.tracker.commander_id = cid
        else:
            self.tracker.commander_id = cid
        self.cmd_syn_lbl.config(text=self._format_commander_top_synergies(cid))
        self.footer_note.config(text=f"Commander set: {label} ({cid or 'none'})")

    def _on_emblem_selected(self, label: str) -> None:
        eid = self._emblem_label_to_id.get(label, "")
        lock = getattr(self, "_tracker_lock", None)
        if lock is not None:
            with lock:
                self.tracker.emblem_id = eid
        else:
            self.tracker.emblem_id = eid
        self.footer_note.config(text=f"Emblem set: {label} ({eid or 'none'})")

    def _start_drag(self, event: Any) -> None:
        if not self.click_through:
            self._drag_offset = (event.x, event.y)

    def _do_drag(self, event: Any) -> None:
        if not self.click_through:
            nx = self.root.winfo_x() + event.x - self._drag_offset[0]
            ny = self.root.winfo_y() + event.y - self._drag_offset[1]
            self.root.geometry(f"+{nx}+{ny}")

    def _apply_win32_click_through(self, enable: bool) -> None:
        if not hasattr(ctypes, "windll"):
            return
        try:
            hwnd = ctypes.windll.user32.GetParent(self.root.winfo_id()) or self.root.winfo_id()
            style = ctypes.windll.user32.GetWindowLongW(hwnd, _GWL_EXSTYLE)
            if enable:
                style = style | _WS_EX_LAYERED | _WS_EX_TRANSPARENT
            else:
                style = (style | _WS_EX_LAYERED) & ~_WS_EX_TRANSPARENT
            ctypes.windll.user32.SetWindowLongW(hwnd, _GWL_EXSTYLE, style)
        except Exception as exc:
            logger.debug("Overlay non-fatal error: %s", exc)

    def toggle_click_through(self) -> None:
        self.click_through = not self.click_through
        self._apply_win32_click_through(self.click_through)
        self.lock_btn.config(
            text="F8 UNLOCK" if self.click_through else "F8 Lock",
            bg="#0369A1" if self.click_through else "#1E293B",
        )
        self.footer_note.config(
            text=("CLICK-THROUGH LOCKED (press F8 to unlock)" if self.click_through else f"Backend: {self.backend_label}")
        )

    def toggle_pause(self) -> None:
        self.paused = not self.paused
        self.pause_btn.config(
            text="F9 Resume" if self.paused else "F9 Pause",
            bg="#B45309" if self.paused else "#1E293B",
        )

    def reset_match(self) -> None:
        with self._tracker_lock:
            self.tracker.reset(preserve_selection=True)
        self.footer_note.config(text="Match tracker reset for new game.")

    def save_debug_snapshot(self) -> None:
        bgr: Optional[np.ndarray] = None
        parsed: Optional[FrameParseResult] = None
        if getattr(self, "snapshot_fresh_capture", True) and self.preview_image is None:
            try:
                fresh_bgr, _ = self.capturer.capture_client_bgr()
                if fresh_bgr is not None:
                    bgr = fresh_bgr
                    parsed = self.adapter.parse_frame(fresh_bgr)
            except Exception as snap_cap_exc:
                logger.debug("Fresh snapshot capture fallback to cached frame: %s", snap_cap_exc)
        if bgr is None or parsed is None:
            with self._last_frame_lock:
                bgr = None if self._last_bgr is None else self._last_bgr.copy()
                parsed = self._last_parsed
        if bgr is None or parsed is None:
            self.footer_note.config(text="No captured frame yet to snapshot.")
            return
        import tempfile as _tempfile

        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        fname = f"snap_{ts}_{parsed.screen_mode}.png"
        vis = self.adapter.draw_debug_overlay(bgr, parsed)
        ok, buf = cv2.imencode(".png", vis)
        if not ok:
            self.footer_note.config(text="Failed to encode debug snapshot PNG.")
            return
        raw_png = buf.tobytes()
        primary_dir = self.project_root / "debug_snapshots"
        fallback_dir = Path(_tempfile.gettempdir()) / "mcgg_debug_snapshots"
        saved_path: Optional[Path] = None
        for target_dir in (primary_dir, fallback_dir):
            try:
                target_dir.mkdir(parents=True, exist_ok=True)
                out_path = target_dir / fname
                out_path.write_bytes(raw_png)
                saved_path = out_path
                break
            except OSError as snap_exc:
                logger.warning("Debug snapshot write failed in %s: %s", target_dir, snap_exc)
        if saved_path is not None:
            self.footer_note.config(text=f"Saved debug snapshot: {saved_path}")
        else:
            self.footer_note.config(text="Failed to save debug snapshot (primary & temp dirs unavailable).")

    def _poll_global_hotkeys(self) -> None:
        if not hasattr(ctypes, "windll"):
            return
        user32 = ctypes.windll.user32
        mapping = {
            _VK_F7: self.reset_match,
            _VK_F8: self.toggle_click_through,
            _VK_F9: self.toggle_pause,
            _VK_F10: self.save_debug_snapshot,
        }
        for vk, fn in mapping.items():
            is_down = bool(user32.GetAsyncKeyState(vk) & 0x8000)
            if is_down and not self._prev_key_down[vk]:
                fn()
            self._prev_key_down[vk] = is_down

    def _poll_loop(self) -> None:
        preview_done = False
        while not self.stop_event.is_set():
            if self.paused:
                time.sleep(0.15)
                continue

            bgr: Optional[np.ndarray] = None
            if self.preview_image is not None:
                if preview_done:
                    time.sleep(0.3)
                    continue
                bgr = cv2.imdecode(np.fromfile(str(self.preview_image), dtype=np.uint8), cv2.IMREAD_COLOR)
                preview_done = True
            else:
                bgr, _ = self.capturer.capture_client_bgr()

            if bgr is None:
                self._push_ui({"waiting": True})
                time.sleep(0.5)
                continue

            try:
                parsed = self.adapter.parse_frame(bgr)
                with self._tracker_lock:
                    raw_obs = self.tracker.update(parsed)
                    tracker_snap = {
                        "commander_id": self.tracker.commander_id,
                        "stage_round_label": self.tracker.stage_round_label,
                        "round_num": self.tracker.round_num,
                        "hp": self.tracker.hp,
                        "gold": self.tracker.gold,
                        "level": self.tracker.level,
                        "alive_bots_count": self.tracker.alive_bots_count,
                        "commander_skill_ready_hint": bool(self.tracker.commander_skill_ready_hint),
                        "card_phase_active": bool(self.tracker.card_phase_active),
                        "card_titles": list(self.tracker.card_titles),
                        "card_offers": list(self.tracker.card_offers),
                        "card_rerolls_left": self.tracker.card_rerolls_left,
                        "last_shop_slots": [
                            (sl.slot_index + 1, sl.unit_name, sl.cost, sl.pool_remaining, sl.pool_total, sl.alert)
                            for sl in self.tracker.last_shop_slots
                        ],
                    }
                cv_conf = compute_frame_cv_confidence(parsed)
                low_cv_conf = cv_conf < self.cv_confidence_threshold
                state_now, enrich_meta = enrich_cv_game_state(
                    raw_obs, self.config, roi_cfg=self.adapter.roi_cfg
                )
                low_card_ocr = bool(enrich_meta.get("low_card_ocr", False))
                import random as _random
                skip_la = (
                    parsed.screen_mode not in ("SHOP_OPEN", "GOGO_CARD_SELECT")
                    and should_skip_lookahead(self.lookahead_skip_prob, _random.random())
                )
                rec = recommend_action_for_state(
                    state_now,
                    self.config,
                    onnx_session=self.onnx_session,
                    lookahead_k=(1 if (low_cv_conf or low_card_ocr or skip_la) else 3),
                    low_card_ocr=low_card_ocr,
                )
                with self._last_frame_lock:
                    self._last_bgr = bgr
                    self._last_parsed = parsed
                syns = compute_active_synergies(state_now.board, self.config)
                active_syns = sorted([(k, v) for k, v in syns.items() if v > 0], key=lambda kv: kv[1], reverse=True)
                eq_rec = (
                    self.adapter.recommend_equipment_choice(parsed.equipment_choices, raw_obs["board"])
                    if parsed.equipment_choices
                    else None
                )
                comp_guide = match_best_meta_comps(
                    state_now.board,
                    state_now.bench,
                    self.config,
                    meta_comps=self.meta_comps,
                    commander_id=tracker_snap["commander_id"],
                    top_k=2,
                )

                payload = {
                    "waiting": False,
                    "mode": parsed.screen_mode,
                    "latency_ms": parsed.latency_ms,
                    "cv_confidence": cv_conf,
                    "low_cv_conf": low_cv_conf,
                    "low_card_ocr": low_card_ocr,
                    "card_offer_ids": list(enrich_meta.get("card_offer_ids_resolved", [])),
                    "stage_round": tracker_snap["stage_round_label"],
                    "round_num": tracker_snap["round_num"],
                    "hp": tracker_snap["hp"],
                    "gold": tracker_snap["gold"],
                    "level": tracker_snap["level"],
                    "alive_total": tracker_snap["alive_bots_count"] + (1 if tracker_snap["hp"] > 0 else 0),
                    "top_3": rec.get("top_3_recommendations", []),
                    "equipment_rec": eq_rec,
                    "equipment_choices": list(parsed.equipment_choices),
                    "commander_skill_ready": tracker_snap["commander_skill_ready_hint"],
                    "card_active": tracker_snap["card_phase_active"],
                    "card_titles": tracker_snap["card_titles"],
                    "card_offers": tracker_snap["card_offers"],
                    "card_rerolls": tracker_snap["card_rerolls_left"],
                    "shop_slots": tracker_snap["last_shop_slots"],
                    "board_names": [
                        f"{self.config.unit_by_id[u.unit_id].name}({u.star}★)"
                        for u in state_now.board
                        if u.unit_id in self.config.unit_by_id
                    ],
                    "bench_names": [
                        f"{self.config.unit_by_id[u.unit_id].name}({u.star}★)"
                        for u in state_now.bench
                        if u is not None and u.unit_id in self.config.unit_by_id
                    ],
                    "active_syns": active_syns[:6],
                    "meta_comp_guide": comp_guide,
                }
                self._push_ui(payload)
            except Exception as exc:
                self._push_ui({"waiting": True, "error": str(exc)})

            time.sleep(self.interval_s)

    def _push_ui(self, payload: Dict[str, Any]) -> None:
        try:
            while self.ui_queue.full():
                self.ui_queue.get_nowait()
            self.ui_queue.put_nowait(payload)
        except Exception as exc:
            logger.debug("Overlay non-fatal error: %s", exc)

    def _ui_tick(self) -> None:
        if self.stop_event.is_set():
            return
        self._poll_global_hotkeys()
        latest = None
        while not self.ui_queue.empty():
            try:
                latest = self.ui_queue.get_nowait()
            except queue.Empty:
                break

        if latest is not None:
            if latest.get("waiting"):
                err = latest.get("error")
                self.status_lbl.config(
                    text=f"Error: {err}" if err else "Waiting for MagicChessGoGo window... (launch game)",
                    fg="#F87171" if err else "#94A3B8",
                )
            else:
                mode = latest["mode"]
                cmd_tag = " | [CMD READY]" if latest.get("commander_skill_ready") else ""
                conf_tag = " | [LOW CV CONF]" if latest.get("low_cv_conf") else ""
                card_ocr_tag = " | [LOW CARD OCR]" if latest.get("low_card_ocr") else ""
                warn_active = bool(latest.get("low_cv_conf") or latest.get("low_card_ocr"))
                self.status_lbl.config(
                    text=(
                        f"{mode} | {latest['stage_round']}(R{latest['round_num']}) "
                        f"| HP:{latest['hp']} | {latest['gold']}G | Lv.{latest['level']} "
                        f"| {latest['alive_total']}/8 | {latest['latency_ms']:.0f}ms{cmd_tag}{conf_tag}{card_ocr_tag}"
                    ),
                    fg="#F59E0B" if warn_active else "#E2E8F0",
                )
                top3 = latest.get("top_3", [])
                eq_rec = latest.get("equipment_rec")
                if mode == "GO_GO_BOX":
                    self.item_pick_lbl.config(
                        text="★ GO GO BOX — SELECT REWARD (Lowest-HP Draft Order) ★",
                        fg="#FDE047",
                        bg="#78350F",
                    )
                    if not self.item_pick_lbl.winfo_ismapped():
                        self.item_pick_lbl.pack(fill="x", pady=(0, 4), after=self.status_lbl)
                elif eq_rec:
                    self.item_pick_lbl.config(
                        text=f"[ITEM PICK] #{eq_rec['slot']} {eq_rec['item_name']} -> {eq_rec['carrier']} ({eq_rec['archetype']})",
                        fg="#34D399",
                        bg="#064E3B",
                    )
                    if not self.item_pick_lbl.winfo_ismapped():
                        self.item_pick_lbl.pack(fill="x", pady=(0, 4), after=self.status_lbl)
                else:
                    if self.item_pick_lbl.winfo_ismapped():
                        self.item_pick_lbl.pack_forget()
                for idx, (lbl, pct) in enumerate(self.rec_rows):
                    if idx < len(top3):
                        item = top3[idx]
                        lbl.config(text=f"#{idx + 1} {item['recommendation']}")
                        p_val = float(item.get("probability", 0.0)) * 100.0
                        pct.config(text=f"{p_val:5.1f}%" if p_val > 0 else "  -")
                    else:
                        lbl.config(text=f"#{idx + 1} -")
                        pct.config(text="")

                if latest.get("card_active"):
                    card_warn = " [LOW CARD OCR]" if latest.get("low_card_ocr") else ""
                    self.context_hdr.config(text=f"GO GO CARD SELECTION (Rerolls: {latest['card_rerolls']}){card_warn}")
                    titles = latest.get("card_titles", [])
                    archs = latest.get("card_offers", [])
                    for idx, (left_l, right_l) in enumerate(self.shop_rows):
                        if idx < len(titles):
                            arch = archs[idx] if idx < len(archs) else "?"
                            left_l.config(text=f"[Card {idx + 1}] {titles[idx]}", fg="#38BDF8")
                            right_l.config(text=f"[{arch}]", fg="#A78BFA")
                        else:
                            left_l.config(text="", fg="#64748B")
                            right_l.config(text="")
                else:
                    self.context_hdr.config(text="SHOP SLOTS & MERGE ALERTS")
                    s_slots = latest.get("shop_slots", [])
                    for idx, (left_l, right_l) in enumerate(self.shop_rows):
                        if idx < len(s_slots):
                            s_num, uname, cost, prem, ptot, alert = s_slots[idx]
                            if uname:
                                pool_s = f"{prem}/{ptot}" if prem is not None else "?/?"
                                left_l.config(text=f"[{s_num}] {uname:<10s} {cost or '?'}G  ({pool_s})", fg="#F8FAFC")
                                alert_color = "#FB923C" if "3★" in alert else ("#FACC15" if "2★" in alert else "#38BDF8")
                                right_l.config(text=alert, fg=alert_color)
                            else:
                                left_l.config(text=f"[{s_num}] (empty / bought)", fg="#64748B")
                                right_l.config(text="")
                        else:
                            left_l.config(text=f"[{idx + 1}] (open Shop [Space] to scan)", fg="#64748B")
                            right_l.config(text="")

                b_txt = ", ".join(latest.get("board_names", [])) or "-"
                bn_txt = ", ".join(latest.get("bench_names", [])) or "-"
                syn_txt = ", ".join(f"{k}:{v}" for k, v in latest.get("active_syns", [])) or "-"
                self.roster_lbl.config(text=f"Board({len(latest.get('board_names', []))}): {b_txt}\nBench({len(latest.get('bench_names', []))}): {bn_txt}\nSynergies: {syn_txt}")

                guide = latest.get("meta_comp_guide", [])
                if guide:
                    top_c = guide[0]
                    need_list = ", ".join(top_c.get("missing_core_names", [])[:4]) or "Complete!"
                    items_s = ", ".join(top_c.get("carry_items", [])[:2]) or "-"
                    pos_s = top_c.get("positioning_hint", "")
                    alt_s = f"\nAlt: [{guide[1]['tier']}] {guide[1]['name']} ({guide[1]['completion_pct']:.0f}%)" if len(guide) > 1 else ""
                    self.comp_guide_lbl.config(
                        text=(
                            f"[{top_c['tier']}] {top_c['name']} ({top_c['completion_pct']:.0f}% | {top_c['owned_core_count']}/{top_c['total_core_count']})\n"
                            f"Need: {need_list}\n"
                            f"Carry: {top_c['main_carry_name']} ({items_s})\n"
                            f"Pos: {pos_s}{alt_s}"
                        )
                    )
                else:
                    self.comp_guide_lbl.config(text="No meta comp template loaded.")

        self.root.after(100, self._ui_tick)

    def shutdown(self) -> None:
        self.stop_event.set()
        self.capturer.close()
        try:
            self.root.destroy()
        except Exception as exc:
            logger.debug("Overlay non-fatal error: %s", exc)

    def run(self) -> None:
        try:
            self.root.mainloop()
        finally:
            self.stop_event.set()
            self.capturer.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="MCGG Advisory-Only Real-Time HUD Overlay.")
    parser.add_argument("--project-root", type=str, default=None)
    parser.add_argument("--onnx", type=str, default=None, help="Optional path to v2 ppo_mcgg.onnx.")
    parser.add_argument(
        "--prefer-best-model",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="When --onnx is omitted, prefer checkpoints/best/ppo_mcgg_best.onnx over checkpoints/ppo_mcgg.onnx (default: True).",
    )
    parser.add_argument("--obs-schema-version", type=str, default=None, choices=["3.0.0"])
    parser.add_argument("--ocr-threads", type=int, default=2)
    parser.add_argument("--lookahead-skip-prob", type=float, default=0.85)
    parser.add_argument("--hud-width", type=int, default=460)
    parser.add_argument("--hud-font-scale", type=float, default=1.0)
    parser.add_argument("--hud-max-height-ratio", type=float, default=0.90)
    parser.add_argument("--snapshot-fresh-capture", action="store_true", default=True)
    parser.add_argument("--interval-ms", type=int, default=350, help="Screen capture polling interval in ms.")
    parser.add_argument("--x", type=int, default=16, help="Initial overlay X position.")
    parser.add_argument("--y", type=int, default=60, help="Initial overlay Y position.")
    parser.add_argument("--image", type=str, default=None, help="Open HUD previewing a static screenshot.")
    parser.add_argument("--headless-image", type=str, default=None, help="Run headless CV+Advisor on image and print JSON.")
    parser.add_argument("--cv-confidence-threshold", type=float, default=0.55, help="Minimum CV confidence before bypassing 1-step lookahead and showing [LOW CV CONF].")
    args = parser.parse_args()

    from src.rl_utils import resolve_commander_pool

    from src.rl_utils import resolve_default_onnx_path

    root = resolve_project_root(args.project_root)
    onnx_path = resolve_default_onnx_path(
        root,
        explicit_onnx=args.onnx,
        prefer_best=bool(args.prefer_best_model),
    )
    cfg_preview = load_config(root / "configs" / "mcgg_config.json")
    if args.obs_schema_version is not None:
        cfg_preview.raw["obs_schema_version"] = str(args.obs_schema_version)
    elif onnx_path is not None and onnx_path.exists():
        resolve_obs_schema_for_onnx(onnx_path, cfg_preview)
    print(
        f"[overlay_advisor] obs_schema_version={cfg_preview.obs_schema_version} "
        f"(obs_n={get_observation_size(cfg_preview)}, commanders={len(resolve_commander_pool(cfg_preview))})"
    )

    if args.headless_image:
        res = run_headless_image(
            root,
            Path(args.headless_image),
            onnx_path=onnx_path,
            cv_confidence_threshold=args.cv_confidence_threshold,
        )
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return

    app = MCGGOverlayApp(
        project_root=root,
        onnx_path=onnx_path,
        interval_ms=args.interval_ms,
        pos_x=args.x,
        pos_y=args.y,
        preview_image=Path(args.image) if args.image else None,
        cv_confidence_threshold=args.cv_confidence_threshold,
        hud_width=args.hud_width,
        hud_font_scale=args.hud_font_scale,
        hud_max_height_ratio=args.hud_max_height_ratio,
        ocr_threads=args.ocr_threads,
        lookahead_skip_prob=args.lookahead_skip_prob,
        snapshot_fresh_capture=args.snapshot_fresh_capture,
        obs_schema_version=args.obs_schema_version,
    )
    app.run()



# --- MCGG v2.8.2c Responsive DPI-Safe HUD & Fresh Snapshot Helpers ---
def enable_windows_dpi_awareness() -> bool:
    """Enable Windows Per-Monitor DPI awareness BEFORE tk.Tk() initialization."""
    if not hasattr(ctypes, "windll"):
        return False
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
        return True
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()
            return True
        except Exception:
            return False


def format_v282c_status_lines(
    mode: str,
    round_num: int,
    hp: int,
    gold: int,
    onnx_badge: str,
    active_syns: Optional[List[str]] = None,
    inactive_syns: Optional[List[str]] = None,
) -> Tuple[str, str]:
    """Build compact 2-line HUD status bar separating match state and active/inactive synergies."""
    m_lbl = "IDLE / MATCH ENDED" if str(mode).upper() in ("IDLE", "POST_MATCH") else str(mode).upper()
    line1 = f"{onnx_badge}  {m_lbl}  |  R{round_num}  HP {hp}  G {gold}"
    act = ",".join(active_syns[:4]) if active_syns else "-"
    ina = ",".join(inactive_syns[:3]) if inactive_syns else "-"
    line2 = f"Active: {act}  |  Inactive: {ina}"
    return line1, line2


def should_skip_lookahead(skip_prob: float, rng_val: float) -> bool:
    """Lookahead skip gate (default --lookahead-skip-prob 0.85)."""
    p = max(0.0, min(1.0, float(skip_prob)))
    return float(rng_val) < p


def write_fresh_debug_snapshot(
    project_root: Path,
    raw_bgr: np.ndarray,
    annotated_bgr: np.ndarray,
    meta: Dict[str, Any],
    primary_dir: Optional[Path] = None,
    fallback_dir: Optional[Path] = None,
) -> Dict[str, str]:
    """Save annotated PNG + _raw.png + _meta.json, falling back to temp dir on PermissionError/FileNotFoundError."""
    ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    mode = str(meta.get("screen_mode", "UNKNOWN"))
    stem = f"snap_{ts}_{mode}"
    target_dir = primary_dir if primary_dir is not None else (project_root / "debug_snapshots")
    fb_dir = fallback_dir if fallback_dir is not None else (Path(tempfile.gettempdir()) / "mcgg_debug_snapshots")

    used_fallback = False
    try:
        target_dir.mkdir(parents=True, exist_ok=True)
        test_probe = target_dir / f".write_test_{ts}"
        test_probe.write_bytes(b"ok")
        test_probe.unlink(missing_ok=True)
        out_dir = target_dir
    except (PermissionError, FileNotFoundError, OSError):
        fb_dir.mkdir(parents=True, exist_ok=True)
        out_dir = fb_dir
        used_fallback = True

    ann_path = out_dir / f"{stem}.png"
    raw_path = out_dir / f"{stem}_raw.png"
    meta_path = out_dir / f"{stem}_meta.json"

    if cv2 is not None:
        ok_a, buf_a = cv2.imencode(".png", annotated_bgr)
        if ok_a:
            ann_path.write_bytes(buf_a.tobytes())
        ok_r, buf_r = cv2.imencode(".png", raw_bgr)
        if ok_r:
            raw_path.write_bytes(buf_r.tobytes())
    meta_out = dict(meta)
    meta_out["used_fallback_dir"] = used_fallback
    meta_path.write_text(json.dumps(meta_out, indent=2, ensure_ascii=False), encoding="utf-8")
    return {
        "dir": str(out_dir),
        "annotated_png": str(ann_path),
        "raw_png": str(raw_path),
        "meta_json": str(meta_path),
        "used_fallback": str(used_fallback),
    }


if __name__ == "__main__":
    main()
