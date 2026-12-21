"""Passive screen-capture CV/OCR adapter & temporal game tracker for Magic Chess: Go Go.

Strict Safety Policy:
- Passive screen capture ONLY (`mss` + Windows client rect via Win32 `user32`).
- ZERO process memory reading, ZERO DLL injection, ZERO mouse/keyboard automation.
- Resolution-independent normalized ROIs loaded from `configs/cv_rois.json`.
"""

from __future__ import annotations

import ctypes
import logging

logger = logging.getLogger(__name__)
import difflib
import json
import re
import time
from dataclasses import dataclass, field
from collections import Counter, deque
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

try:
    import cv2  # type: ignore
except ImportError:  # pragma: no cover
    cv2 = None  # type: ignore
import numpy as np

from src.config_loader import MCGGConfig, load_config, resolve_config_path, resolve_project_root
from src.cv_stub_and_guard import (
    DEFAULT_SAFETY_POLICY,
    assert_advisory_only,
    parse_cv_observation_stub,
)
from src.state_schema import GameState, can_buy_and_merge, get_merge_count_for_unit
from src.visual_db import (
    CardVisualDB,
    DigitTemplateDB,
    DualRapidOCRAdapter,
    ROIChangeCache,
    StageLatencyProfiler,
    SynergyIconDB,
    build_hero_lookup_by_cost_synergies,
    classify_screen_mode_fast,
    load_visual_db_config,
    resolve_hero_by_cost_and_synergies,
)


# ---------------------------------------------------------------------------
# Passive Win32 Window Locator & Screen Capturer
# ---------------------------------------------------------------------------

class _RECT(ctypes.Structure):
    _fields_ = [("left", ctypes.c_long), ("top", ctypes.c_long), ("right", ctypes.c_long), ("bottom", ctypes.c_long)]


class _POINT(ctypes.Structure):
    _fields_ = [("x", ctypes.c_long), ("y", ctypes.c_long)]


class MCGGScreenCapturer:
    """Passively captures the MagicChessGoGo client area using Win32 rects + mss."""

    def __init__(self, title_keywords: Optional[List[str]] = None) -> None:
        assert_advisory_only(DEFAULT_SAFETY_POLICY)
        self.title_keywords = [k.lower() for k in (title_keywords or ["MagicChessGoGo", "Magic Chess"])]
        self._mss = None

    def _ensure_mss(self) -> Any:
        if self._mss is None:
            import mss  # type: ignore

            self._mss = mss.mss()
        return self._mss

    def find_game_client_rect(self) -> Optional[Dict[str, int]]:
        """Locate visible game window and return client screen rect {left, top, width, height}."""
        if not hasattr(ctypes, "windll"):
            return None
        user32 = ctypes.windll.user32
        found_hwnds: List[int] = []

        @ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_long)
        def _enum_cb(hwnd: int, _lparam: int) -> bool:
            if not user32.IsWindowVisible(hwnd) or user32.IsIconic(hwnd):
                return True
            length = user32.GetWindowTextLengthW(hwnd)
            if length <= 0:
                return True
            buf = ctypes.create_unicode_buffer(length + 1)
            user32.GetWindowTextW(hwnd, buf, length + 1)
            title = buf.value.lower()
            # Skip our own overlay window
            if "advisor" in title or "overlay" in title:
                return True
            if any(kw in title for kw in self.title_keywords):
                found_hwnds.append(int(hwnd))
            return True

        user32.EnumWindows(_enum_cb, 0)
        for hwnd in found_hwnds:
            rect = _RECT()
            if not user32.GetClientRect(hwnd, ctypes.byref(rect)):
                continue
            w = int(rect.right - rect.left)
            h = int(rect.bottom - rect.top)
            if w < 640 or h < 360:
                continue
            pt = _POINT(0, 0)
            if not user32.ClientToScreen(hwnd, ctypes.byref(pt)):
                continue
            return {"left": int(pt.x), "top": int(pt.y), "width": w, "height": h}
        return None

    def capture_client_bgr(self) -> Tuple[Optional[np.ndarray], Optional[Dict[str, int]]]:
        """Capture current game client area as BGR numpy array."""
        assert_advisory_only(DEFAULT_SAFETY_POLICY)
        rect = self.find_game_client_rect()
        if rect is None:
            return None, None
        sct = self._ensure_mss()
        shot = sct.grab(rect)
        bgra = np.asarray(shot, dtype=np.uint8)
        bgr = cv2.cvtColor(bgra, cv2.COLOR_BGRA2BGR)
        return bgr, rect

    def close(self) -> None:
        if self._mss is not None:
            try:
                self._mss.close()
            except Exception as exc:
                logger.debug("cv_adapter suppressed error: %s", exc)
            self._mss = None


# ---------------------------------------------------------------------------
# Parsed Frame & Temporal Tracker Data Structures
# ---------------------------------------------------------------------------

@dataclass
class DetectedShopSlot:
    slot_index: int
    unit_id: Optional[str] = None
    unit_name: str = ""
    cost: Optional[int] = None
    pool_remaining: Optional[int] = None
    pool_total: Optional[int] = None
    synergies: List[str] = field(default_factory=list)
    confidence: float = 0.0
    alert: str = ""  # "", "PAIR", "2★ MERGE!", "3★ MERGE!"


@dataclass
class DetectedUnit:
    unit_id: str
    unit_name: str
    star: int = 1
    slot_index: int = -1  # bench index 0..7
    row: int = -1         # board row 0..2
    col: int = -1         # board col 0..6
    cx_norm: float = 0.0
    cy_norm: float = 0.0
    synergies: List[str] = field(default_factory=list)
    confidence: float = 0.0


@dataclass
class FrameParseResult:
    screen_mode: str  # PREP_OR_COMBAT, SHOP_OPEN, GOGO_CARD_SELECT, DRAGGING_UNIT, SCOUTING_ENEMY
    latency_ms: float
    client_size: Tuple[int, int]
    stage_round_label: Optional[str] = None
    round_num: Optional[int] = None
    gold: Optional[int] = None
    level: Optional[int] = None
    xp_cost: Optional[int] = None
    self_hp: Optional[int] = None
    alive_bots_count: Optional[int] = None
    shop_slots: List[DetectedShopSlot] = field(default_factory=list)
    bench_units: List[DetectedUnit] = field(default_factory=list)
    board_units: List[DetectedUnit] = field(default_factory=list)
    card_phase_active: bool = False
    card_titles: List[str] = field(default_factory=list)
    card_archetypes: List[str] = field(default_factory=list)
    card_offer_ids: List[Optional[str]] = field(default_factory=list)
    card_offer_confidences: List[float] = field(default_factory=list)
    card_rerolls_left: int = 0
    equipment_choices: List[Dict[str, Any]] = field(default_factory=list)
    commander_skill_ready_hint: bool = False
    raw_bench_hits: List[Tuple[float, float, float, str]] = field(default_factory=list)
    raw_icon_hits: List[Tuple[float, float, float, str]] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Main CV & OCR Adapter
# ---------------------------------------------------------------------------

class MCGGCVAdapter:
    """Reads live or offline MCGG frames into structured observations using templates + RapidOCR."""

    _POOL_TOTAL_TO_COST = {25: 1, 21: 2, 18: 3, 14: 4, 9: 5}

    def __init__(
        self,
        project_root: Optional[Path] = None,
        config: Optional[MCGGConfig] = None,
        roi_config_path: Optional[Path] = None,
    ) -> None:
        assert_advisory_only(DEFAULT_SAFETY_POLICY)
        self.project_root = resolve_project_root(project_root)
        self.config = config if config is not None else load_config(self.project_root / "configs" / "mcgg_config.json")

        roi_path = roi_config_path or (self.project_root / "configs" / "cv_rois.json")
        with roi_path.open("r", encoding="utf-8") as f:
            self.roi_cfg: Dict[str, Any] = json.load(f)

        self.rois: Dict[str, Any] = self.roi_cfg["rois"]
        self.matching: Dict[str, Any] = self.roi_cfg["matching"]
        self.color_cfg: Dict[str, Any] = self.roi_cfg["color_detectors"]
        self.star_cfg: Dict[str, Any] = self.roi_cfg.get("star_detection", {})

        self.visual_cfg: Dict[str, Any] = load_visual_db_config(self.project_root)
        ocr_cfg = self.visual_cfg.get("ocr", {})
        self.ocr_threads = max(1, int(ocr_cfg.get("ocr_threads", 2)))
        self.ocr_use_cls = bool(ocr_cfg.get("use_cls", False))
        self._dual_ocr = DualRapidOCRAdapter(
            use_cls=self.ocr_use_cls,
            ocr_threads=self.ocr_threads,
            preferred=ocr_cfg.get("preferred_backends", ["rapidocr", "rapidocr_onnxruntime"]),
        )
        cache_cfg = self.visual_cfg.get("roi_change_cache", {})
        self.roi_cache = ROIChangeCache(
            diff_threshold=float(cache_cfg.get("diff_threshold", 3.5)),
            max_cache_age_ms=float(cache_cfg.get("max_cache_age_ms", 1200.0)),
            thumb_size=(int(cache_cfg.get("thumb_width", 64)), int(cache_cfg.get("thumb_height", 32))),
        )
        self.profiler = StageLatencyProfiler()
        vpaths = self.visual_cfg.get("paths", {})
        self.synergy_icon_db = SynergyIconDB(
            [s.id for s in self.config.synergies],
            visual_cfg=self.visual_cfg,
            icon_dir=self.project_root / str(vpaths.get("synergy_icons_dir", "assets/synergy_icons")),
        )
        self.card_visual_db = CardVisualDB(
            db_dir=self.project_root / str(vpaths.get("card_artwork_db_dir", "assets/card_visual_db")),
            visual_cfg=self.visual_cfg,
        )
        dt_cfg = self.visual_cfg.get("digit_templates", {})
        self.digit_db = DigitTemplateDB(
            templates_dir=self.project_root / str(vpaths.get("digit_templates_dir", "assets/digit_templates")),
            match_threshold=float(dt_cfg.get("match_threshold", 0.72)),
        )
        self._prev_board_units: Dict[str, int] = {}

        self.perf_cfg: Dict[str, Any] = dict(self.roi_cfg.get("performance", {}))
        self._ocr = None
        self._ocr_unavailable: bool = False
        self.templates: Dict[str, np.ndarray] = {}
        self._scaled_template_cache: Dict[int, Dict[str, np.ndarray]] = {}
        self._load_synergy_templates()

        # Build hero lookup maps from mcgg_config.json (v2.8.2c: exact (cost, frozenset(synergies)) index)
        self._cost_syns_to_hero: Dict[Tuple[int, frozenset], List[str]] = build_hero_lookup_by_cost_synergies(self.config)
        self._syns_to_hero: Dict[frozenset[str], str] = {}
        self._hero_syns: Dict[str, frozenset[str]] = {}
        for u in self.config.units:
            fs = frozenset(u.synergies)
            self._syns_to_hero[fs] = u.id
            self._hero_syns[u.id] = fs

        # Build stage-round string -> round_num (1..32) map from config
        self._stage_round_to_num: Dict[str, int] = {}
        for st in self.config.board.get("stage_schedule", []):
            labels = list(st.get("combat_rounds", []))
            if st.get("gogo_box_round"):
                labels.append(st["gogo_box_round"])
            indices = list(st.get("round_indices", []))
            for lbl, ridx in zip(labels, indices):
                self._stage_round_to_num[str(lbl).upper()] = int(ridx)

        # Load cards_db.json & items_db.json for OCR -> archetype mapping
        self._card_catalog: List[Dict[str, str]] = []
        self._load_card_catalog()
        self._item_catalog: List[Dict[str, str]] = []
        self._load_item_catalog()
        self._item_keywords: Dict[str, List[str]] = dict(self.roi_cfg.get("item_archetype_keywords", {}))

    def _ensure_ocr(self) -> Any:
        if self._ocr is not None:
            return self._ocr
        if self._ocr_unavailable:
            return None
        try:
            engine = self._dual_ocr._init_engine()
            if engine is not None:
                self._ocr = engine
                return self._ocr
        except Exception:
            pass
        try:
            from rapidocr_onnxruntime import RapidOCR  # type: ignore

            self._ocr = RapidOCR(use_cls=self.ocr_use_cls)
            return self._ocr
        except Exception as exc:
            if bool(self.perf_cfg.get("ocr_fallback_on_missing", True)):
                self._ocr_unavailable = True
                logger.debug("RapidOCR unavailable; running visual-only CV path: %s", exc)
                return None
            raise

    @staticmethod
    def _trim_uniform_dark_border(img: np.ndarray, dark_thresh: int = 8, min_side: int = 16) -> np.ndarray:
        """Trim uniform near-black outer padding from circular synergy templates without cropping tight icons."""
        if img is None or img.size == 0 or img.ndim < 2:
            return img
        h, w = img.shape[:2]
        if h <= min_side or w <= min_side:
            return img
        fg = img.max(axis=2) > dark_thresh if img.ndim == 3 else (img > dark_thresh)
        ys, xs = np.where(fg)
        if len(xs) < min_side * 2:
            return img
        y1, y2 = int(ys.min()), int(ys.max()) + 1
        x1, x2 = int(xs.min()), int(xs.max()) + 1
        if y1 >= 2 or (h - y2) >= 2 or x1 >= 2 or (w - x2) >= 2:
            nw, nh = x2 - x1, y2 - y1
            if nw >= min_side and nh >= min_side:
                return img[y1:y2, x1:x2]
        return img

    def _load_synergy_templates(self) -> None:
        if cv2 is None:
            return
        raw_dirs = list(self.roi_cfg.get("template_search_dirs", []))
        v_icon_dir = self.visual_cfg.get("paths", {}).get("synergy_icons_dir")
        if v_icon_dir and v_icon_dir not in raw_dirs:
            raw_dirs.append(v_icon_dir)
        search_dirs = [resolve_config_path(d, self.project_root) for d in raw_dirs]
        tpl_dir = next((d for d in search_dirs if d.exists() and any(d.glob("*.png"))), None)
        if tpl_dir is None:
            tpl_dir = next((d for d in search_dirs if d.exists()), None)
        if tpl_dir is None:
            logger.warning("[CV] No synergy template directory found in %s", [str(d) for d in search_dirs])
            return
        self._template_dir_resolved = tpl_dir
        for s_raw in self.config.raw.get("synergies", []):
            code = str(s_raw.get("code", ""))
            sid = str(s_raw.get("id", ""))
            if not code or not sid:
                continue
            candidates = [tpl_dir / f"{code}.png", tpl_dir / f"{sid}.png"]
            p = next((cp for cp in candidates if cp.exists()), None)
            if p is not None:
                img = cv2.imdecode(np.fromfile(str(p), dtype=np.uint8), cv2.IMREAD_COLOR)
                if img is not None and img.size > 0:
                    img = self._trim_uniform_dark_border(img)
                    self.templates[sid] = img
                    if sid not in self.synergy_icon_db.templates:
                        self.synergy_icon_db.register_template(sid, img)

    def _load_card_catalog(self) -> None:
        """Build parameterized Go Go Card identity index directly from `mcgg_config.json['card_catalog']`.

        Enriches each catalog entry with optional `effect_text` from `db/cards_db.json` for
        description-assisted disambiguation while preserving exact `id`, `name`, `rarity`,
        `obs_archetype_id`, and commander-exclusivity hints.
        """
        desc_by_rarity_norm: Dict[Tuple[str, str], str] = {}
        desc_by_norm: Dict[str, str] = {}
        cards_path = self.project_root / "db" / "cards_db.json"
        if cards_path.exists():
            try:
                data = json.loads(cards_path.read_text(encoding="utf-8"))
                rows = data if isinstance(data, list) else data.get("cards", [])
                for row in rows:
                    name = str(row.get("card_name", "")).strip()
                    eff = str(row.get("effect_text", "")).strip().lower()
                    rar = str(row.get("rarity", "")).strip().lower()
                    if name and eff:
                        nn = re.sub(r"[^a-z0-9]+", "", name.lower())
                        desc_by_rarity_norm[(rar, nn)] = eff
                        desc_by_norm.setdefault(nn, eff)
            except Exception as exc:
                logger.debug("cv_adapter suppressed error: %s", exc)

        cfg_catalog = self.config.raw.get("card_catalog", [])
        if isinstance(cfg_catalog, list) and cfg_catalog:
            for cdef in cfg_catalog:
                if not isinstance(cdef, dict):
                    continue
                cid = str(cdef.get("id", "")).strip()
                name = str(cdef.get("name", "")).strip() or cid
                if not cid:
                    continue
                rar = str(cdef.get("rarity", "")).strip().lower()
                nn = re.sub(r"[^a-z0-9]+", "", name.lower())
                arch = str(cdef.get("obs_archetype_id", "")).strip()
                if not arch:
                    arch = self._normalize_card_archetype("", name)
                eff = desc_by_rarity_norm.get((rar, nn)) or desc_by_norm.get(nn, "")
                self._card_catalog.append(
                    {
                        "id": cid,
                        "name": name,
                        "name_norm": nn,
                        "rarity": rar,
                        "effect": eff,
                        "archetype": arch,
                        "sim_enabled": bool(cdef.get("sim_enabled", True)),
                        "exclusive_commander_id": str(cdef.get("exclusive_commander_id", "") or "").strip(),
                        "exclude_commander_id": str(cdef.get("exclude_commander_id", "") or "").strip(),
                    }
                )
            return

        # Fallback if card_catalog is absent in a minimal config
        if cards_path.exists():
            try:
                data = json.loads(cards_path.read_text(encoding="utf-8"))
                rows = data if isinstance(data, list) else data.get("cards", [])
                for row in rows:
                    name = str(row.get("card_name", "")).strip()
                    eff = str(row.get("effect_text", "")).strip()
                    parsed_type = str(row.get("parsed_effect_type", "")).strip().lower()
                    if name:
                        self._card_catalog.append(
                            {
                                "id": None,
                                "name": name,
                                "name_norm": re.sub(r"[^a-z0-9]+", "", name.lower()),
                                "rarity": str(row.get("rarity", "")).strip().lower(),
                                "effect": eff.lower(),
                                "archetype": self._normalize_card_archetype(parsed_type, eff),
                                "sim_enabled": True,
                                "exclusive_commander_id": "",
                                "exclude_commander_id": "",
                            }
                        )
            except Exception as exc:
                logger.debug("cv_adapter suppressed error: %s", exc)

    def _normalize_card_archetype(self, parsed_type: str, effect_text: str) -> str:
        valid = set(self.config.raw.get("card_effect_archetypes", {}).keys())
        if parsed_type in valid:
            return parsed_type
        txt = f"{parsed_type} {effect_text}".lower()
        if any(k in txt for k in ("capacity", "exp", "level", "deploy")):
            return "exp_or_capacity" if "exp_or_capacity" in valid else "economy"
        if any(k in txt for k in ("crystal", "synergy", "emblem", "faction", "role")):
            return "synergy" if "synergy" in valid else "combat_buff"
        if any(k in txt for k in ("equipment", "item", "device", "blade", "armor", "crown", "staff", "chest")):
            return "equipment" if "equipment" in valid else "combat_buff"
        if any(k in txt for k in ("gold", "interest", "refresh", "reroll", "shop", "coin")):
            return "economy" if "economy" in valid else "combat_buff"
        if any(k in txt for k in ("hero", "recruit", "copy", "star", "clone")):
            return "hero_recruit" if "hero_recruit" in valid else "economy"
        return "combat_buff" if "combat_buff" in valid else next(iter(valid), "combat_buff")

    def _load_item_catalog(self) -> None:
        items_path = self.project_root / "db" / "items_db.json"
        if not items_path.exists():
            return
        try:
            data = json.loads(items_path.read_text(encoding="utf-8"))
            rows = data if isinstance(data, list) else data.get("items", [])
            for row in rows:
                name = str(row.get("item_name", "")).strip()
                eff = str(row.get("stat_or_effect_text", "")).strip()
                if name:
                    self._item_catalog.append(
                        {
                            "name": name,
                            "name_norm": re.sub(r"[^a-z0-9]+", "", name.lower()),
                            "effect": eff.lower(),
                        }
                    )
        except Exception as exc:
            logger.debug("cv_adapter suppressed error: %s", exc)

    def map_item_text_to_archetype(self, name_text: str, desc_text: str) -> Tuple[str, str, float]:
        """Match OCR'd item name + stats to (matched_item_name, item_archetype_id, match_ratio)."""
        norm_name = re.sub(r"[^a-z0-9]+", "", name_text.lower())
        best_entry = None
        best_ratio = 0.0
        if norm_name and self._item_catalog:
            for entry in self._item_catalog:
                ratio = difflib.SequenceMatcher(None, norm_name, entry["name_norm"]).ratio()
                if ratio > best_ratio:
                    best_ratio = ratio
                    best_entry = entry

        matched_name = best_entry["name"] if (best_entry is not None and best_ratio >= 0.65) else name_text.strip()
        combined = f"{matched_name} {desc_text} {best_entry['effect'] if (best_entry and best_ratio >= 0.65) else ''}".lower()

        valid_ids = [str(it["id"]) for it in self.config.raw.get("item_archetypes", [])]
        best_arch = valid_ids[0] if valid_ids else "item_phys_atk"
        best_hits = -1
        for arch_id, kws in self._item_keywords.items():
            if valid_ids and arch_id not in valid_ids:
                continue
            hits = sum(1 for kw in kws if kw.lower() in combined)
            if hits > best_hits:
                best_hits = hits
                best_arch = arch_id
        return matched_name or "Unknown Item", best_arch, best_ratio

    def _detect_equipment_choices(self, client_bgr: np.ndarray) -> List[Dict[str, Any]]:
        """Detect left-side 3-choice equipment popup during PREP (fast white-pixel gated)."""
        reg_box = self.rois.get("equipment_choice_region")
        slot_ys = self.rois.get("equipment_choice_slots_y")
        if not reg_box or not slot_ys:
            return []
        crop = self._crop_norm(client_bgr, reg_box)
        if crop.size == 0:
            return []
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        white_ratio = float(((hsv[:, :, 1] <= 55) & (hsv[:, :, 2] >= 195)).mean())
        dark_v_max = int(self.color_cfg.get("equipment_popup_dark_v_max", 90))
        dark_ratio = float((hsv[:, :, 2] <= dark_v_max).mean())
        if (
            white_ratio < float(self.color_cfg.get("equipment_popup_white_min_ratio", 0.015))
            or dark_ratio < float(self.color_cfg.get("equipment_popup_dark_min_ratio", 0.20))
        ):
            return []
        below_box = self.rois.get("equipment_below_region")
        below_dark_max = float(self.color_cfg.get("equipment_popup_below_dark_max_ratio", 0.72))
        if below_box and below_dark_max < 1.0:
            below_crop = self._crop_norm(client_bgr, below_box)
            if below_crop.size > 0:
                below_dark = float((cv2.cvtColor(below_crop, cv2.COLOR_BGR2HSV)[:, :, 2] <= 95).mean())
                if below_dark > below_dark_max:
                    return []

        use_cache = bool(self.perf_cfg.get("use_roi_change_cache", True))
        if use_cache:
            hit_eq, cached_eq = self.roi_cache.get("equipment_choices", crop)
            if hit_eq and isinstance(cached_eq, list):
                return list(cached_eq)
        x1, _, x2, _ = reg_box
        choices: List[Dict[str, Any]] = []
        valid_matches = 0
        for s_idx, y_pair in enumerate(slot_ys):
            s_crop = self._crop_norm(client_bgr, [x1, float(y_pair[0]), x2, float(y_pair[1])])
            lines = self._ocr_full_crop(s_crop, upscale=1.8)
            if not lines:
                continue
            title_raw = lines[0][0]
            desc_raw = " ".join(t for t, _ in lines[1:])
            m_name, arch_id, ratio = self.map_item_text_to_archetype(title_raw, desc_raw)
            has_stat = any(tok in desc_raw.lower() for tok in ("+", "%", "atk", "hp", "def", "dmg", "speed", "mana"))
            if ratio >= 0.65 or has_stat:
                valid_matches += 1
            choices.append(
                {
                    "slot": s_idx + 1,
                    "item_name": m_name,
                    "archetype": arch_id,
                    "stat_text": desc_raw,
                    "match_ratio": round(ratio, 3),
                }
            )
        out_choices = choices if valid_matches >= 2 else []
        if use_cache:
            self.roi_cache.put("equipment_choices", crop, out_choices)
        return out_choices

    def recommend_equipment_choice(
        self,
        choices: List[Dict[str, Any]],
        board: List[Dict[str, Any]],
    ) -> Optional[Dict[str, Any]]:
        """Rank 3-choice equipment offers against current board units using config preferred_synergies/role."""
        if not choices:
            return None
        item_map = {str(it["id"]): it for it in self.config.raw.get("item_archetypes", [])}
        unit_map = self.config.unit_by_id

        best_choice = choices[0]
        best_score = (-1, -1, -1)
        best_carrier = ""

        for ch in choices:
            it_def = item_map.get(ch.get("archetype", ""), {})
            pref_syns = set(str(s) for s in it_def.get("preferred_synergies", []))
            pref_role = str(it_def.get("preferred_role", "")).lower()
            carrier_score = (0, 0, 0)
            carrier_name = ""
            for bu in board:
                uid = str(bu.get("unit_id", ""))
                udef = unit_map.get(uid)
                if udef is None:
                    continue
                syn_m = 1 if (pref_syns and any(s in pref_syns for s in udef.synergies)) else 0
                role_m = 1 if (pref_role and udef.role == pref_role) else 0
                sc = (syn_m * 2 + role_m, int(bu.get("star", 1)), udef.cost)
                if sc > carrier_score:
                    carrier_score = sc
                    carrier_name = udef.name
            if carrier_score > best_score:
                best_score = carrier_score
                best_choice = ch
                best_carrier = carrier_name

        return {
            "slot": best_choice["slot"],
            "item_name": best_choice["item_name"],
            "archetype": best_choice["archetype"],
            "carrier": best_carrier or "Carry",
        }

    def match_card_offer(
        self,
        title_text: str,
        desc_text: str = "",
        rarity_hint: Optional[str] = None,
        commander_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Match OCR'd Go Go Card title + description against `card_catalog` with ambiguity protection.

        Uses configurable `matching.card_title_match_threshold` and `matching.card_ambiguous_margin`
        from `configs/cv_rois.json`. Never invents a false catalog ID when candidates remain
        ambiguous within `card_ambiguous_margin` or below `card_title_match_threshold`.
        """
        threshold = float(self.matching.get("card_title_match_threshold", 0.68))
        ambig_margin = float(self.matching.get("card_ambiguous_margin", 0.05))
        norm_title = re.sub(r"[^a-z0-9]+", "", str(title_text or "").lower())
        norm_desc = re.sub(r"[^a-z0-9 ]+", " ", str(desc_text or "").lower()).strip()
        desc_tokens = {tok for tok in norm_desc.split() if len(tok) >= 3}
        rar_h = str(rarity_hint or "").strip().lower()
        cmd_h = str(commander_id or "").strip().lower()

        scored: List[Tuple[float, float, Dict[str, Any]]] = []
        if norm_title and self._card_catalog:
            for entry in self._card_catalog:
                if rar_h and entry.get("rarity") and entry["rarity"] != rar_h:
                    continue
                if cmd_h:
                    excl_c = str(entry.get("exclusive_commander_id", "")).lower()
                    forb_c = str(entry.get("exclude_commander_id", "")).lower()
                    if excl_c and excl_c != cmd_h:
                        continue
                    if forb_c and forb_c == cmd_h:
                        continue
                title_ratio = difflib.SequenceMatcher(None, norm_title, entry["name_norm"]).ratio()
                desc_bonus = 0.0
                if desc_tokens and entry.get("effect"):
                    eff_tokens = {
                        tok
                        for tok in re.sub(r"[^a-z0-9 ]+", " ", entry["effect"]).split()
                        if len(tok) >= 3
                    }
                    if eff_tokens:
                        overlap = len(desc_tokens & eff_tokens) / max(1, len(desc_tokens))
                        desc_bonus = 0.12 * overlap
                combined = min(1.0, title_ratio + desc_bonus) if title_ratio >= (threshold - 0.12) else title_ratio
                scored.append((combined, title_ratio, entry))

        scored.sort(key=lambda t: (t[0], t[1], 1 if t[2].get("sim_enabled", True) else 0), reverse=True)
        if scored:
            top_score, top_title_ratio, top_entry = scored[0]
            second_score = scored[1][0] if len(scored) > 1 else 0.0
            second_title_ratio = scored[1][1] if len(scored) > 1 else 0.0
            # Unique exact normalized title match (e.g. "Purest Power II" vs "Purest Power I") is unambiguous;
            # duplicate exact titles (e.g. dual-variant "Alice's Power" without commander_id/desc) remain ambiguous.
            unique_exact_title = (
                top_title_ratio >= 0.9999
                and (
                    len(scored) == 1
                    or second_title_ratio < 0.9999
                    or (top_score - second_score) >= ambig_margin
                )
            )
            is_ambiguous = (
                not unique_exact_title
                and len(scored) > 1
                and scored[1][2].get("id") != top_entry.get("id")
                and (top_score - second_score) < ambig_margin
            )
            if top_score >= threshold and top_title_ratio >= (threshold - 0.08) and not is_ambiguous and top_entry.get("id"):
                return {
                    "card_id": str(top_entry["id"]),
                    "name": str(top_entry["name"]),
                    "archetype": str(top_entry["archetype"]),
                    "rarity": str(top_entry.get("rarity") or "") or None,
                    "confidence": round(float(top_score), 4),
                    "ambiguous": False,
                }
            # Ambiguous or below threshold: return archetype fallback, NEVER invent a false catalog ID
            fallback_arch = (
                str(top_entry["archetype"])
                if top_score >= (threshold - 0.08)
                else self._normalize_card_archetype("", f"{title_text} {desc_text}")
            )
            return {
                "card_id": None,
                "name": str(title_text or "").strip() or "Unknown Card",
                "archetype": fallback_arch,
                "rarity": rar_h or None,
                "confidence": round(float(top_score), 4),
                "ambiguous": bool(is_ambiguous),
            }

        clean_title = str(title_text or "").strip() or "Unknown Card"
        return {
            "card_id": None,
            "name": clean_title,
            "archetype": self._normalize_card_archetype("", f"{title_text} {desc_text}"),
            "rarity": rar_h or None,
            "confidence": 0.0,
            "ambiguous": False,
        }

    def map_card_text_to_archetype(self, title_text: str, desc_text: str) -> Tuple[str, str]:
        """Map OCR'd Go Go Card title + description to (matched_card_name, archetype_key)."""
        res = self.match_card_offer(title_text, desc_text)
        return str(res["name"]), str(res["archetype"])

    @staticmethod
    def normalize_client_image(bgr: np.ndarray) -> np.ndarray:
        """Strip Windows titlebar & thin border (both native 31px and DPI/scaled titlebars like 24px on 1024x600)."""
        h, w = bgr.shape[:2]
        if w == 1282 and h == 752:
            return bgr[31:751, 1:1281]
        if h > 360 and w > 600 and cv2 is not None:
            top_h = min(44, h // 8)
            hsv_top = cv2.cvtColor(bgr[:top_h, int(w * 0.20) : int(w * 0.80)], cv2.COLOR_BGR2HSV)
            white_row_frac = ((hsv_top[:, :, 1] < 25) & (hsv_top[:, :, 2] > 218)).mean(axis=1)
            tb = 0
            for y in range(top_h):
                if float(white_row_frac[y]) > 0.78:
                    tb = y + 1
                elif tb > 0:
                    break
            if 16 <= tb <= 42:
                rem_h = h - tb
                if abs((w / float(max(1, rem_h))) - (16.0 / 9.0)) < 0.08:
                    return bgr[tb:h, :]
                return bgr[tb : max(tb + 1, h - 1), 1 : max(2, w - 1)]
        return bgr

    def _get_scaled_templates(self, sz: int) -> Dict[str, np.ndarray]:
        cached = self._scaled_template_cache.get(sz)
        if cached is not None:
            return cached
        inner_ratio = float(self.matching.get("icon_inner_crop_ratio", 0.72))
        resized: Dict[str, np.ndarray] = {}
        for sid, tpl in self.templates.items():
            # Crop inner square of circular icon so corners have zero background AND OpenCV runs unmasked (~50x faster!)
            th, tw = tpl.shape[:2]
            margin_y = max(1, int(round(th * (1.0 - inner_ratio) * 0.5)))
            margin_x = max(1, int(round(tw * (1.0 - inner_ratio) * 0.5)))
            inner = tpl[margin_y : th - margin_y, margin_x : tw - margin_x]
            inner_sz = max(10, int(round(sz * inner_ratio)))
            resized[sid] = cv2.resize(inner, (inner_sz, inner_sz), interpolation=cv2.INTER_AREA)
        self._scaled_template_cache[sz] = resized
        return resized

    def _crop_norm(self, img: np.ndarray, box: List[float]) -> np.ndarray:
        h, w = img.shape[:2]
        x1 = max(0, min(w - 1, int(round(box[0] * w))))
        y1 = max(0, min(h - 1, int(round(box[1] * h))))
        x2 = max(x1 + 1, min(w, int(round(box[2] * w))))
        y2 = max(y1 + 1, min(h, int(round(box[3] * h))))
        return img[y1:y2, x1:x2]

    def _match_icons_in_box(
        self,
        client_bgr: np.ndarray,
        box: List[float],
        ref_px: int,
        threshold: float,
        ref_px_scales: Optional[Sequence[int]] = None,
    ) -> List[Tuple[float, float, float, str]]:
        """Match all 20 synergy icons across one or more reference scales; returns [(score, cx_norm, cy_norm, syn_id)]."""
        if not self.templates:
            return []
        h, w = client_bgr.shape[:2]
        roi = self._crop_norm(client_bgr, box)
        scales = [int(s) for s in ref_px_scales] if ref_px_scales else [int(ref_px)]
        x_off = int(round(box[0] * w))
        y_off = int(round(box[1] * h))

        raw_dets: List[Tuple[float, float, float, str]] = []
        seen_sz: set[int] = set()
        for rpx in scales:
            sz = max(12, int(round(rpx * (h / 720.0))))
            if sz in seen_sz or roi.shape[0] < sz or roi.shape[1] < sz:
                continue
            seen_sz.add(sz)
            scaled_tpls = self._get_scaled_templates(sz)
            for sid, tpl in scaled_tpls.items():
                th, tw = tpl.shape[:2]
                if roi.shape[0] < th or roi.shape[1] < tw:
                    continue
                res = cv2.matchTemplate(roi, tpl, cv2.TM_CCOEFF_NORMED)
                ys, xs = np.where(res >= threshold)
                for y, x in zip(ys, xs):
                    sc = float(res[y, x])
                    if np.isfinite(sc):
                        cx_norm = (x_off + x + tw * 0.5) / float(w)
                        cy_norm = (y_off + y + th * 0.5) / float(h)
                        raw_dets.append((sc, cx_norm, cy_norm, sid))

        raw_dets.sort(key=lambda d: d[0], reverse=True)
        nms_dist = float(self.matching.get("nms_dist_norm", 0.013))
        kept: List[Tuple[float, float, float, str]] = []
        for d in raw_dets:
            if all(abs(d[1] - k[1]) > nms_dist or abs(d[2] - k[2]) > nms_dist * 1.6 for k in kept):
                kept.append(d)
        return kept

    def _ocr_rec_only(self, crop: np.ndarray, upscale: float = 2.0) -> Tuple[str, float]:
        """Fast recognition-only OCR on a tight single-line text crop (skip gracefully if OCR missing)."""
        if crop.size == 0:
            return "", 0.0
        ocr = self._ensure_ocr()
        if ocr is None:
            return "", 0.0
        t_ocr = time.perf_counter()
        inp = cv2.resize(crop, None, fx=upscale, fy=upscale, interpolation=cv2.INTER_CUBIC) if upscale != 1.0 else crop
        try:
            out = ocr(inp, use_det=False, use_cls=False, use_rec=True)
        except TypeError:
            out = ocr(inp)
        self.profiler.record("ocr_rec_only", (time.perf_counter() - t_ocr) * 1000.0)
        res = out[0] if isinstance(out, tuple) else out
        if not res:
            return "", 0.0
        first = res[0]
        if isinstance(first, (list, tuple)):
            if len(first) == 3:
                return str(first[1]).strip(), float(first[2])
            if len(first) >= 2:
                return str(first[0]).strip(), float(first[1])
        return "", 0.0

    def _ocr_full_crop(self, crop: np.ndarray, upscale: float = 2.0) -> List[Tuple[str, float]]:
        """Full det+rec OCR on a multi-line crop (gated & cached; skip gracefully if OCR missing)."""
        if crop.size == 0:
            return []
        ocr = self._ensure_ocr()
        if ocr is None:
            return []
        t_ocr = time.perf_counter()
        inp = cv2.resize(crop, None, fx=upscale, fy=upscale, interpolation=cv2.INTER_CUBIC) if upscale != 1.0 else crop
        try:
            out = ocr(inp, use_det=True, use_cls=self.ocr_use_cls, use_rec=True)
        except TypeError:
            out = ocr(inp)
        self.profiler.record("ocr_full_crop", (time.perf_counter() - t_ocr) * 1000.0)
        res = out[0] if isinstance(out, tuple) else out
        if not res:
            return []
        lines: List[Tuple[str, float]] = []
        for item in res:
            if isinstance(item, (list, tuple)) and len(item) >= 3:
                lines.append((str(item[1]).strip(), float(item[2])))
            elif isinstance(item, (list, tuple)) and len(item) == 2:
                lines.append((str(item[0]).strip(), float(item[1])))
        return lines

    def _parse_stage_round_text(self, text: str) -> Tuple[Optional[str], Optional[int]]:
        """Parse OCR text like 'I-1', '1-1', 'I-4', '14', 'II-3', 'III-6' into (label, round_num)."""
        cleaned = text.upper().strip().replace(" ", "").replace("_", "-").replace("—", "-")
        # Direct match
        if cleaned in self._stage_round_to_num:
            return cleaned, self._stage_round_to_num[cleaned]

        # Normalize OCR digit-for-Roman confusions before hyphen: 1->I, 11->II, 111->III, 1V->IV, L->I
        m = re.search(r"([1ILV|]{1,3})\s*[-–]\s*([1-7])", cleaned)
        if m:
            raw_stage, r_digit = m.group(1), m.group(2)
            stage_norm = raw_stage.replace("1", "I").replace("L", "I").replace("|", "I")
            if stage_norm in ("I", "II", "III", "IV", "V"):
                lbl = f"{stage_norm}-{r_digit}"
                if lbl in self._stage_round_to_num:
                    return lbl, self._stage_round_to_num[lbl]

        # Faint-hyphen fallback for Stage I ('11'..'14' -> 'I-1'..'I-4') or Stage V ('V1'..'V7')
        m2 = re.fullmatch(r"([1IL])([1-4])", cleaned)
        if m2:
            lbl = f"I-{m2.group(2)}"
            if lbl in self._stage_round_to_num:
                return lbl, self._stage_round_to_num[lbl]
        m3 = re.fullmatch(r"(IV|V|II|III)([1-7])", cleaned)
        if m3:
            lbl = f"{m3.group(1)}-{m3.group(2)}"
            if lbl in self._stage_round_to_num:
                return lbl, self._stage_round_to_num[lbl]
        return None, None

    def _read_round_pill(self, client_bgr: np.ndarray) -> Tuple[Optional[str], Optional[int]]:
        crop = self._crop_norm(client_bgr, self.rois["round_pill"])
        use_cache = bool(self.perf_cfg.get("use_roi_change_cache", True))
        if use_cache:
            hit, cached = self.roi_cache.get("round_pill", crop)
            if hit:
                return cached
        result: Tuple[Optional[str], Optional[int]] = (None, None)
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        white_mask = (hsv[:, :, 1] <= 85) & (hsv[:, :, 2] >= 135)
        ys, xs = np.where(white_mask)
        if len(xs) >= 8:
            x1, x2 = max(0, int(xs.min()) - 2), min(crop.shape[1], int(xs.max()) + 3)
            y1, y2 = max(0, int(ys.min()) - 2), min(crop.shape[0], int(ys.max()) + 3)
            txt, conf = self._ocr_rec_only(crop[y1:y2, x1:x2], upscale=2.5)
            if conf >= 0.50:
                lbl, rnum = self._parse_stage_round_text(txt)
                if rnum is not None:
                    result = (lbl, rnum)
        if result[1] is None:
            for txt, conf in self._ocr_full_crop(crop, upscale=2.5):
                if conf >= 0.50:
                    lbl, rnum = self._parse_stage_round_text(txt)
                    if rnum is not None:
                        result = (lbl, rnum)
                        break
        if result[1] is None:
            boosted = cv2.convertScaleAbs(crop, alpha=2.2, beta=25)
            for txt, conf in self._ocr_full_crop(boosted, upscale=2.5):
                if conf >= 0.45:
                    lbl, rnum = self._parse_stage_round_text(txt)
                    if rnum is not None:
                        result = (lbl, rnum)
                        break
        if use_cache:
            self.roi_cache.put("round_pill", crop, result)
        return result

    def _read_gold(self, client_bgr: np.ndarray) -> Optional[int]:
        crop = self._crop_norm(client_bgr, self.rois["gold_digits"])
        use_cache = bool(self.perf_cfg.get("use_roi_change_cache", True))
        if use_cache:
            hit, cached = self.roi_cache.get("gold_digits", crop)
            if hit:
                return cached
        val_out: Optional[int] = None
        if bool(self.perf_cfg.get("use_digit_template_db_first", True)) and getattr(self.digit_db, "templates", None):
            d_txt, d_conf = self.digit_db.read_digits(crop)
            if d_txt and d_conf >= 0.72:
                v = int(d_txt)
                if 0 <= v <= 300:
                    val_out = v
        if val_out is None:
            txt, conf = self._ocr_rec_only(crop, upscale=2.0)
            if conf >= 0.60:
                m = re.search(r"\d+", txt)
                if m:
                    val = int(m.group(0))
                    if 0 <= val <= 300:
                        val_out = val
        if use_cache:
            self.roi_cache.put("gold_digits", crop, val_out)
        return val_out

    def _read_level_and_xp(self, client_bgr: np.ndarray) -> Tuple[Optional[int], Optional[int]]:
        lvl_crop = self._crop_norm(client_bgr, self.rois["level_text"])
        xp_crop = self._crop_norm(client_bgr, self.rois["xp_cost_text"])
        use_cache = bool(self.perf_cfg.get("use_roi_change_cache", True))
        level: Optional[int] = None
        if use_cache:
            hit_l, cached_l = self.roi_cache.get("level_text", lvl_crop)
        else:
            hit_l, cached_l = False, None
        if hit_l:
            level = cached_l
        else:
            txt, conf = self._ocr_rec_only(lvl_crop, upscale=2.2)
            if conf >= 0.55:
                m = re.search(r"(?:LV\.?|V\.?)\s*(\d{1,2})", txt.upper())
                if m:
                    lv = int(m.group(1))
                    if 1 <= lv <= int(self.config.economy["max_level"]):
                        level = lv
            if use_cache:
                self.roi_cache.put("level_text", lvl_crop, level)

        xp_cost: Optional[int] = None
        if level is not None:
            if use_cache:
                hit_x, cached_x = self.roi_cache.get("xp_cost_text", xp_crop)
            else:
                hit_x, cached_x = False, None
            if hit_x:
                xp_cost = cached_x
            else:
                if bool(self.perf_cfg.get("use_digit_template_db_first", True)) and getattr(self.digit_db, "templates", None):
                    d_txt, d_conf = self.digit_db.read_digits(xp_crop)
                    if d_txt and d_conf >= 0.72:
                        xp_cost = int(d_txt)
                if xp_cost is None:
                    xtxt, xconf = self._ocr_rec_only(xp_crop, upscale=2.2)
                    if xconf >= 0.65:
                        xm = re.search(r"\d+", xtxt)
                        if xm:
                            xp_cost = int(xm.group(0))
                if use_cache:
                    self.roi_cache.put("xp_cost_text", xp_crop, xp_cost)
        return level, xp_cost

    def _read_sidebar_self_hp_and_alive(self, client_bgr: np.ndarray) -> Tuple[Optional[int], Optional[int]]:
        """Locate bright-yellow self name in right sidebar -> read self HP & count alive players."""
        h, w = client_bgr.shape[:2]
        box = self.rois["right_sidebar"]
        side = self._crop_norm(client_bgr, box)
        hsv = cv2.cvtColor(side, cv2.COLOR_BGR2HSV)

        # Count alive players via green HP bar / heart pixels across the 8 vertical slots
        slot_h = side.shape[0] / 8.0
        green_mask = cv2.inRange(hsv, np.array([38, 90, 90]), np.array([85, 255, 255]))
        alive_total = 0
        for s_idx in range(8):
            sy1 = int(s_idx * slot_h + slot_h * 0.45)
            sy2 = int((s_idx + 1) * slot_h)
            slot_green = green_mask[sy1:sy2, : int(side.shape[1] * 0.72)]
            if int((slot_green > 0).sum()) >= max(12, int(0.004 * slot_green.size)):
                alive_total += 1
        alive_bots: Optional[int] = max(0, min(7, alive_total - 1)) if alive_total >= 1 else None

        # Find bright yellow self-username row (reject tall yellow circles like shop Reroll button)
        yel_mask = cv2.inRange(hsv, np.array([18, 140, 180]), np.array([38, 255, 255]))
        name_area = yel_mask[:, : int(side.shape[1] * 0.65)]
        row_sums = name_area.sum(axis=1)
        if row_sums.max() < 255 * 10:
            return None, alive_bots
        active_rows = int((row_sums >= 255 * 10).sum())
        max_name_rows = max(24, int(round(32 * (h / 720.0))))
        if active_rows > max_name_rows:
            return None, alive_bots

        peak_y = int(np.argmax(row_sums))
        norm_name_y = box[1] + (peak_y / float(h))
        # Crop tight HP digits row (~0.020..0.064 below name center, right of green heart)
        hp_box = [0.865, max(box[1], norm_name_y + 0.020), 0.948, min(box[3], norm_name_y + 0.064)]
        hp_crop = self._crop_norm(client_bgr, hp_box)
        # Keep bright white digits inside HP crop
        hp_hsv = cv2.cvtColor(hp_crop, cv2.COLOR_BGR2HSV)
        hp_white = (hp_hsv[:, :, 1] <= 70) & (hp_hsv[:, :, 2] >= 170)
        ys, xs = np.where(hp_white)
        if len(xs) >= 10:
            x1, x2 = max(0, int(xs.min()) - 2), min(hp_crop.shape[1], int(xs.max()) + 3)
            y1, y2 = max(0, int(ys.min()) - 2), min(hp_crop.shape[0], int(ys.max()) + 3)
            tight = hp_crop[y1:y2, x1:x2]
            use_cache = bool(self.perf_cfg.get("use_roi_change_cache", True))
            if use_cache:
                hit_hp, cached_hp = self.roi_cache.get("self_hp_digits", tight)
                if hit_hp:
                    return cached_hp, alive_bots
            hp_val: Optional[int] = None
            if bool(self.perf_cfg.get("use_digit_template_db_first", True)) and getattr(self.digit_db, "templates", None):
                d_txt, d_conf = self.digit_db.read_digits(tight)
                if d_txt and d_conf >= 0.72:
                    v = int(d_txt)
                    if 0 <= v <= 150:
                        hp_val = v
            if hp_val is None:
                txt, conf = self._ocr_rec_only(tight, upscale=2.2)
                if conf >= 0.55:
                    m = re.search(r"\d{1,3}", txt)
                    if m:
                        v = int(m.group(0))
                        if 0 <= v <= 150:
                            hp_val = v
            if use_cache:
                self.roi_cache.put("self_hp_digits", tight, hp_val)
            return hp_val, alive_bots
        return None, alive_bots

    def identify_hero_from_synergies(
        self,
        synergies: List[str],
        cost_hint: Optional[int] = None,
    ) -> Optional[str]:
        """Resolve detected synergy icon list into exact hero_id using 53-hero unique signatures."""
        syn_set = frozenset(synergies)
        if not syn_set:
            return None
        # 1. Exact signature match (100% unique across all 53 heroes!)
        if syn_set in self._syns_to_hero:
            return self._syns_to_hero[syn_set]

        # 2. Superset match (e.g., 3rd synergy icon added by Dragonslayer match bonus or Magic Crystal)
        if len(syn_set) >= 3:
            cands = [uid for uid, base_fs in self._hero_syns.items() if base_fs.issubset(syn_set)]
            if cost_hint is not None:
                cost_cands = [uid for uid in cands if self.config.unit_by_id[uid].cost == cost_hint]
                if len(cost_cands) == 1:
                    return cost_cands[0]
            if len(cands) == 1:
                return cands[0]

        # 2b. Unique subset match for 3-synergy heroes when 2 of 3 icons are detected (e.g., Kadita, Lapu-Lapu)
        if len(syn_set) == 2:
            sub_cands = [uid for uid, base_fs in self._hero_syns.items() if syn_set.issubset(base_fs)]
            if cost_hint is not None:
                cost_sub = [uid for uid in sub_cands if self.config.unit_by_id[uid].cost == cost_hint]
                if len(cost_sub) == 1:
                    return cost_sub[0]
            if len(sub_cands) == 1:
                return sub_cands[0]

        # 3. Single-icon + exact cost fallback (if one of two icons was occluded)
        if len(syn_set) == 1 and cost_hint is not None:
            only_syn = next(iter(syn_set))
            cands = [
                u.id
                for u in self.config.units
                if u.cost == cost_hint and only_syn in u.synergies
            ]
            if len(cands) == 1:
                return cands[0]
        return None

    def _cluster_icons(
        self,
        dets: List[Tuple[float, float, float, str]],
    ) -> List[List[Tuple[float, float, float, str]]]:
        """Group nearby unit-foot synergy icons into per-unit clusters."""
        if not dets:
            return []
        dx_lim = float(self.matching.get("icon_cluster_dx_norm", 0.036))
        dy_lim = float(self.matching.get("icon_cluster_dy_norm", 0.025))
        ordered = sorted(dets, key=lambda d: (round(d[2] / max(0.01, dy_lim)), d[1]))
        clusters: List[List[Tuple[float, float, float, str]]] = []
        for det in ordered:
            placed = False
            for cl in clusters:
                # Chain to right-most icon in same horizontal row
                if any(abs(det[2] - m[2]) <= dy_lim and abs(det[1] - m[1]) <= dx_lim for m in cl):
                    # Avoid duplicate same-synergy inside one unit cluster
                    if all(m[3] != det[3] for m in cl):
                        cl.append(det)
                        placed = True
                        break
            if not placed:
                clusters.append([det])
        return clusters

    def _measure_shop_panel_visual(self, client_bgr: np.ndarray) -> Tuple[bool, float, float]:
        """Sub-millisecond visual gate for Shop Open (slate-blue panel + yellow refresh button)."""
        sp_box = self.rois.get("shop_panel_gate_roi", [0.12, 0.35, 0.88, 0.56])
        rf_box = self.rois.get("shop_refresh_button_roi", [0.88, 0.42, 0.96, 0.58])
        sp = self._crop_norm(client_bgr, sp_box)
        rf = self._crop_norm(client_bgr, rf_box)
        if sp.size == 0 or rf.size == 0:
            return False, 0.0, 0.0
        hsv_sp = cv2.cvtColor(sp, cv2.COLOR_BGR2HSV)
        slate_ratio = float(
            (
                (hsv_sp[:, :, 0] >= 95)
                & (hsv_sp[:, :, 0] <= 130)
                & (hsv_sp[:, :, 1] >= 20)
                & (hsv_sp[:, :, 1] <= 140)
                & (hsv_sp[:, :, 2] >= 45)
                & (hsv_sp[:, :, 2] <= 135)
            ).mean()
        )
        hsv_rf = cv2.cvtColor(rf, cv2.COLOR_BGR2HSV)
        ref_yel = float(
            (
                (hsv_rf[:, :, 0] >= 15)
                & (hsv_rf[:, :, 0] <= 34)
                & (hsv_rf[:, :, 1] >= 100)
                & (hsv_rf[:, :, 2] >= 140)
            ).mean()
        )
        slate_th = float(self.color_cfg.get("shop_panel_slate_min_ratio", 0.58))
        yel_th = float(self.color_cfg.get("shop_refresh_yellow_min_ratio", 0.35))
        return (slate_ratio >= slate_th and ref_yel >= yel_th), slate_ratio, ref_yel

    def _is_shop_panel_visual(self, client_bgr: np.ndarray) -> bool:
        visible, _, _ = self._measure_shop_panel_visual(client_bgr)
        return visible

    def _detect_shop(self, client_bgr: np.ndarray) -> Tuple[bool, List[DetectedShopSlot], List[Tuple[float, float, float, str]]]:
        visual_shop_gate = bool(self.perf_cfg.get("visual_first_shop_gate", True))
        shop_panel_visible = False
        if visual_shop_gate:
            shop_panel_visible, slate_ratio, _ = self._measure_shop_panel_visual(client_bgr)
            skip_ratio = float(self.color_cfg.get("shop_panel_slate_skip_ratio", 0.28))
            if not shop_panel_visible and slate_ratio < skip_ratio:
                return False, [], []
        shop_scales = self.matching.get("shop_icon_ref_px_scales") or [int(self.matching.get("shop_icon_ref_px", 28))]
        icon_hits = self._match_icons_in_box(
            client_bgr,
            self.rois["shop_icon_strip"],
            int(self.matching.get("shop_icon_ref_px", 28)),
            float(self.matching.get("shop_icon_threshold", 0.70)),
            ref_px_scales=shop_scales,
        )
        if not shop_panel_visible and len(icon_hits) < 2:
            return False, [], []

        slot_centers: List[float] = list(self.rois["shop_slot_centers_x"])
        half_w = float(self.rois.get("shop_slot_half_width", 0.068))
        pool_y1 = float(self.rois["shop_pool_strip"][1])
        pool_y2 = float(self.rois["shop_pool_strip"][3])

        slots: List[DetectedShopSlot] = []
        for s_idx, cx in enumerate(slot_centers):
            slot_icons = [d for d in icon_hits if abs(d[1] - cx) <= half_w]
            slot_icons.sort(key=lambda d: d[1])
            syns: List[str] = []
            for d in slot_icons:
                if d[3] not in syns:
                    syns.append(d[3])

            if not syns:
                slots.append(DetectedShopSlot(slot_index=s_idx))
                continue

            # Fast path: skip pool OCR when synergy combination already uniquely identifies the hero
            pool_rem: Optional[int] = None
            pool_tot: Optional[int] = None
            cost_hint: Optional[int] = None
            syn_set = frozenset(syns)
            exact_matches = [u.id for u in self.config.units if frozenset(u.synergies) == syn_set]
            skip_pool_ocr = bool(self.perf_cfg.get("skip_shop_pool_ocr_if_unique_synergies", True)) and len(exact_matches) == 1
            if not skip_pool_ocr:
                pool_box = [max(0.0, cx - 0.045), pool_y1 + 0.008, min(1.0, cx + 0.045), pool_y2 - 0.005]
                pool_crop = self._crop_norm(client_bgr, pool_box)
                use_cache = bool(self.perf_cfg.get("use_roi_change_cache", True))
                ckey = f"shop_pool_{s_idx}"
                if use_cache:
                    hit_p, cached_p = self.roi_cache.get(ckey, pool_crop)
                else:
                    hit_p, cached_p = False, None
                if hit_p and isinstance(cached_p, tuple):
                    pool_rem, pool_tot, cost_hint = cached_p
                else:
                    ptxt, pconf = self._ocr_rec_only(pool_crop, upscale=2.2)
                    if pconf >= 0.45:
                        pm = re.search(r"(\d{1,2})\s*/\s*(\d{1,2})", ptxt)
                        if pm:
                            pool_rem = int(pm.group(1))
                            pool_tot = int(pm.group(2))
                            cost_hint = self._POOL_TOTAL_TO_COST.get(pool_tot)
                    if use_cache:
                        self.roi_cache.put(ckey, pool_crop, (pool_rem, pool_tot, cost_hint))

            uid = exact_matches[0] if len(exact_matches) == 1 else self.identify_hero_from_synergies(syns, cost_hint=cost_hint)
            uname = self.config.unit_by_id[uid].name if uid and uid in self.config.unit_by_id else ""
            final_cost = self.config.unit_by_id[uid].cost if uid and uid in self.config.unit_by_id else cost_hint
            avg_conf = sum(d[0] for d in slot_icons) / len(slot_icons)
            slots.append(
                DetectedShopSlot(
                    slot_index=s_idx,
                    unit_id=uid,
                    unit_name=uname,
                    cost=final_cost,
                    pool_remaining=pool_rem,
                    pool_total=pool_tot,
                    synergies=syns,
                    confidence=round(avg_conf, 3),
                )
            )
        return True, slots, icon_hits

    def _estimate_unit_star(self, client_bgr: np.ndarray, cx_norm: float, cy_norm: float) -> int:
        """Estimate 1★ / 2★ / 3★ by counting star pips directly above unit synergy icons (calibrated on real 1★/2★/3★)."""
        scfg = self.star_cfg
        dx_half = float(scfg.get("dx_half_norm", 0.025))
        dy_top = float(scfg.get("dy_top_norm", 0.052))
        dy_bot = float(scfg.get("dy_bottom_norm", 0.015))
        box = [
            max(0.0, cx_norm - dx_half),
            max(0.0, cy_norm - dy_top),
            min(1.0, cx_norm + dx_half),
            max(0.01, cy_norm - dy_bot),
        ]
        if box[3] <= box[1] or box[2] <= box[0]:
            return 1
        patch = self._crop_norm(client_bgr, box)
        if patch.size == 0:
            return 1
        hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
        g_lo = np.array(scfg.get("star_gold_hsv_low", [15, 150, 185]), dtype=np.uint8)
        g_hi = np.array(scfg.get("star_gold_hsv_high", [34, 255, 255]), dtype=np.uint8)
        r_lo1 = np.array(scfg.get("star_red_hsv_low1", [0, 120, 160]), dtype=np.uint8)
        r_hi1 = np.array(scfg.get("star_red_hsv_high1", [10, 255, 255]), dtype=np.uint8)
        r_lo2 = np.array(scfg.get("star_red_hsv_low2", [155, 100, 150]), dtype=np.uint8)
        r_hi2 = np.array(scfg.get("star_red_hsv_high2", [180, 255, 255]), dtype=np.uint8)

        gold_mask = cv2.inRange(hsv, g_lo, g_hi)
        red_mask = cv2.inRange(hsv, r_lo1, r_hi1) | cv2.inRange(hsv, r_lo2, r_hi2)
        gold_ratio = float((gold_mask > 0).mean())
        red_ratio = float((red_mask > 0).mean())

        scale_h = client_bgr.shape[0] / 720.0
        min_area = max(8, int(round(int(scfg.get("star_pip_min_area_px", 45)) * (scale_h * scale_h))))
        max_area = max(60, int(round(int(scfg.get("star_pip_max_area_px", 320)) * (scale_h * scale_h))))
        min_side = max(4, int(round(int(scfg.get("star_pip_min_side_px", 9)) * scale_h)))

        def _count_pips(mask_u8: np.ndarray) -> int:
            n_lbl, _, stats, _ = cv2.connectedComponentsWithStats(mask_u8, connectivity=8)
            pips = 0
            for idx in range(1, n_lbl):
                area = int(stats[idx, cv2.CC_STAT_AREA])
                bw = int(stats[idx, cv2.CC_STAT_WIDTH])
                bh = int(stats[idx, cv2.CC_STAT_HEIGHT])
                if min_area <= area <= max_area and bw >= min_side and bh >= min_side:
                    pips += 1
            return pips

        red_pips = _count_pips(red_mask)
        if red_pips >= 3 or red_ratio >= float(scfg.get("star3_red_min_ratio", 0.11)):
            return 3
        gold_pips = _count_pips(gold_mask)
        if gold_pips >= 3 and gold_ratio >= float(scfg.get("star2_min_ratio", 0.115)):
            return 3
        if gold_ratio >= float(scfg.get("star2_min_ratio", 0.115)) and gold_pips >= 2:
            return 2
        if red_pips == 2 and red_ratio >= 0.07:
            return 2
        return 1

    def _detect_bench_units(self, client_bgr: np.ndarray) -> Tuple[List[DetectedUnit], List[Tuple[float, float, float, str]]]:
        hits = self._match_icons_in_box(
            client_bgr,
            self.rois["bench_icon_strip"],
            int(self.matching.get("unit_icon_ref_px", 21)),
            float(self.matching.get("bench_icon_threshold", 0.68)),
        )
        clusters = self._cluster_icons(hits)
        bench_centers: List[float] = list(self.rois["bench_slot_centers_x"])
        units: List[DetectedUnit] = []
        used_slots: set[int] = set()

        for cl in clusters:
            if len(cl) == 1:
                # Allow 1-icon cluster ONLY for 7-cost Alpha (spectre-only) at high confidence
                if not (cl[0][3] == "spectre" and cl[0][0] >= 0.82):
                    continue
            elif len(cl) < 2:
                continue
            syns = [d[3] for d in cl]
            uid = self.identify_hero_from_synergies(syns)
            if uid is None:
                continue
            cx = sum(d[1] for d in cl) / len(cl)
            cy = sum(d[2] for d in cl) / len(cl)
            avg_conf = sum(d[0] for d in cl) / len(cl)
            star_est = self._estimate_unit_star(client_bgr, cx, cy)
            # Assign to nearest unused bench slot 0..7
            slot_idx = min(
                (i for i in range(len(bench_centers)) if i not in used_slots),
                key=lambda i: abs(bench_centers[i] - cx),
                default=-1,
            )
            if slot_idx < 0:
                continue
            used_slots.add(slot_idx)
            units.append(
                DetectedUnit(
                    unit_id=uid,
                    unit_name=self.config.unit_by_id[uid].name,
                    star=star_est,
                    slot_index=slot_idx,
                    cx_norm=round(cx, 4),
                    cy_norm=round(cy, 4),
                    synergies=syns,
                    confidence=round(avg_conf, 3),
                )
            )
        units.sort(key=lambda u: u.slot_index)
        return units, hits

    def _detect_board_units(self, client_bgr: np.ndarray) -> Tuple[List[DetectedUnit], List[Tuple[float, float, float, str]]]:
        hits = self._match_icons_in_box(
            client_bgr,
            self.rois["board_icon_region"],
            int(self.matching.get("unit_icon_ref_px", 21)),
            float(self.matching.get("board_icon_threshold", 0.68)),
        )
        clusters = self._cluster_icons(hits)
        gx1, gy1, gx2, gy2 = self.rois["board_grid_bounds"]
        units: List[DetectedUnit] = []

        for cl in clusters:
            if len(cl) == 1:
                if not (cl[0][3] == "spectre" and cl[0][0] >= 0.82):
                    continue
            elif len(cl) < 2:
                continue
            syns = [d[3] for d in cl]
            uid = self.identify_hero_from_synergies(syns)
            if uid is None:
                continue
            cx = sum(d[1] for d in cl) / len(cl)
            cy = sum(d[2] for d in cl) / len(cl)
            avg_conf = sum(d[0] for d in cl) / len(cl)
            star_est = self._estimate_unit_star(client_bgr, cx, cy)
            # Map (cx, cy) -> 7x3 half-board (row 2 = top/front, row 0 = bottom/back)
            col = max(0, min(6, int(((cx - gx1) / max(1e-5, gx2 - gx1)) * 7)))
            row_from_top = max(0, min(2, int(((cy - gy1) / max(1e-5, gy2 - gy1)) * 3)))
            row = 2 - row_from_top
            units.append(
                DetectedUnit(
                    unit_id=uid,
                    unit_name=self.config.unit_by_id[uid].name,
                    star=star_est,
                    row=row,
                    col=col,
                    cx_norm=round(cx, 4),
                    cy_norm=round(cy, 4),
                    synergies=syns,
                    confidence=round(avg_conf, 3),
                )
            )
        return units, hits

    def _is_gogo_card_visual(self, client_bgr: np.ndarray) -> bool:
        """Sub-millisecond visual gate for Go Go Card popup (two bright card description panels)."""
        wb_l = self._crop_norm(client_bgr, self.rois.get("card_left_white_box", [0.28, 0.58, 0.44, 0.70]))
        wb_r = self._crop_norm(client_bgr, self.rois.get("card_right_white_box", [0.56, 0.58, 0.72, 0.70]))
        if wb_l.size == 0 or wb_r.size == 0:
            return False
        th = float(self.color_cfg.get("card_white_box_min_ratio", 0.65))
        l_bright = float((cv2.cvtColor(wb_l, cv2.COLOR_BGR2HSV)[:, :, 2] >= 195).mean())
        r_bright = float((cv2.cvtColor(wb_r, cv2.COLOR_BGR2HSV)[:, :, 2] >= 195).mean())
        return l_bright >= th and r_bright >= th

    def _detect_gogo_cards(
        self, client_bgr: np.ndarray
    ) -> Tuple[bool, List[str], List[str], List[Optional[str]], List[float], int]:
        visual_gate = bool(self.perf_cfg.get("visual_first_gogo_card_gate", True))
        is_card = self._is_gogo_card_visual(client_bgr) if visual_gate else False
        if not is_card and not visual_gate:
            hdr_crop = self._crop_norm(client_bgr, self.rois["card_header"])
            hdr_txt, hdr_conf = self._ocr_rec_only(hdr_crop, upscale=1.5)
            is_card = ("go go" in hdr_txt.lower() or "gogo" in hdr_txt.lower() or "select a" in hdr_txt.lower()) and hdr_conf >= 0.55
            if not is_card:
                for t, c in self._ocr_full_crop(hdr_crop, upscale=1.5):
                    if ("go go" in t.lower() or "gogo" in t.lower()) and c >= 0.60:
                        is_card = True
                        break
        if not is_card:
            return False, [], [], [], [], 0

        use_vdb = bool(self.perf_cfg.get("use_card_visual_db_first", True))
        use_cache = bool(self.perf_cfg.get("use_roi_change_cache", True))
        auto_reg = bool(self.visual_cfg.get("card_visual_db", {}).get("auto_register", True))
        card_ttl_ms = float(self.perf_cfg.get("card_cache_ttl_ms", 15000.0))
        full_ocr_upscale = float(self.perf_cfg.get("card_full_ocr_upscale", 1.35))
        cat_by_id = {str(e["id"]): e for e in self._card_catalog if e.get("id")}

        if not hasattr(self, "_card_roi_cache"):
            self._card_roi_cache = ROIChangeCache(
                diff_threshold=max(4.5, float(self.roi_cache.diff_threshold)),
                max_cache_age_ms=card_ttl_ms,
                thumb_size=(64, 32),
            )

        titles: List[str] = []
        archetypes: List[str] = []
        card_ids: List[Optional[str]] = []
        card_confs: List[float] = []
        slot_specs = [
            ("left", "card_left_art", "card_left_title", "card_left_text"),
            ("right", "card_right_art", "card_right_title", "card_right_text"),
        ]
        for side, art_key, title_key, text_key in slot_specs:
            art_crop = self._crop_norm(client_bgr, self.rois.get(art_key, self.rois[text_key]))
            if use_cache:
                hit_c, cached_c = self._card_roi_cache.get(f"gogo_card_{side}", art_crop)
                if hit_c and isinstance(cached_c, tuple):
                    t_c, a_c, id_c, cf_c = cached_c
                    titles.append(t_c)
                    archetypes.append(a_c)
                    card_ids.append(id_c)
                    card_confs.append(cf_c)
                    continue

            matched_tuple: Optional[Tuple[str, str, Optional[str], float]] = None
            if use_vdb and art_crop.size > 0:
                cid_hit, dist = self.card_visual_db.lookup(art_crop)
                if cid_hit and cid_hit in cat_by_id:
                    ent = cat_by_id[cid_hit]
                    max_d = max(1, int(getattr(self.card_visual_db, 'max_hamming', 18)))
                    vconf = round(max(0.75, 1.0 - (dist / float(max_d * 2))), 3)
                    matched_tuple = (str(ent["name"]), str(ent["archetype"]), str(cid_hit), vconf)

            if matched_tuple is None:
                title_crop = self._crop_norm(client_bgr, self.rois.get(title_key, self.rois[text_key]))
                t_raw, t_conf = self._ocr_rec_only(title_crop, upscale=1.6)
                if t_raw and t_conf >= 0.50:
                    m_fast = self.match_card_offer(t_raw, "")
                    if m_fast.get("card_id") is not None and float(m_fast.get("confidence", 0.0)) >= 0.72:
                        matched_tuple = (
                            str(m_fast["name"]),
                            str(m_fast["archetype"]),
                            m_fast["card_id"],
                            float(m_fast["confidence"]),
                        )
            if matched_tuple is None:
                lines = self._ocr_full_crop(self._crop_norm(client_bgr, self.rois[text_key]), upscale=full_ocr_upscale)
                if lines:
                    title_raw = lines[0][0]
                    desc_raw = " ".join(t for t, _ in lines[1:])
                    matched = self.match_card_offer(title_raw, desc_raw)
                    matched_tuple = (
                        str(matched["name"]),
                        str(matched["archetype"]),
                        matched["card_id"],
                        float(matched["confidence"]),
                    )
                else:
                    matched_tuple = ("Unknown Card", "combat_buff", None, 0.0)

            if use_vdb and auto_reg and matched_tuple[2] is not None and art_crop.size > 0:
                self.card_visual_db.register(str(matched_tuple[2]), art_crop, persist=True)
            if use_cache:
                self._card_roi_cache.put(f"gogo_card_{side}", art_crop, matched_tuple)

            titles.append(matched_tuple[0])
            archetypes.append(matched_tuple[1])
            card_ids.append(matched_tuple[2])
            card_confs.append(matched_tuple[3])

        rerolls_found: List[int] = []
        for rkey in ("card_reroll_left", "card_reroll_right"):
            if rkey not in self.rois:
                continue
            rcrop = self._crop_norm(client_bgr, self.rois[rkey])
            if use_cache:
                hit_r, cached_r = self._card_roi_cache.get(rkey, rcrop)
                if hit_r:
                    if cached_r is not None:
                        rerolls_found.append(int(cached_r))
                        break
                    continue
            r_val: Optional[int] = None
            if bool(self.perf_cfg.get("use_digit_template_db_first", True)) and getattr(self.digit_db, "templates", None):
                d_txt, d_conf = self.digit_db.read_digits(rcrop)
                if d_txt and d_conf >= 0.72:
                    r_val = min(2, int(d_txt[-1]))
            if r_val is None:
                rtxt, rconf = self._ocr_rec_only(rcrop, upscale=1.8)
                if rconf >= 0.45:
                    rm = re.search(r"(\d)", rtxt)
                    if rm:
                        r_val = min(2, int(rm.group(1)))
            if use_cache:
                self._card_roi_cache.put(rkey, rcrop, r_val)
            if r_val is not None:
                rerolls_found.append(r_val)
                break
        rerolls = max(rerolls_found) if rerolls_found else 0
        return True, titles, archetypes, card_ids, card_confs, rerolls

    def _detect_commander_skill_ready(self, client_bgr: np.ndarray) -> bool:
        """Lightweight HSV glow/saturation check on `rois.commander_skill_button`."""
        btn_roi = self.rois.get("commander_skill_button")
        if not btn_roi:
            return False
        patch = self._crop_norm(client_bgr, btn_roi)
        if patch.size == 0:
            return False
        hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
        s_min = int(self.color_cfg.get("commander_skill_ready_sat_min", 110))
        v_min = int(self.color_cfg.get("commander_skill_ready_val_min", 155))
        min_ratio = float(self.color_cfg.get("commander_skill_ready_min_ratio", 0.25))
        vivid_ratio = float(((hsv[:, :, 1] >= s_min) & (hsv[:, :, 2] >= v_min)).mean())
        return vivid_ratio >= min_ratio

    def _is_combat_frame(self, client_bgr: np.ndarray) -> bool:
        """Distinguish COMBAT from PREP using cyan capacity counter absence + unit HP bars."""
        ctr = self._crop_norm(client_bgr, self.rois.get("prep_capacity_counter", [0.36, 0.22, 0.64, 0.38]))
        hsv_c = cv2.cvtColor(ctr, cv2.COLOR_BGR2HSV)
        cyan_ratio = float(((hsv_c[:, :, 0] >= 85) & (hsv_c[:, :, 0] <= 108) & (hsv_c[:, :, 1] >= 110) & (hsv_c[:, :, 2] >= 170)).mean())
        if cyan_ratio >= float(self.color_cfg.get("prep_cyan_counter_min_ratio", 0.03)):
            return False

        brd = self._crop_norm(client_bgr, self.rois.get("combat_hp_bar_region", [0.18, 0.24, 0.82, 0.68]))
        hsv_b = cv2.cvtColor(brd, cv2.COLOR_BGR2HSV)
        g_lo = np.array(self.color_cfg.get("combat_hp_green_hsv_low", [48, 180, 180]), dtype=np.uint8)
        g_hi = np.array(self.color_cfg.get("combat_hp_green_hsv_high", [70, 255, 255]), dtype=np.uint8)
        r_lo1 = np.array(self.color_cfg.get("combat_hp_red_hsv_low1", [0, 180, 180]), dtype=np.uint8)
        r_hi1 = np.array(self.color_cfg.get("combat_hp_red_hsv_high1", [6, 255, 255]), dtype=np.uint8)
        r_lo2 = np.array(self.color_cfg.get("combat_hp_red_hsv_low2", [174, 180, 180]), dtype=np.uint8)
        r_hi2 = np.array(self.color_cfg.get("combat_hp_red_hsv_high2", [180, 255, 255]), dtype=np.uint8)

        hp_green = float((cv2.inRange(hsv_b, g_lo, g_hi) > 0).mean())
        hp_red = float(((cv2.inRange(hsv_b, r_lo1, r_hi1) > 0) | (cv2.inRange(hsv_b, r_lo2, r_hi2) > 0)).mean())
        return (hp_green + hp_red) >= float(self.color_cfg.get("combat_hp_bar_min_ratio", 0.0004))

    def parse_frame(self, bgr_img: np.ndarray) -> FrameParseResult:
        """Parse a single BGR frame (live capture or offline PNG) into structured observations."""
        t0 = time.perf_counter()
        client = self.normalize_client_image(bgr_img)
        h, w = client.shape[:2]

        # Color indicators on bottom-right circle (Gold yellow vs Drag-to-sell red vs Dimmed card screen)
        br = self._crop_norm(client, self.rois["gold_circle"])
        hsv_br = cv2.cvtColor(br, cv2.COLOR_BGR2HSV)
        br_red = float((((hsv_br[:, :, 0] <= 12) | (hsv_br[:, :, 0] >= 168)) & (hsv_br[:, :, 1] >= 100) & (hsv_br[:, :, 2] >= 80)).mean())
        br_yel = float(((hsv_br[:, :, 0] >= 15) & (hsv_br[:, :, 0] <= 35) & (hsv_br[:, :, 1] >= 100) & (hsv_br[:, :, 2] >= 120)).mean())

        # Scouting enemy board indicator: bright yellow "Return" button
        scout_roi = self._crop_norm(client, self.rois["scout_return_button"])
        hsv_sc = cv2.cvtColor(scout_roi, cv2.COLOR_BGR2HSV)
        scout_yel = float(((hsv_sc[:, :, 0] >= 18) & (hsv_sc[:, :, 0] <= 32) & (hsv_sc[:, :, 1] >= 85) & (hsv_sc[:, :, 2] >= 170)).mean())

        is_dragging = br_red >= float(self.color_cfg.get("drag_red_ratio_threshold", 0.35))
        # Scouting hides the bottom-right gold circle (br_yel ~0.12), so check Scouting BEFORE is_dimmed!
        is_scouting = (not is_dragging) and scout_yel >= float(self.color_cfg.get("scout_button_yellow_ratio_threshold", 0.45))
        is_dimmed = (not is_scouting) and br_yel < 0.15 and br_red < 0.15

        # 0. Fast Visual Go Go Box ("Select Reward") check (<0.5ms, ZERO OCR!)
        if (
            bool(self.perf_cfg.get("visual_first_gogo_box_gate", True))
            and not is_dragging
            and not is_scouting
            and br_yel < float(self.color_cfg.get("gogo_box_max_gold_yellow_ratio", 0.30))
        ):
            gb_arena = self._crop_norm(client, self.rois.get("gogo_box_arena", [0.20, 0.30, 0.80, 0.75]))
            if gb_arena.size > 0:
                hsv_gb = cv2.cvtColor(gb_arena, cv2.COLOR_BGR2HSV)
                gb_blue = float(
                    ((hsv_gb[:, :, 0] >= 95) & (hsv_gb[:, :, 0] <= 122) & (hsv_gb[:, :, 1] >= 80) & (hsv_gb[:, :, 2] >= 90)).mean()
                )
                if gb_blue >= float(self.color_cfg.get("gogo_box_blue_arena_min_ratio", 0.55)):
                    return FrameParseResult(
                        screen_mode="GO_GO_BOX",
                        latency_ms=round((time.perf_counter() - t0) * 1000.0, 1),
                        client_size=(w, h),
                    )

        # 1. Check Go Go Card selection when screen is dimmed
        if is_dimmed:
            is_card, c_titles, c_archs, c_ids, c_confs, c_rerolls = self._detect_gogo_cards(client)
            if is_card:
                if bool(self.perf_cfg.get("skip_dimmed_hud_ocr_on_card_screen", True)):
                    lbl, rnum, lvl, xp_c, gold = None, None, None, None, None
                else:
                    lbl, rnum = self._read_round_pill(client)
                    lvl, xp_c = self._read_level_and_xp(client)
                    gold = self._read_gold(client)
                return FrameParseResult(
                    screen_mode="GOGO_CARD_SELECT",
                    latency_ms=round((time.perf_counter() - t0) * 1000.0, 1),
                    client_size=(w, h),
                    stage_round_label=lbl,
                    round_num=rnum,
                    gold=gold,
                    level=lvl,
                    xp_cost=xp_c,
                    card_phase_active=True,
                    card_titles=c_titles,
                    card_archetypes=c_archs,
                    card_offer_ids=c_ids,
                    card_offer_confidences=c_confs,
                    card_rerolls_left=c_rerolls,
                )

        # 2. Check Scouting Enemy Board (do not overwrite own units!)
        if is_scouting:
            lbl, rnum = self._read_round_pill(client)
            self_hp, alive_bots = self._read_sidebar_self_hp_and_alive(client)
            return FrameParseResult(
                screen_mode="SCOUTING_ENEMY",
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 1),
                client_size=(w, h),
                stage_round_label=lbl,
                round_num=rnum,
                self_hp=self_hp,
                alive_bots_count=alive_bots,
            )

        # 3. Check Shop Open
        shop_open, shop_slots, shop_hits = self._detect_shop(client)
        bench_units, bench_hits = self._detect_bench_units(client)
        lbl, rnum = self._read_round_pill(client)

        if shop_open:
            gold = self._read_gold(client) if br_yel >= 0.35 else None
            lvl, xp_c = self._read_level_and_xp(client)
            cmd_ready = self._detect_commander_skill_ready(client)
            return FrameParseResult(
                screen_mode="SHOP_OPEN",
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 1),
                client_size=(w, h),
                stage_round_label=lbl,
                round_num=rnum,
                gold=gold,
                level=lvl,
                xp_cost=xp_c,
                shop_slots=shop_slots,
                bench_units=bench_units,
                commander_skill_ready_hint=cmd_ready,
                raw_bench_hits=bench_hits,
                raw_icon_hits=shop_hits + bench_hits,
            )

        # 4. Prep / Combat / Dragging Unit / Go Go Box ("Select Reward")
        lvl, xp_c = (None, None) if is_dragging else self._read_level_and_xp(client)
        if not is_dragging and lbl is None and lvl is None:
            box_hdr_roi = self.rois.get("gogo_box_header")
            if box_hdr_roi:
                for b_txt, b_conf in self._ocr_full_crop(self._crop_norm(client, box_hdr_roi), upscale=1.5):
                    if b_conf >= 0.50 and ("select reward" in b_txt.lower() or "reward" in b_txt.lower()):
                        return FrameParseResult(
                            screen_mode="GO_GO_BOX",
                            latency_ms=round((time.perf_counter() - t0) * 1000.0, 1),
                            client_size=(w, h),
                        )

        is_combat = (not is_dragging) and self._is_combat_frame(client)
        board_units, board_hits = self._detect_board_units(client)
        self_hp, alive_bots = self._read_sidebar_self_hp_and_alive(client)
        gold = None if is_dragging else (self._read_gold(client) if br_yel >= 0.35 else None)

        mode = "DRAGGING_UNIT" if is_dragging else ("COMBAT" if is_combat else "PREP")
        eq_choices = self._detect_equipment_choices(client) if mode == "PREP" else []
        cmd_ready = self._detect_commander_skill_ready(client) if mode in ("PREP", "COMBAT") else False
        return FrameParseResult(
            screen_mode=mode,
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 1),
            client_size=(w, h),
            stage_round_label=lbl,
            round_num=rnum,
            gold=gold,
            level=lvl,
            xp_cost=xp_c,
            self_hp=self_hp,
            alive_bots_count=alive_bots,
            bench_units=bench_units,
            board_units=board_units,
            equipment_choices=eq_choices,
            commander_skill_ready_hint=cmd_ready,
            raw_bench_hits=bench_hits,
            raw_icon_hits=bench_hits + board_hits,
        )

    def draw_debug_overlay(self, bgr_img: np.ndarray, parsed: FrameParseResult) -> np.ndarray:
        """Render detected ROIs, icons, and hero labels onto a copy of the frame for visual audit."""
        vis = self.normalize_client_image(bgr_img).copy()
        h, w = vis.shape[:2]

        # Header banner
        banner = (
            f"MODE={parsed.screen_mode} | RND={parsed.stage_round_label or '?'}({parsed.round_num or '?'}) "
            f"| HP={parsed.self_hp} | GOLD={parsed.gold} | LV={parsed.level} | TPL={len(self.templates)} "
            f"| HITS={len(parsed.raw_icon_hits)} | {parsed.latency_ms:.0f}ms"
        )
        cv2.rectangle(vis, (0, 0), (w, 28), (20, 20, 20), -1)
        cv2.putText(vis, banner, (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 220), 1, cv2.LINE_AA)

        # Draw raw icon detections
        for sc, cx, cy, sid in parsed.raw_icon_hits:
            px, py = int(cx * w), int(cy * h)
            cv2.circle(vis, (px, py), 12, (0, 255, 0), 1)
            cv2.putText(vis, f"{sid[:4]} {sc:.2f}", (px - 20, py - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 255, 0), 1)

        # Shop slot labels
        centers = self.rois["shop_slot_centers_x"]
        for sl in parsed.shop_slots:
            if sl.unit_id:
                px = int(centers[sl.slot_index] * w)
                py = int(0.415 * h)
                lbl = f"[{sl.slot_index + 1}] {sl.unit_name} ({sl.pool_remaining}/{sl.pool_total})"
                cv2.putText(vis, lbl, (px - 65, py), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 230, 255), 2, cv2.LINE_AA)

        # Bench & Board labels
        for u in parsed.bench_units:
            px, py = int(u.cx_norm * w), int(u.cy_norm * h)
            cv2.putText(vis, f"B{u.slot_index + 1}:{u.unit_name}({u.star}*)", (px - 35, py + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 220, 0), 2, cv2.LINE_AA)
        for u in parsed.board_units:
            px, py = int(u.cx_norm * w), int(u.cy_norm * h)
            cv2.putText(vis, f"{u.unit_name}({u.star}*)({u.row},{u.col})", (px - 35, py - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (80, 255, 120), 2, cv2.LINE_AA)

        # Go Go Card labels on GOGO_CARD_SELECT frames
        if parsed.card_phase_active and parsed.card_titles:
            card_x_centers = [0.36, 0.635]
            for c_idx, c_title in enumerate(parsed.card_titles[:2]):
                c_arch = parsed.card_archetypes[c_idx] if c_idx < len(parsed.card_archetypes) else "?"
                px = int(card_x_centers[c_idx] * w) - 110
                py = int(0.470 * h)
                cv2.rectangle(vis, (px - 6, py - 20), (px + 235, py + 24), (15, 23, 42), -1)
                cv2.putText(vis, f"Card {c_idx + 1}: {c_title}", (px, py), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (56, 189, 248), 2, cv2.LINE_AA)
                cv2.putText(vis, f"[{c_arch}] rerolls={parsed.card_rerolls_left}", (px, py + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (250, 204, 21), 1, cv2.LINE_AA)

        # Equipment 3-choice popup labels on PREP frames
        if parsed.equipment_choices:
            slot_ys = self.rois.get("equipment_choice_slots_y", [[0.072, 0.175], [0.178, 0.282], [0.285, 0.388]])
            for ch in parsed.equipment_choices:
                s_idx = int(ch.get("slot", 1)) - 1
                if 0 <= s_idx < len(slot_ys):
                    px = int(0.288 * w)
                    py = int(((slot_ys[s_idx][0] + slot_ys[s_idx][1]) * 0.5) * h)
                    cv2.rectangle(vis, (px - 4, py - 16), (px + 250, py + 10), (15, 23, 42), -1)
                    cv2.putText(
                        vis,
                        f"[{ch['slot']}] {ch['item_name']} ({ch['archetype']})",
                        (px, py),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.42,
                        (52, 211, 153),
                        1,
                        cv2.LINE_AA,
                    )

        return vis


# ---------------------------------------------------------------------------
# Temporal State Fusion Tracker (prevents occlusion flicker across frames)
# ---------------------------------------------------------------------------

class LiveGameTracker:
    """Fuses sequential FrameParseResults into a stable v2 GameState & raw_obs snapshot."""

    def __init__(self, config: MCGGConfig, roi_cfg: Optional[Dict[str, Any]] = None) -> None:
        self.config = config
        self.roi_cfg = roi_cfg or {}
        self.commander_id: str = ""
        self.emblem_id: str = ""
        self.reset(preserve_selection=True)

    def reset(self, preserve_selection: bool = True) -> None:
        self.round_num: int = 1
        self.stage_round_label: str = "I-1"
        self.hp: int = int(self.config.board["starting_hp"])
        self.gold: int = int(self.config.economy["starting_gold"])
        self.level: int = int(self.config.economy.get("starting_level", 3))
        self.xp: int = 0
        self.alive_bots_count: int = 7
        self.shop: List[Optional[str]] = [None] * int(self.config.economy["shop_slots"])
        self.last_shop_slots: List[DetectedShopSlot] = []
        self.bench: List[Optional[Dict[str, Any]]] = [None] * int(self.config.board["bench_size"])
        self.board: List[Dict[str, Any]] = []
        self.pool_remaining: Dict[str, int] = {
            u.id: int(self.config.pool_sizes_by_cost.get(u.cost, 10)) for u in self.config.units
        }
        self.card_phase_active: bool = False
        self.card_offers: List[str] = []
        self.card_titles: List[str] = []
        self.card_offer_ids: List[Optional[str]] = []
        self.card_offer_confidences: List[float] = []
        self.current_card_rarity: str = "blue"
        if not preserve_selection:
            self.commander_id = ""
            self.emblem_id = ""
        else:
            self.commander_id = str(getattr(self, "commander_id", "") or "")
            self.emblem_id = str(getattr(self, "emblem_id", "") or "")
        self.card_rerolls_left: int = 0
        self.equipment_choices: List[Dict[str, Any]] = []
        self.last_screen_mode: str = "WAITING"
        self.commander_skill_ready_hint: bool = False
        self._empty_bench_streak: int = 0
        self._empty_board_streak: int = 0
        ts_cfg = self.roi_cfg.get("temporal_smoothing", {})
        self._ts_enabled: bool = bool(ts_cfg.get("enabled", True))
        self._ts_scalar_win: int = max(1, int(ts_cfg.get("scalar_window_frames", 3)))
        self._ts_card_confirm: int = max(1, int(ts_cfg.get("card_confirm_frames", 2)))
        self._gold_win: Any = deque(maxlen=self._ts_scalar_win)
        self._hp_win: Any = deque(maxlen=self._ts_scalar_win)
        self._level_win: Any = deque(maxlen=self._ts_scalar_win)
        self._round_win: Any = deque(maxlen=self._ts_scalar_win)
        self._card_id_history: Any = deque(maxlen=self._ts_card_confirm)
        self._confirmed_card_offer_ids: List[Optional[str]] = []

    def _flush_scalar_windows(self) -> None:
        self._gold_win.clear()
        self._hp_win.clear()
        self._level_win.clear()
        self._round_win.clear()

    @staticmethod
    def _window_median_int(win: Any) -> int:
        vals = sorted(int(v) for v in win)
        mid = len(vals) // 2
        return vals[mid]

    @staticmethod
    def _window_majority_int(win: Any) -> int:
        vals = [int(v) for v in win]
        counts = Counter(vals)
        max_c = max(counts.values())
        # Break ties in favor of the most recent reading so real transitions aren't delayed
        for v in reversed(vals):
            if counts[v] == max_c:
                return v
        return vals[-1]

    def update(self, parsed: FrameParseResult) -> Dict[str, Any]:
        """Merge a new FrameParseResult without letting occluded panels wipe valid state."""
        self.last_screen_mode = parsed.screen_mode
        if parsed.screen_mode in ("PREP", "COMBAT", "SHOP_OPEN"):
            self.commander_skill_ready_hint = bool(parsed.commander_skill_ready_hint)

        round_advanced = False
        if parsed.round_num is not None:
            if self._ts_enabled and self._ts_scalar_win > 1:
                self._round_win.append(int(parsed.round_num))
                eff_round = self._window_majority_int(self._round_win)
            else:
                eff_round = int(parsed.round_num)
            if eff_round > self.round_num:
                # New round auto-refreshes shop in MCGG; clear stale shop offers & flush scalar windows
                self.shop = [None] * int(self.config.economy["shop_slots"])
                self.last_shop_slots = []
                self._flush_scalar_windows()
                self._round_win.append(eff_round)
                round_advanced = True
            self.round_num = eff_round
        if parsed.stage_round_label is not None:
            self.stage_round_label = parsed.stage_round_label
        if parsed.gold is not None:
            if self._ts_enabled and self._ts_scalar_win > 1:
                self._gold_win.append(int(parsed.gold))
                self.gold = self._window_median_int(self._gold_win)
            else:
                self.gold = parsed.gold
        if parsed.level is not None:
            if self._ts_enabled and self._ts_scalar_win > 1:
                self._level_win.append(int(parsed.level))
                self.level = self._window_majority_int(self._level_win)
            else:
                self.level = parsed.level
            # Approximate baseline XP from level threshold
            thresholds = self.config.economy.get("level_xp_thresholds", {})
            self.xp = max(self.xp, int(thresholds.get(str(self.level), 0)))
        if parsed.self_hp is not None:
            if self._ts_enabled and self._ts_scalar_win > 1:
                self._hp_win.append(int(parsed.self_hp))
                self.hp = self._window_median_int(self._hp_win)
            else:
                self.hp = parsed.self_hp
        _ = round_advanced
        if parsed.alive_bots_count is not None:
            self.alive_bots_count = parsed.alive_bots_count

        if parsed.screen_mode == "GOGO_CARD_SELECT":
            offers = list(parsed.card_archetypes[:2])
            titles = list(parsed.card_titles[:2])
            if not parsed.card_phase_active and not offers and int(parsed.card_rerolls_left or 0) <= 0:
                # Guard against corrupted/partial CV card frames producing an all-zero legal_action_mask
                self.card_phase_active = False
                self.card_offers = []
                self.card_titles = []
            else:
                self.card_phase_active = True
                if not offers and int(parsed.card_rerolls_left or 0) <= 0:
                    offers = ["combat_buff", "combat_buff"]
                self.card_offers = offers
                self.card_titles = titles
            raw_ids = tuple(parsed.card_offer_ids[:2])
            if self._ts_enabled and self._ts_card_confirm > 1:
                self._card_id_history.append(raw_ids)
                if (
                    len(self._card_id_history) >= self._ts_card_confirm
                    and all(h == raw_ids for h in self._card_id_history)
                ):
                    self._confirmed_card_offer_ids = list(raw_ids)
                self.card_offer_ids = (
                    list(self._confirmed_card_offer_ids)
                    if self._confirmed_card_offer_ids
                    else list(raw_ids)
                )
            else:
                self._confirmed_card_offer_ids = list(raw_ids)
                self.card_offer_ids = list(raw_ids)
            self.card_offer_confidences = [float(x) for x in parsed.card_offer_confidences[:2]]
            self.card_rerolls_left = parsed.card_rerolls_left
        else:
            self.card_phase_active = False
            self.card_offers = []
            self.card_titles = []
            self.card_offer_ids = []
            self.card_offer_confidences = []
            self.card_rerolls_left = 0
            self._card_id_history.clear()
            self._confirmed_card_offer_ids = []

        self.equipment_choices = list(parsed.equipment_choices) if parsed.screen_mode == "PREP" else []

        # Never overwrite player's own board/bench while scouting an enemy or picking in GO_GO_BOX;
        # NEVER clear self.board during active COMBAT (unit-foot icons disappear in battle);
        # require 3 consecutive empty PREP frames before clearing to avoid VFX/shop flicker.
        if parsed.screen_mode not in ("SCOUTING_ENEMY", "GO_GO_BOX"):
            if parsed.screen_mode in ("PREP", "COMBAT", "DRAGGING_UNIT", "SHOP_OPEN"):
                bench_size = int(self.config.board["bench_size"])
                bench_centers = list(
                    self.roi_cfg.get("rois", {}).get(
                        "bench_slot_centers_x",
                        [0.196, 0.283, 0.371, 0.459, 0.546, 0.634, 0.722, 0.810],
                    )
                )
                match_dx = float(
                    self.roi_cfg.get("matching", {}).get("bench_single_icon_match_dx_norm", 0.045)
                )
                prev_bench = list(self.bench)
                new_bench: List[Optional[Dict[str, Any]]] = [None] * bench_size
                for u in parsed.bench_units:
                    if 0 <= u.slot_index < bench_size:
                        new_bench[u.slot_index] = {"unit_id": u.unit_id, "star": u.star}

                # Bench single-icon temporal persistence: if a previously confirmed bench slot has
                # one icon occluded (e.g. during DRAGGING_UNIT) but at least 1 matching synergy icon
                # remains near that slot center, preserve the confirmed hero.
                if parsed.raw_bench_hits:
                    unit_map = self.config.unit_by_id
                    for j in range(min(bench_size, len(bench_centers))):
                        if new_bench[j] is None and prev_bench[j] is not None:
                            prev_uid = str(prev_bench[j].get("unit_id", ""))
                            udef = unit_map.get(prev_uid)
                            if udef is None:
                                continue
                            expected_syns = set(udef.synergies)
                            slot_cx = float(bench_centers[j])
                            has_matching_icon = any(
                                abs(hit[1] - slot_cx) <= match_dx and hit[3] in expected_syns
                                for hit in parsed.raw_bench_hits
                            )
                            if has_matching_icon:
                                new_bench[j] = dict(prev_bench[j])

                if any(b is not None for b in new_bench):
                    self._empty_bench_streak = 0
                    self.bench = new_bench
                elif parsed.screen_mode == "PREP":
                    self._empty_bench_streak += 1
                    if self._empty_bench_streak >= 3:
                        self.bench = [None] * bench_size

            if parsed.screen_mode in ("PREP", "DRAGGING_UNIT"):
                if parsed.board_units:
                    self._empty_board_streak = 0
                    self.board = [
                        {"unit_id": u.unit_id, "star": u.star, "row": u.row, "col": u.col}
                        for u in parsed.board_units
                    ]
                else:
                    self._empty_board_streak += 1
                    if self._empty_board_streak >= 3:
                        self.board = []
            elif parsed.screen_mode in ("COMBAT", "SHOP_OPEN"):
                # Preserve last known Prep board during combat and mid-combat shop checks
                self._empty_board_streak = 0

        if parsed.screen_mode == "SHOP_OPEN" and parsed.shop_slots:
            self.shop = [sl.unit_id for sl in parsed.shop_slots[: int(self.config.economy["shop_slots"])]]
            for sl in parsed.shop_slots:
                if sl.unit_id and sl.pool_remaining is not None:
                    self.pool_remaining[sl.unit_id] = sl.pool_remaining
            self.last_shop_slots = list(parsed.shop_slots)
            # Annotate each shop slot with live PAIR / 2★ MERGE! / 3★ MERGE! alerts
            state_now = self.to_game_state()
            for sl in self.last_shop_slots:
                if not sl.unit_id:
                    sl.alert = ""
                    continue
                mc = get_merge_count_for_unit(sl.unit_id, self.config)
                c1 = sum(1 for u in state_now.board if u.unit_id == sl.unit_id and u.star == 1) + sum(
                    1 for u in state_now.bench if u is not None and u.unit_id == sl.unit_id and u.star == 1
                )
                c2 = sum(1 for u in state_now.board if u.unit_id == sl.unit_id and u.star == 2) + sum(
                    1 for u in state_now.bench if u is not None and u.unit_id == sl.unit_id and u.star == 2
                )
                if c1 >= mc - 1 and c2 >= mc - 1:
                    sl.alert = "3★ MERGE!"
                elif can_buy_and_merge(state_now, sl.unit_id, self.config):
                    sl.alert = "2★ MERGE!"
                elif c1 >= 1 or c2 >= 1:
                    sl.alert = f"PAIR ({c1 + c2 * mc})"
                else:
                    sl.alert = ""

        return self.to_raw_obs()

    def to_raw_obs(self) -> Dict[str, Any]:
        return {
            "round_num": self.round_num,
            "hp": self.hp,
            "gold": self.gold,
            "level": self.level,
            "xp": self.xp,
            "shop": list(self.shop),
            "bench": [dict(b) if isinstance(b, dict) else None for b in self.bench],
            "board": list(self.board),
            "pool_remaining": dict(self.pool_remaining),
            "card_phase_active": self.card_phase_active,
            "card_offers": list(self.card_offers),
            "card_titles": list(self.card_titles),
            "card_offer_ids": list(self.card_offer_ids),
            "card_offer_confidences": list(self.card_offer_confidences),
            "current_card_rarity": self.current_card_rarity,
            "card_rerolls_left": self.card_rerolls_left,
            "commander_id": self.commander_id,
            "emblem_id": self.emblem_id,
            "alive_bots_count": self.alive_bots_count,
            "done": self.hp <= 0,
        }

    def to_game_state(self) -> GameState:
        from src.live_advisory import enrich_cv_game_state

        state, _ = enrich_cv_game_state(self.to_raw_obs(), self.config, roi_cfg=self.roi_cfg)
        return state


def calibrate_stars_cli(
    screenshots_dir: Path,
    project_root: Path,
    write_config: bool = False,
) -> Dict[str, Any]:
    """Sample HSV + pip-count star-badge patches above all detected bench/board units for 1★/2★/3★ calibration."""
    assert_advisory_only(DEFAULT_SAFETY_POLICY)
    adapter = MCGGCVAdapter(project_root=project_root)
    scfg = adapter.star_cfg
    dx_half = float(scfg.get("dx_half_norm", 0.025))
    dy_top = float(scfg.get("dy_top_norm", 0.052))
    dy_bot = float(scfg.get("dy_bottom_norm", 0.015))
    g_lo = np.array(scfg.get("star_gold_hsv_low", [15, 150, 185]), dtype=np.uint8)
    g_hi = np.array(scfg.get("star_gold_hsv_high", [34, 255, 255]), dtype=np.uint8)
    r_lo1 = np.array(scfg.get("star_red_hsv_low1", [0, 120, 160]), dtype=np.uint8)
    r_hi1 = np.array(scfg.get("star_red_hsv_high1", [10, 255, 255]), dtype=np.uint8)
    r_lo2 = np.array(scfg.get("star_red_hsv_low2", [155, 100, 150]), dtype=np.uint8)
    r_hi2 = np.array(scfg.get("star_red_hsv_high2", [180, 255, 255]), dtype=np.uint8)

    img_paths = sorted(
        p for p in screenshots_dir.rglob("*") if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp")
    )
    records: List[Dict[str, Any]] = []
    all_gold_ratios: List[float] = []
    all_red_ratios: List[float] = []

    for img_path in img_paths:
        bgr = cv2.imdecode(np.fromfile(str(img_path), dtype=np.uint8), cv2.IMREAD_COLOR)
        if bgr is None:
            continue
        client = adapter.normalize_client_image(bgr)
        scale_h = client.shape[0] / 720.0
        min_area = max(8, int(round(int(scfg.get("star_pip_min_area_px", 45)) * (scale_h * scale_h))))
        max_area = max(60, int(round(int(scfg.get("star_pip_max_area_px", 320)) * (scale_h * scale_h))))
        min_side = max(4, int(round(int(scfg.get("star_pip_min_side_px", 9)) * scale_h)))

        def _count_pips(mask_u8: np.ndarray) -> int:
            n_lbl, _, stats, _ = cv2.connectedComponentsWithStats(mask_u8, connectivity=8)
            pips = 0
            for idx in range(1, n_lbl):
                area = int(stats[idx, cv2.CC_STAT_AREA])
                bw = int(stats[idx, cv2.CC_STAT_WIDTH])
                bh = int(stats[idx, cv2.CC_STAT_HEIGHT])
                if min_area <= area <= max_area and bw >= min_side and bh >= min_side:
                    pips += 1
            return pips

        parsed = adapter.parse_frame(bgr)
        for kind, ulist in (("bench", parsed.bench_units), ("board", parsed.board_units)):
            for u in ulist:
                box = [
                    max(0.0, u.cx_norm - dx_half),
                    max(0.0, u.cy_norm - dy_top),
                    min(1.0, u.cx_norm + dx_half),
                    max(0.01, u.cy_norm - dy_bot),
                ]
                patch = adapter._crop_norm(client, box)
                if patch.size == 0:
                    continue
                hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
                gold_mask = cv2.inRange(hsv, g_lo, g_hi)
                red_mask = cv2.inRange(hsv, r_lo1, r_hi1) | cv2.inRange(hsv, r_lo2, r_hi2)
                g_r = float((gold_mask > 0).mean())
                r_r = float((red_mask > 0).mean())
                all_gold_ratios.append(g_r)
                all_red_ratios.append(r_r)
                h_vals, s_vals, v_vals = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
                records.append(
                    {
                        "image": img_path.name,
                        "zone": kind,
                        "unit": u.unit_name,
                        "pred_star": u.star,
                        "gold_ratio": round(g_r, 4),
                        "red_ratio": round(r_r, 4),
                        "gold_pips": _count_pips(gold_mask),
                        "red_pips": _count_pips(red_mask),
                        "H_p50_p80_p95": [round(float(np.percentile(h_vals, p)), 1) for p in (50, 80, 95)],
                        "S_p50_p80_p95": [round(float(np.percentile(s_vals, p)), 1) for p in (50, 80, 95)],
                        "V_p50_p80_p95": [round(float(np.percentile(v_vals, p)), 1) for p in (50, 80, 95)],
                    }
                )

    summary = {
        "images_scanned": len(img_paths),
        "unit_patches_sampled": len(records),
        "max_gold_ratio": round(max(all_gold_ratios), 4) if all_gold_ratios else 0.0,
        "max_red_ratio": round(max(all_red_ratios), 4) if all_red_ratios else 0.0,
        "samples": records,
    }
    if write_config and all_gold_ratios:
        roi_path = project_root / "configs" / "cv_rois.json"
        cfg_data = json.loads(roi_path.read_text(encoding="utf-8"))
        # Set conservative min ratios safely above observed 1★ noise ceiling when requested
        rec_g = round(max(0.08, float(np.percentile(all_gold_ratios, 95)) + 0.02), 3)
        rec_r = round(max(0.08, float(np.percentile(all_red_ratios, 95)) + 0.02), 3)
        sd = cfg_data.setdefault("star_detection", {})
        sd["star2_min_ratio"] = rec_g
        sd["star3_red_min_ratio"] = rec_r
        roi_path.write_text(json.dumps(cfg_data, indent=2, ensure_ascii=False), encoding="utf-8")
        summary["updated_thresholds"] = {"star2_min_ratio": rec_g, "star3_red_min_ratio": rec_r}
    return summary


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="MCGG CV Adapter Utilities (Read-Only).")
    parser.add_argument("--project-root", type=str, default=None)
    parser.add_argument("--calibrate-stars", type=str, default=None, help="Directory of screenshots for star HSV calibration.")
    parser.add_argument("--write", action="store_true", help="Write calibrated star_detection thresholds to configs/cv_rois.json.")
    args = parser.parse_args()

    root = resolve_project_root(args.project_root)
    if args.calibrate_stars:
        res = calibrate_stars_cli(Path(args.calibrate_stars), root, write_config=args.write)
        print(json.dumps(res, indent=2, ensure_ascii=False))
    else:
        parser.print_help()



# --- MCGG v2.8.2c Image-First Visual DB Helpers & Temporal Guards ---
def apply_v282c_temporal_guards(
    prev_state: Dict[str, Any],
    parsed_mode: str,
    raw_hp: Optional[int],
    raw_gold: Optional[int],
    raw_round: Optional[int],
    gold_zero_streak: int = 0,
) -> Tuple[Dict[str, Any], int]:
    """Apply v2.8.2c temporal state guards:
    - Freeze HP during SHOP_OPEN and GOGO_CARD_SELECT.
    - Freeze ALL state (hp, gold, round_num) during GO_GO_BOX.
    - Monotonic round guard (never regress round backward).
    - Single-frame GOLD=0 glow-flash guard.
    """
    mode = str(parsed_mode or "").upper()
    prev_hp = prev_state.get("hp", 100)
    prev_gold = prev_state.get("gold", 0)
    prev_round = prev_state.get("round_num", 1)

    if mode == "GO_GO_BOX":
        return {"hp": prev_hp, "gold": prev_gold, "round_num": prev_round, "frozen": "all"}, gold_zero_streak

    hp = prev_hp
    if mode not in ("SHOP_OPEN", "GOGO_CARD_SELECT") and raw_hp is not None:
        hp = int(raw_hp)

    new_streak = gold_zero_streak
    gold = prev_gold
    if raw_gold is not None:
        if int(raw_gold) == 0 and int(prev_gold) > 0:
            new_streak += 1
            if new_streak < 2:
                gold = int(prev_gold)
            else:
                gold = 0
        else:
            new_streak = 0
            gold = int(raw_gold)

    round_num = prev_round
    if raw_round is not None:
        round_num = max(int(prev_round), int(raw_round))

    frozen = "hp" if mode in ("SHOP_OPEN", "GOGO_CARD_SELECT") else "none"
    return {"hp": hp, "gold": gold, "round_num": round_num, "frozen": frozen}, new_streak


def _attach_v282c_adapter_methods() -> None:
    def classify_mode_fast(self: MCGGCVAdapter, client_bgr: np.ndarray) -> str:
        return classify_screen_mode_fast(client_bgr, visual_cfg=self.visual_cfg)

    def lookup_hero_by_cost_synergies(self: MCGGCVAdapter, cost: int, synergies: List[str]) -> Optional[str]:
        return resolve_hero_by_cost_and_synergies(self._cost_syns_to_hero, cost, synergies)

    def track_purchase_delta(self: MCGGCVAdapter, current_units: Dict[str, int]) -> Dict[str, int]:
        deltas: Dict[str, int] = {}
        for uid, cnt in current_units.items():
            prev = self._prev_board_units.get(uid, 0)
            if cnt > prev:
                deltas[uid] = cnt - prev
        self._prev_board_units = dict(current_units)
        return deltas

    def recognize_shop_slot_visual(
        self: MCGGCVAdapter,
        slot_bgr: np.ndarray,
        detected_cost: int,
        icon_crops: List[np.ndarray],
    ) -> Optional[str]:
        syns: List[str] = []
        for ic in icon_crops:
            sid, _score, _active = self.synergy_icon_db.match_icon(ic, context="shop")
            if sid and sid not in syns:
                syns.append(sid)
        return self.lookup_hero_by_cost_synergies(detected_cost, syns)

    def set_ocr_threads(self: MCGGCVAdapter, threads: int) -> None:
        self.ocr_threads = max(1, int(threads))
        self._dual_ocr.ocr_threads = self.ocr_threads

    MCGGCVAdapter.classify_mode_fast = classify_mode_fast  # type: ignore[attr-defined]
    MCGGCVAdapter.lookup_hero_by_cost_synergies = lookup_hero_by_cost_synergies  # type: ignore[attr-defined]
    MCGGCVAdapter.track_purchase_delta = track_purchase_delta  # type: ignore[attr-defined]
    MCGGCVAdapter.recognize_shop_slot_visual = recognize_shop_slot_visual  # type: ignore[attr-defined]
    MCGGCVAdapter.set_ocr_threads = set_ocr_threads  # type: ignore[attr-defined]


_attach_v282c_adapter_methods()


if __name__ == "__main__":
    main()
