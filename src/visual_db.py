"""Image-First Visual DB, ONNX Schema Auto-Detector, ROI Change Cache, and Dual RapidOCR Adapter.

Strictly torch-free and Python 3.13 compatible.
"""

from __future__ import annotations

import difflib
import logging

logger = logging.getLogger(__name__)
import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

try:
    import cv2  # type: ignore
except Exception:  # pragma: no cover
    cv2 = None  # type: ignore

from src.config_loader import MCGGConfig

# Frozen schema mapping invariant
OBS_DIM_TO_SCHEMA: Dict[int, Tuple[str, int]] = {
    1759: ("3.0.0", 37),
}
SCHEMA_TO_OBS_DIM: Dict[str, Tuple[int, int]] = {
    "3.0.0": (1759, 37),
}


def load_visual_db_config(project_root: Path) -> Dict[str, Any]:
    """Load configs/visual_db_config.json with safe defaults."""
    cfg_path = project_root / "configs" / "visual_db_config.json"
    if cfg_path.exists():
        return json.loads(cfg_path.read_text(encoding="utf-8"))
    return {}


def inspect_onnx_io_dims(onnx_path: Path) -> Tuple[Optional[int], Optional[int]]:
    """Return (input_dim, output_dim) from an ONNX model without importing torch."""
    if not onnx_path.exists():
        return None, None
    import onnxruntime as ort  # type: ignore

    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(onnx_path), sess_options=so, providers=["CPUExecutionProvider"])
    in_shape = sess.get_inputs()[0].shape
    out_shape = sess.get_outputs()[0].shape
    in_dim = int(in_shape[-1]) if in_shape and isinstance(in_shape[-1], int) else None
    out_dim = int(out_shape[-1]) if out_shape and isinstance(out_shape[-1], int) else None
    return in_dim, out_dim


def detect_onnx_obs_schema(
    onnx_path: Optional[Path],
    config: Optional[MCGGConfig] = None,
    explicit_version: Optional[str] = None,
    known_in_dim: Optional[int] = None,
    known_out_dim: Optional[int] = None,
) -> Dict[str, Any]:
    """Shared ONNX input-shape auto-detector across local_infer_runner and overlay_advisor.

    - 1759 -> obs_schema_version="3.0.0", num_commanders=37
    - Raises ValueError loudly if explicit_version disagrees with ONNX input dim.
    """
    in_dim = known_in_dim
    out_dim = known_out_dim
    if (in_dim is None or out_dim is None) and onnx_path is not None and onnx_path.exists():
        in_dim, out_dim = inspect_onnx_io_dims(onnx_path)

    detected_ver: Optional[str] = None
    detected_cmds: Optional[int] = None
    if in_dim in OBS_DIM_TO_SCHEMA:
        detected_ver, detected_cmds = OBS_DIM_TO_SCHEMA[in_dim]

    if explicit_version is not None:
        exp_v = str(explicit_version).strip()
        if exp_v not in SCHEMA_TO_OBS_DIM:
            raise ValueError(f"Unsupported --obs-schema-version='{exp_v}'. Expected one of {sorted(SCHEMA_TO_OBS_DIM)}.")
        exp_obs, exp_cmds = SCHEMA_TO_OBS_DIM[exp_v]
        if in_dim is not None and in_dim != exp_obs:
            raise ValueError(
                f"ONNX input dim mismatch: explicit --obs-schema-version={exp_v} expects obs_n={exp_obs}, "
                f"but ONNX model reports input dim={in_dim} (detected schema={detected_ver})."
            )
        final_ver, final_obs, final_cmds = exp_v, exp_obs, exp_cmds
    elif detected_ver is not None and detected_cmds is not None and in_dim is not None:
        final_ver, final_obs, final_cmds = detected_ver, in_dim, detected_cmds
    elif in_dim is not None:
        raise ValueError(
            f"Unsupported ONNX input dim={in_dim}. Legacy v2.6.3 (1712) has been removed; "
            f"only canonical v3.0.0 ({sorted(OBS_DIM_TO_SCHEMA)}) is supported."
        )
    else:
        cfg_ver = str(config.obs_schema_version) if config is not None else "3.0.0"
        if cfg_ver not in SCHEMA_TO_OBS_DIM:
            cfg_ver = "3.0.0"
        final_obs, final_cmds = SCHEMA_TO_OBS_DIM[cfg_ver]
        final_ver = cfg_ver

    if config is not None:
        config.raw["obs_schema_version"] = final_ver

    badge = f"[ONNX v{final_ver} | {final_cmds}cmd]"
    return {
        "obs_schema_version": final_ver,
        "obs_n": final_obs,
        "action_n": out_dim if out_dim is not None else 65,
        "num_commanders": final_cmds,
        "in_dim": in_dim,
        "out_dim": out_dim,
        "hud_badge": badge,
    }


def _norm_key(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(text or "").strip().lower()).strip("_")


def build_hero_lookup_by_cost_synergies(config: MCGGConfig) -> Dict[Tuple[int, frozenset], List[str]]:
    """Build deterministic (cost, frozenset(synergies)) -> [unit_id, ...] index from config.units."""
    lookup: Dict[Tuple[int, frozenset], List[str]] = {}
    for u in config.units:
        key = (int(u.cost), frozenset(str(s).strip().lower() for s in (u.synergies or ())))
        lookup.setdefault(key, []).append(u.id)
    return lookup


def resolve_hero_by_cost_and_synergies(
    lookup: Dict[Tuple[int, frozenset], List[str]],
    cost: int,
    synergies: Iterable[str],
) -> Optional[str]:
    """Return unique hero_id if (cost, frozenset(synergies)) maps uniquely, else None."""
    key = (int(cost), frozenset(str(s).strip().lower() for s in synergies if s))
    hits = lookup.get(key)
    if hits and len(hits) == 1:
        return hits[0]
    return None


class SynergyIconDB:
    """Image-First synergy icon matcher with alias map, fuzzy normalization, circular mask, and multi-scale caching."""

    def __init__(
        self,
        synergy_ids: Sequence[str],
        visual_cfg: Optional[Dict[str, Any]] = None,
        icon_dir: Optional[Path] = None,
    ) -> None:
        self.synergy_ids = [str(s).strip().lower() for s in synergy_ids]
        self.cfg = (visual_cfg or {}).get("synergy_matching", {})
        self.aliases: Dict[str, str] = {
            _norm_key(k): str(v).strip().lower()
            for k, v in (self.cfg.get("aliases") or {}).items()
        }
        self.circular_mask_ratio = float(self.cfg.get("circular_mask_ratio", 0.44))
        self.match_scales: Dict[str, List[float]] = {
            "sidebar": [float(x) for x in self.cfg.get("match_scales", {}).get("sidebar", [0.85, 1.0, 1.15])],
            "shop": [float(x) for x in self.cfg.get("match_scales", {}).get("shop", [0.75, 0.85, 1.0])],
            "unit": [float(x) for x in self.cfg.get("match_scales", {}).get("unit", [0.6, 0.75, 0.9])],
        }
        self.thresholds: Dict[str, float] = {
            "sidebar": float(self.cfg.get("thresholds", {}).get("sidebar", 0.62)),
            "shop": float(self.cfg.get("thresholds", {}).get("shop", 0.58)),
            "unit": float(self.cfg.get("thresholds", {}).get("unit", 0.56)),
        }
        hsv_cfg = self.cfg.get("hsv_active", {})
        self.min_active_sat = float(hsv_cfg.get("min_saturation", 55))
        self.min_active_val = float(hsv_cfg.get("min_value", 105))
        self.inactive_max_val = float(hsv_cfg.get("inactive_max_value", 95))

        self.templates: Dict[str, np.ndarray] = {}
        self._scaled_cache: Dict[Tuple[str, float], Tuple[np.ndarray, np.ndarray]] = {}
        if icon_dir is not None and icon_dir.exists():
            self.load_directory(icon_dir)

    def resolve_synergy_name(self, raw_name: str) -> Optional[str]:
        """Resolve a filename/label to a canonical synergy_id using exact, alias, and fuzzy matching."""
        key = _norm_key(raw_name)
        if not key:
            return None
        if key in self.synergy_ids:
            return key
        if key in self.aliases and self.aliases[key] in self.synergy_ids:
            return self.aliases[key]
        # Strip common suffixes like _icon, _sidebar, _active
        cleaned = re.sub(r"(_icon|_sidebar|_shop|_unit|_active|_inactive|_sm|_lg)$", "", key)
        if cleaned in self.synergy_ids:
            return cleaned
        if cleaned in self.aliases and self.aliases[cleaned] in self.synergy_ids:
            return self.aliases[cleaned]
        matches = difflib.get_close_matches(cleaned, self.synergy_ids, n=1, cutoff=0.72)
        return matches[0] if matches else None

    @staticmethod
    def make_circular_mask(h: int, w: int, ratio: float = 0.44) -> np.ndarray:
        yy, xx = np.ogrid[:h, :w]
        cy, cx = (h - 1) / 2.0, (w - 1) / 2.0
        r = min(h, w) * float(ratio)
        return (((yy - cy) ** 2 + (xx - cx) ** 2) <= (r * r)).astype(np.uint8) * 255

    def register_template(self, synergy_id: str, bgr_or_gray: np.ndarray) -> bool:
        canon = self.resolve_synergy_name(synergy_id)
        if canon is None or bgr_or_gray is None or bgr_or_gray.size == 0:
            return False
        if bgr_or_gray.ndim == 3:
            if cv2 is not None:
                gray = cv2.cvtColor(bgr_or_gray, cv2.COLOR_BGR2GRAY)
            else:
                gray = np.mean(bgr_or_gray, axis=2).astype(np.uint8)
        else:
            gray = bgr_or_gray.astype(np.uint8)
        self.templates[canon] = gray
        # Invalidate cached scaled versions for this id
        for k in [k for k in self._scaled_cache if k[0] == canon]:
            del self._scaled_cache[k]
        return True

    def load_directory(self, icon_dir: Path) -> Dict[str, Any]:
        loaded: List[str] = []
        skipped: List[str] = []
        if cv2 is None or not icon_dir.exists():
            return {"loaded": loaded, "skipped": skipped, "missing": list(self.synergy_ids)}
        for p in sorted(icon_dir.iterdir()):
            if p.suffix.lower() not in (".png", ".jpg", ".jpeg", ".webp"):
                continue
            canon = self.resolve_synergy_name(p.stem)
            if canon is None:
                skipped.append(p.name)
                continue
            img = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
            if img is None:
                skipped.append(p.name)
                continue
            if img.ndim == 3 and img.shape[2] == 4:
                img = img[:, :, :3]
            if self.register_template(canon, img):
                loaded.append(f"{p.name}->{canon}")
        missing = [s for s in self.synergy_ids if s not in self.templates]
        return {"loaded": loaded, "skipped": skipped, "missing": missing}

    def _get_scaled(self, sid: str, scale: float) -> Tuple[np.ndarray, np.ndarray]:
        ck = (sid, round(scale, 3))
        if ck in self._scaled_cache:
            return self._scaled_cache[ck]
        tpl = self.templates[sid]
        nh = max(6, int(round(tpl.shape[0] * scale)))
        nw = max(6, int(round(tpl.shape[1] * scale)))
        if cv2 is not None and (nh != tpl.shape[0] or nw != tpl.shape[1]):
            interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
            stpl = cv2.resize(tpl, (nw, nh), interpolation=interp)
        else:
            stpl = tpl
        mask = self.make_circular_mask(stpl.shape[0], stpl.shape[1], self.circular_mask_ratio)
        self._scaled_cache[ck] = (stpl, mask)
        return stpl, mask

    def classify_active_state(self, icon_bgr: np.ndarray) -> bool:
        """HSV classifier determining whether a sidebar synergy icon is active (lit/colored) or inactive (dim/gray)."""
        if icon_bgr is None or icon_bgr.size == 0 or icon_bgr.ndim != 3:
            return False
        h, w = icon_bgr.shape[:2]
        mask = self.make_circular_mask(h, w, self.circular_mask_ratio) > 0
        if cv2 is not None:
            hsv = cv2.cvtColor(icon_bgr, cv2.COLOR_BGR2HSV)
            sat = float(np.mean(hsv[:, :, 1][mask])) if np.any(mask) else float(np.mean(hsv[:, :, 1]))
            val = float(np.mean(hsv[:, :, 2][mask])) if np.any(mask) else float(np.mean(hsv[:, :, 2]))
        else:
            mx = np.max(icon_bgr, axis=2).astype(np.float32)
            mn = np.min(icon_bgr, axis=2).astype(np.float32)
            sat_arr = np.where(mx > 0, ((mx - mn) / mx) * 255.0, 0.0)
            sat = float(np.mean(sat_arr[mask])) if np.any(mask) else float(np.mean(sat_arr))
            val = float(np.mean(mx[mask])) if np.any(mask) else float(np.mean(mx))
        if val <= self.inactive_max_val:
            return False
        return sat >= self.min_active_sat and val >= self.min_active_val

    def match_icon(
        self,
        crop_bgr: np.ndarray,
        context: str = "sidebar",
        min_score: Optional[float] = None,
    ) -> Tuple[Optional[str], float, bool]:
        """Match a crop against registered synergy icons using circular-masked multi-scale NCC."""
        if not self.templates or crop_bgr is None or crop_bgr.size == 0:
            return None, 0.0, False
        if cv2 is not None:
            gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY) if crop_bgr.ndim == 3 else crop_bgr
        else:
            gray = np.mean(crop_bgr, axis=2).astype(np.uint8) if crop_bgr.ndim == 3 else crop_bgr

        scales = self.match_scales.get(context, [1.0])
        thresh = float(min_score) if min_score is not None else self.thresholds.get(context, 0.58)
        best_id: Optional[str] = None
        best_score = -1.0

        for sid in self.templates:
            for sc in scales:
                stpl, mask = self._get_scaled(sid, sc)
                if stpl.shape[0] > gray.shape[0] or stpl.shape[1] > gray.shape[1]:
                    continue
                if cv2 is not None:
                    res = cv2.matchTemplate(gray, stpl, cv2.TM_CCORR_NORMED, mask=mask)
                    score = float(np.max(res))
                else:
                    # Pure numpy fallback for center crop cosine similarity
                    gh, gw = stpl.shape
                    sub = gray[:gh, :gw].astype(np.float32)
                    m = mask > 0
                    a = sub[m]
                    b = stpl.astype(np.float32)[m]
                    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
                    score = float(np.dot(a, b) / denom) if denom > 1e-6 else 0.0
                if np.isfinite(score) and score > best_score:
                    best_score = score
                    best_id = sid

        is_active = self.classify_active_state(crop_bgr) if crop_bgr.ndim == 3 else False
        if best_id is not None and best_score >= thresh:
            return best_id, round(best_score, 4), is_active
        return None, round(max(0.0, best_score), 4), is_active


class CardVisualDB:
    """Self-populating GoGo card artwork perceptual-hash DB with OCR fallback and auto-registration."""

    def __init__(
        self,
        db_dir: Optional[Path] = None,
        visual_cfg: Optional[Dict[str, Any]] = None,
    ) -> None:
        cfg = (visual_cfg or {}).get("card_visual_db", {})
        self.auto_register = bool(cfg.get("auto_register", True))
        self.hash_size = max(8, int(cfg.get("hash_size", 16)))
        self.max_hamming = int(cfg.get("max_hamming_distance", 18))
        self.ocr_fallback_enabled = bool(cfg.get("ocr_fallback", True))
        self.db_dir = db_dir
        self._entries: Dict[str, np.ndarray] = {}
        self.index_path = (db_dir / "card_hashes.json") if db_dir is not None else None
        self._load()

    def _load(self) -> None:
        if self.index_path is None or not self.index_path.exists():
            return
        try:
            data = json.loads(self.index_path.read_text(encoding="utf-8"))
            for cid, bits in (data.get("entries") or {}).items():
                arr = np.asarray(bits, dtype=np.uint8)
                if arr.size == self.hash_size * self.hash_size:
                    self._entries[str(cid)] = arr
        except Exception as exc:
            logger.debug("visual_db suppressed error: %s", exc)

    def save(self) -> None:
        if self.index_path is None:
            return
        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "hash_size": self.hash_size,
            "entries": {k: v.astype(int).tolist() for k, v in sorted(self._entries.items())},
        }
        self.index_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def compute_dhash(self, crop_bgr: np.ndarray) -> np.ndarray:
        """Compute a compact binary difference hash (length hash_size * hash_size)."""
        if crop_bgr.ndim == 3:
            gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY) if cv2 is not None else np.mean(crop_bgr, axis=2).astype(np.uint8)
        else:
            gray = crop_bgr.astype(np.uint8)
        hs = self.hash_size
        if cv2 is not None:
            small = cv2.resize(gray, (hs + 1, hs), interpolation=cv2.INTER_AREA)
        else:
            ys = np.linspace(0, gray.shape[0] - 1, hs).astype(int)
            xs = np.linspace(0, gray.shape[1] - 1, hs + 1).astype(int)
            small = gray[np.ix_(ys, xs)]
        return (small[:, 1:] > small[:, :-1]).astype(np.uint8).reshape(-1)

    def lookup(self, crop_bgr: np.ndarray) -> Tuple[Optional[str], int]:
        if not self._entries or crop_bgr is None or crop_bgr.size == 0:
            return None, self.hash_size * self.hash_size
        h = self.compute_dhash(crop_bgr)
        best_id: Optional[str] = None
        best_dist = self.hash_size * self.hash_size + 1
        for cid, ref_h in self._entries.items():
            dist = int(np.sum(h != ref_h))
            if dist < best_dist:
                best_dist = dist
                best_id = cid
        if best_id is not None and best_dist <= self.max_hamming:
            return best_id, best_dist
        return None, best_dist

    def register(self, card_id: str, crop_bgr: np.ndarray, persist: bool = False) -> None:
        self._entries[str(card_id)] = self.compute_dhash(crop_bgr)
        if persist:
            self.save()

    def recognize(
        self,
        crop_bgr: np.ndarray,
        ocr_fn: Optional[Callable[[np.ndarray], Optional[str]]] = None,
    ) -> Tuple[Optional[str], str, int]:
        """Return (card_id, source, hamming_dist) where source is 'visual_db', 'ocr_fallback', or 'miss'."""
        cid, dist = self.lookup(crop_bgr)
        if cid is not None:
            return cid, "visual_db", dist
        if self.ocr_fallback_enabled and ocr_fn is not None:
            ocr_id = ocr_fn(crop_bgr)
            if ocr_id:
                if self.auto_register:
                    self.register(ocr_id, crop_bgr, persist=False)
                return str(ocr_id), "ocr_fallback", 0
        return None, "miss", dist


class DigitTemplateDB:
    """Optional template-matching digit reader with OCR fallback."""

    def __init__(self, templates_dir: Optional[Path] = None, match_threshold: float = 0.72) -> None:
        self.match_threshold = float(match_threshold)
        self.templates: Dict[str, np.ndarray] = {}
        if templates_dir is not None and templates_dir.exists() and cv2 is not None:
            for d in range(10):
                p = templates_dir / f"{d}.png"
                if p.exists():
                    img = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
                    if img is not None:
                        self.templates[str(d)] = img

    def read_digits(
        self,
        crop_bgr: np.ndarray,
        ocr_fallback_fn: Optional[Callable[[np.ndarray], Optional[str]]] = None,
    ) -> Tuple[Optional[str], str]:
        if self.templates and cv2 is not None and crop_bgr is not None and crop_bgr.size > 0:
            gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY) if crop_bgr.ndim == 3 else crop_bgr
            hits: List[Tuple[int, str]] = []
            for digit, tpl in self.templates.items():
                if tpl.shape[0] > gray.shape[0] or tpl.shape[1] > gray.shape[1]:
                    continue
                res = cv2.matchTemplate(gray, tpl, cv2.TM_CCOEFF_NORMED)
                ys, xs = np.where(res >= self.match_threshold)
                if len(xs) > 0:
                    order = np.argsort(xs)
                    last_x = -999
                    for idx in order:
                        x = int(xs[idx])
                        if x - last_x >= max(4, tpl.shape[1] // 2):
                            hits.append((x, digit))
                            last_x = x
            if hits:
                hits.sort(key=lambda t: t[0])
                return "".join(d for _, d in hits), "digit_template"
        if ocr_fallback_fn is not None:
            txt = ocr_fallback_fn(crop_bgr)
            if txt is not None:
                return txt, "ocr_fallback"
        return None, "miss"


@dataclass
class _CacheEntry:
    thumb: np.ndarray
    value: Any
    ts_ms: float


class ROIChangeCache:
    """64x32 grayscale Mean-Absolute-Difference (MAD) ROI change cache with TTL expiration."""

    def __init__(
        self,
        diff_threshold: float = 3.5,
        max_cache_age_ms: float = 1200.0,
        thumb_size: Tuple[int, int] = (64, 32),
    ) -> None:
        self.diff_threshold = float(diff_threshold)
        self.max_cache_age_ms = float(max_cache_age_ms)
        self.thumb_size = (int(thumb_size[0]), int(thumb_size[1]))
        self._store: Dict[str, _CacheEntry] = {}
        self.hits = 0
        self.misses = 0

    def _make_thumb(self, crop: np.ndarray) -> np.ndarray:
        if crop.ndim == 3:
            gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if cv2 is not None else np.mean(crop, axis=2).astype(np.uint8)
        else:
            gray = crop.astype(np.uint8)
        tw, th = self.thumb_size
        if cv2 is not None:
            return cv2.resize(gray, (tw, th), interpolation=cv2.INTER_AREA).astype(np.float32)
        ys = np.linspace(0, gray.shape[0] - 1, th).astype(int)
        xs = np.linspace(0, gray.shape[1] - 1, tw).astype(int)
        return gray[np.ix_(ys, xs)].astype(np.float32)

    def get(self, key: str, crop: np.ndarray, now_ms: Optional[float] = None) -> Tuple[bool, Any]:
        """Return (is_hit, cached_value). Updates hit/miss counters."""
        if crop is None or crop.size == 0:
            self.misses += 1
            return False, None
        now = time.perf_counter() * 1000.0 if now_ms is None else float(now_ms)
        entry = self._store.get(key)
        thumb = self._make_thumb(crop)
        if entry is not None:
            age = now - entry.ts_ms
            if age <= self.max_cache_age_ms:
                mad = float(np.mean(np.abs(thumb - entry.thumb)))
                if mad <= self.diff_threshold:
                    self.hits += 1
                    return True, entry.value
        self.misses += 1
        return False, None

    def put(self, key: str, crop: np.ndarray, value: Any, now_ms: Optional[float] = None) -> None:
        if crop is None or crop.size == 0:
            return
        now = time.perf_counter() * 1000.0 if now_ms is None else float(now_ms)
        self._store[key] = _CacheEntry(thumb=self._make_thumb(crop), value=value, ts_ms=now)

    def clear(self) -> None:
        self._store.clear()


class DualRapidOCRAdapter:
    """Unified adapter supporting both `rapidocr` (v2/v3) and `rapidocr_onnxruntime` with use_cls=False."""

    def __init__(self, use_cls: bool = False, ocr_threads: int = 2, preferred: Optional[Sequence[str]] = None) -> None:
        self.use_cls = bool(use_cls)
        self.ocr_threads = max(1, int(ocr_threads))
        self.preferred = list(preferred) if preferred else ["rapidocr", "rapidocr_onnxruntime"]
        self.backend_name: Optional[str] = None
        self._engine: Any = None
        self.call_count = 0

    def _init_engine(self) -> Any:
        if self._engine is not None:
            return self._engine
        for name in self.preferred:
            if name == "rapidocr":
                try:
                    from rapidocr import RapidOCR  # type: ignore

                    self._engine = RapidOCR(
                        params={
                            "Global.use_cls": self.use_cls,
                            "Global.intra_op_num_threads": self.ocr_threads,
                        }
                    )
                    self.backend_name = "rapidocr"
                    return self._engine
                except Exception:
                    continue
            elif name == "rapidocr_onnxruntime":
                try:
                    from rapidocr_onnxruntime import RapidOCR  # type: ignore

                    self._engine = RapidOCR(use_cls=self.use_cls, intra_op_num_threads=self.ocr_threads)
                    self.backend_name = "rapidocr_onnxruntime"
                    return self._engine
                except Exception:
                    continue
        raise ImportError("Neither 'rapidocr' nor 'rapidocr_onnxruntime' is installed.")

    def read_lines(self, img: np.ndarray, use_det: bool = True, use_rec: bool = True) -> List[Tuple[str, float]]:
        """Run OCR with use_cls=False enforced and normalize output to [(text, confidence), ...]."""
        eng = self._init_engine()
        self.call_count += 1
        if self.backend_name == "rapidocr":
            out = eng(img, use_det=use_det, use_cls=False, use_rec=use_rec)
            txts = getattr(out, "txts", None) or []
            scores = getattr(out, "scores", None) or [1.0] * len(txts)
            return [(str(t).strip(), float(s)) for t, s in zip(txts, scores)]
        res, _ = eng(img, use_det=use_det, use_cls=False, use_rec=use_rec)
        if not res:
            return []
        if not use_det:
            first = res[0]
            return [(str(first[0]).strip(), float(first[1]))] if len(first) >= 2 else []
        return [(str(txt).strip(), float(conf)) for _, txt, conf in res]


@dataclass
class StageLatencyProfiler:
    """Tracks per-tick stage timings in milliseconds."""

    timings: Dict[str, float] = field(
        default_factory=lambda: {
            "capture_ms": 0.0,
            "mode_ms": 0.0,
            "visual_db_ms": 0.0,
            "ocr_ms": 0.0,
            "infer_ms": 0.0,
            "lookahead_ms": 0.0,
            "total_ms": 0.0,
        }
    )

    def reset(self) -> None:
        for k in self.timings:
            self.timings[k] = 0.0

    def record(self, stage: str, elapsed_ms: float) -> None:
        self.timings[stage] = round(float(elapsed_ms), 3)

    def as_dict(self) -> Dict[str, float]:
        return dict(self.timings)


def classify_screen_mode_fast(
    client_bgr: np.ndarray,
    visual_cfg: Optional[Dict[str, Any]] = None,
) -> str:
    """Fast image-first screen mode classifier: PREP, COMBAT, SHOP_OPEN, GOGO_CARD_SELECT, GO_GO_BOX, POST_MATCH, IDLE."""
    if client_bgr is None or client_bgr.size == 0 or client_bgr.ndim != 3:
        return "IDLE"
    cfg = (visual_cfg or {}).get("screen_mode", {})
    idle_var_th = float(cfg.get("idle_variance_threshold", 8.0))
    shop_blue_th = float(cfg.get("shop_panel_blue_threshold", 0.28))
    card_gold_th = float(cfg.get("gogo_card_gold_threshold", 0.14))
    box_purple_th = float(cfg.get("gogo_box_purple_threshold", 0.18))

    h, w = client_bgr.shape[:2]
    gray_std = float(np.std(client_bgr[::8, ::8]))
    if gray_std < idle_var_th:
        return "IDLE"

    if cv2 is not None:
        hsv = cv2.cvtColor(client_bgr, cv2.COLOR_BGR2HSV)
    else:
        return "PREP"

    # Center card band check for GOGO_CARD_SELECT (warm gold borders)
    cy1, cy2 = int(h * 0.22), int(h * 0.72)
    cx1, cx2 = int(w * 0.15), int(w * 0.85)
    center_hsv = hsv[cy1:cy2:2, cx1:cx2:2]
    gold_mask = (center_hsv[:, :, 0] >= 15) & (center_hsv[:, :, 0] <= 35) & (center_hsv[:, :, 1] >= 110) & (center_hsv[:, :, 2] >= 140)
    if float(np.mean(gold_mask)) >= card_gold_th:
        return "GOGO_CARD_SELECT"

    # GoGo Box center purple/magenta glow
    purple_mask = (center_hsv[:, :, 0] >= 125) & (center_hsv[:, :, 0] <= 165) & (center_hsv[:, :, 1] >= 90) & (center_hsv[:, :, 2] >= 110)
    if float(np.mean(purple_mask)) >= box_purple_th:
        return "GO_GO_BOX"

    # Bottom shop strip blue/teal panel check
    sy1, sy2 = int(h * 0.76), int(h * 0.96)
    sx1, sx2 = int(w * 0.18), int(w * 0.82)
    shop_hsv = hsv[sy1:sy2:2, sx1:sx2:2]
    blue_panel = (shop_hsv[:, :, 0] >= 95) & (shop_hsv[:, :, 0] <= 130) & (shop_hsv[:, :, 1] >= 45) & (shop_hsv[:, :, 2] >= 60)
    if float(np.mean(blue_panel)) >= shop_blue_th:
        return "SHOP_OPEN"

    return "PREP"
