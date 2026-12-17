"""Idempotent unit skill, Physical/Magic ATK, economy XP parity & config hygiene sync script (v2.8.0).

Tasks performed:
1. Sanitizes OCR `"0/0"` -> `"%"` artifacts and corrupted skill titles (`natsu`, `thamuz`) in `db/units_db.json`.
2. Derives `damage_type` (`physical` | `magic` | `true`), `scaling_stat` (`physical_atk` | `magic_atk` | `hybrid_atk`),
   calibrated `scale_by_star` / `shield_pct_by_star`, fixed misclassified skills (`juvia`, `masha`, `natsu`, `ling`,
   `bruno`, `lita`, `uranus`, `popol`), and battle-start adjacent passives (`grock`, `jaw`, `vale`, `miya`) for all
   53 heroes in `configs/mcgg_config.json`.
3. Reconciles `economy.level_xp_thresholds` mathematically with `db/encyclopedia_rules.yaml`
   (`upgrade_gold_cost_by_level`: `3->4:3, 4->5:8, 5->6:20, 6->7:32, 7->8:40, 8->9:54, 9->10:74`).
4. Separates Physical vs. Magic ATK keys in `synergies` (`weapon_master`, `mage`) and `item_archetypes`.
5. Removes duplicate `commander_emblems` key (preserving `emblem_archetypes`), replaces hardcoded Windows paths
   with project-relative paths across `configs/mcgg_config.json` and `configs/cv_rois.json`, removes unused duplicate
   HSV keys in `configs/cv_rois.json`, and seeds v2.8.0/v3.0 config flags (`obs_schema_version`, `structured_obs_dropout`,
   `fast_bot_vs_bot_combat`).
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


# Curated fixes for misclassified hero skills & verified multi-star calibrations
CURATED_SKILL_OVERRIDES: Dict[str, Dict[str, Any]] = {
    "juvia": {
        "kind": "single_burst",
        "damage_type": "magic",
        "scaling_stat": "magic_atk",
        "scale": 2.95,
        "scale_by_star": {"2": 3.15, "3": 4.10},
        "debuff_aspd_pct": 0.25,
        "debuff_aspd_ticks": 6,
    },
    "masha": {
        "kind": "aoe_dmg",
        "damage_type": "physical",
        "scaling_stat": "physical_atk",
        "scale": 2.35,
        "scale_by_star": {"2": 2.45, "3": 3.30},
        "max_targets": 3,
        "self_aspd_boost": 0.65,
        "self_lifesteal_boost": 0.05,
    },
    "natsu": {
        "kind": "aoe_dmg",
        "damage_type": "physical",
        "scaling_stat": "physical_atk",
        "scale": 2.45,
        "scale_by_star": {"2": 2.75, "3": 4.80},
        "max_targets": 4,
        "execute_lost_hp_pct": 0.20,
        "self_lifesteal_boost": 0.25,
    },
    "ling": {
        "kind": "aoe_dmg",
        "damage_type": "physical",
        "scaling_stat": "physical_atk",
        "scale": 2.85,
        "scale_by_star": {"2": 3.05, "3": 5.20},
        "max_targets": 4,
        "invuln_ticks": 2,
    },
    "bruno": {
        "kind": "single_burst",
        "damage_type": "physical",
        "scaling_stat": "physical_atk",
        "scale": 3.10,
        "scale_by_star": {"2": 3.35, "3": 5.40},
    },
    "lita": {
        "kind": "cc_burst",
        "damage_type": "physical",
        "scaling_stat": "physical_atk",
        "scale": 2.40,
        "scale_by_star": {"2": 2.55, "3": 4.80},
        "shield_pct": 0.15,
        "shield_pct_by_star": {"2": 0.15, "3": 0.25},
        "stun_ticks": 2,
    },
    "uranus": {
        "kind": "shield",
        "damage_type": "magic",
        "scaling_stat": "magic_atk",
        "scale": 0.0,
        "shield_flat": 400.0,
        "shield_flat_by_star": {"1": 400.0, "2": 650.0, "3": 1500.0},
        "shield_pct": 0.0,
    },
    "popol": {
        "kind": "cc_burst",
        "damage_type": "physical",
        "scaling_stat": "physical_atk",
        "scale": 3.55,
        "scale_by_star": {"2": 4.20, "3": 7.20},
        "stun_ticks": 2,
    },
    # Preserve calibrated v2.7.8 balance patch heroes & v2.8.1 5G/fighter fixes explicitly
    "karina": {
        "kind": "aoe_dmg",
        "damage_type": "magic",
        "scaling_stat": "magic_atk",
        "scale": 2.80,
        "max_targets": 3,
        "scale_by_star": {"2": 3.88, "3": 4.39},
        "scale_normalization_note": "Normalized by 1-star simulator ratio 2.80/4.40 (raw 610%/690%)",
    },
    "elza": {
        "kind": "shield",
        "damage_type": "physical",
        "scaling_stat": "physical_atk",
        "scale": 1.35,
        "scale_by_star": {"2": 1.65, "3": 2.60},
        "shield_pct": 0.22,
        "self_aspd_boost": 0.30,
    },
    "thamuz": {
        "kind": "aoe_dmg",
        "damage_type": "physical",
        "scaling_stat": "physical_atk",
        "scale": 1.80,
        "scale_by_star": {"2": 2.35, "3": 5.20},
        "max_targets": 3,
        "self_aspd_boost": 0.55,
    },
    "fanny": {
        "kind": "aoe_dmg",
        "damage_type": "physical",
        "scaling_stat": "physical_atk",
        "scale": 1.95,
        "scale_by_star": {"2": 2.50, "3": 5.40},
        "max_targets": 4,
    },
    "terizla": {
        "kind": "cc_burst",
        "damage_type": "physical",
        "scaling_stat": "physical_atk",
        "scale": 1.85,
        "scale_by_star": {"2": 2.45, "3": 5.20},
        "stun_ticks": 2,
        "shield_pct": 0.15,
        "shield_pct_by_star": {"2": 0.25, "3": 0.45},
    },
    "aldous": {
        "kind": "shield",
        "damage_type": "physical",
        "scaling_stat": "physical_atk",
        "scale": 1.30,
        "scale_by_star": {"2": 2.125, "3": 2.75},
        "shield_basis": "atk",
        "shield_pct": 1.0,
        "shield_pct_by_star": {"2": 1.40, "3": 1.80},
    },
    "rithe": {
        "kind": "single_burst",
        "damage_type": "physical",
        "scaling_stat": "physical_atk",
        "scale": 2.80,
        "scale_by_star": {"3": 3.21},
        "scale_normalization_note": "Normalized by 1-star simulator ratio 2.80/3.75 (raw 430%)",
    },
}

# Battle-start adjacent ally passives (parameterized in mcgg_config.json)
START_ADJACENT_BUFFS: Dict[str, Dict[str, Any]] = {
    "grock": {"radius": 1, "include_self": True, "def_flat": 6.0},
    "jaw": {"radius": 1, "include_self": True, "shield_flat": 300.0},
    "vale": {"radius": 1, "include_self": True, "mana_flat": 10.0},
    "miya": {"radius": 1, "include_self": True, "aspd_pct": 0.15},
}


def _sanitize_ocr_text(text: str) -> str:
    """Repair OCR `'0/0'` -> `'%'` artifacts (e.g. `4400/0` -> `440%`, `50/0` -> `5%`)."""
    if not isinstance(text, str):
        return text
    cleaned = re.sub(r"(\d+)0/0", r"\1%", text)
    cleaned = cleaned.replace("0/0", "%")
    return cleaned


def _infer_damage_and_scaling(desc: str, attrs: List[str], kind: str) -> Tuple[str, str]:
    low = (desc + " " + " ".join(attrs)).lower()
    if "true dmg" in low or "true damage" in low:
        dmg_type = "true"
    elif "magic dmg" in low or "magic bonus" in low or "total magic atk" in low:
        dmg_type = "magic"
    elif "physical dmg" in low or "physical bonus" in low or "total physical atk" in low:
        dmg_type = "physical"
    else:
        dmg_type = "magic" if kind in ("heal", "shield") else "physical"

    if "hybrid atk" in low or "adaptive atk" in low:
        scaling = "hybrid_atk"
    elif "magic atk" in low or "magic bonus" in low or dmg_type == "magic":
        scaling = "magic_atk"
    else:
        scaling = "physical_atk"
    return dmg_type, scaling


def _extract_star_ratios(attrs: List[str], base_scale: float, cost: int) -> Dict[str, float]:
    """Extract normalized 2★ and 3★ skill scale overrides from cleaned `skill_attributes_raw`."""
    if base_scale <= 0.0:
        return {}
    pct_vals: List[float] = []
    for item in attrs:
        m = re.fullmatch(r"\s*(\d+(?:\.\d+)?)%\s*", str(item))
        if m:
            v = float(m.group(1))
            if v >= 40.0:  # Primary damage multiplier (ignore tiny 5%-30% utility percents if larger exist)
                pct_vals.append(v)
    if len(pct_vals) >= 3:
        # Take first 3 monotonically non-decreasing values when available (1★, 2★, 3★)
        v1, v2, v3 = pct_vals[0], pct_vals[1], pct_vals[2]
        if v1 > 0 and v2 >= v1 * 0.95 and v3 >= v2 * 0.95:
            r2 = max(1.0, min(2.2, v2 / v1))
            r3 = max(r2, min(3.8 if cost >= 4 else 2.8, v3 / v1))
            return {
                "2": round(base_scale * r2, 3),
                "3": round(base_scale * r3, 3),
            }
    # Sensible cost-tiered fallback when OCR attrs had fewer than 3 primary percentages
    r2_fb = 1.10 if cost <= 3 else 1.18
    r3_fb = 1.45 if cost <= 2 else (1.70 if cost == 3 else (2.15 if cost == 4 else 2.50))
    return {
        "2": round(base_scale * r2_fb, 3),
        "3": round(base_scale * r3_fb, 3),
    }


def _relativize_path(val: str) -> str:
    """Convert machine-specific Windows absolute paths to clean project-relative POSIX paths."""
    if not isinstance(val, str):
        return val
    norm = val.replace("\\", "/")
    for marker, prefix in (
        ("/Screenshot_data/Templates_Captured/", "data/Templates_Captured/"),
        ("/Screenshot_data/Hero_Images/", "data/Hero_Images/"),
        ("/Screenshot_data/", "data/"),
        ("/data/unit_stats_by_name/", "data/unit_stats_by_name/"),
        ("/data/Templates_Captured", "data/Templates_Captured"),
        ("/data/", "data/"),
        ("/db/", "db/"),
        ("/configs/", "configs/"),
    ):
        idx = norm.find(marker)
        if idx >= 0:
            tail = norm[idx + len(marker) :]
            return prefix + tail
    if norm.endswith("/Screenshot_data/Templates_Captured"):
        return "data/Templates_Captured"
    if norm.endswith("/Screenshot_data/Hero_Images"):
        return "data/Hero_Images"
    if norm.endswith("/Screenshot_data"):
        return "data"
    return val


def _relativize_obj(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _relativize_obj(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_relativize_obj(x) for x in obj]
    if isinstance(obj, str) and (":\\" in obj or ":/" in obj or "Program Files" in obj or "Users\\" in obj):
        return _relativize_path(obj)
    return obj


def sync_units_skills_and_hygiene(project_root: Path) -> Dict[str, Any]:
    units_db_path = project_root / "db" / "units_db.json"
    cfg_path = project_root / "configs" / "mcgg_config.json"
    cv_rois_path = project_root / "configs" / "cv_rois.json"

    # 1. Sanitize db/units_db.json OCR artifacts
    units_db = json.loads(units_db_path.read_text(encoding="utf-8"))
    ocr_fixes = 0
    for u in units_db:
        if u.get("id") == "natsu" and str(u.get("skill_title", "")).strip() in ("4)", ""):
            u["skill_title"] = "Fire Dragon's Roar"
            ocr_fixes += 1
        if u.get("id") == "thamuz" and isinstance(u.get("skill_title"), str):
            cleaned_t = u["skill_title"].lstrip("' ").strip()
            if cleaned_t != u["skill_title"]:
                u["skill_title"] = cleaned_t
                ocr_fixes += 1
        for field in ("skill_title", "skill_summary", "skill_description"):
            if isinstance(u.get(field), str):
                nv = _sanitize_ocr_text(u[field])
                if nv != u[field]:
                    u[field] = nv
                    ocr_fixes += 1
        if isinstance(u.get("skill_attributes_raw"), list):
            new_attrs = []
            for a in u["skill_attributes_raw"]:
                na = _sanitize_ocr_text(str(a))
                if na != str(a):
                    ocr_fixes += 1
                new_attrs.append(na)
            u["skill_attributes_raw"] = new_attrs
        # Relativize paths in units_db too
        for p_key in ("icon_path",):
            if isinstance(u.get(p_key), str):
                u[p_key] = _relativize_path(u[p_key])
        if isinstance(u.get("all_icon_variants"), list):
            u["all_icon_variants"] = [_relativize_path(x) for x in u["all_icon_variants"]]
        if isinstance(u.get("source_files"), list):
            u["source_files"] = [_relativize_path(x) for x in u["source_files"]]

    units_db_path.write_text(json.dumps(units_db, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    db_by_id = {str(u["id"]): u for u in units_db}

    # 2. Load and update configs/mcgg_config.json
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))

    # Task 1.1: Reconcile economy.level_xp_thresholds strictly with upgrade_gold_cost_by_level
    # Starting Lv.3 = 4 XP; deltas: 3->4:3, 4->5:8, 5->6:20, 6->7:32, 7->8:40, 8->9:54, 9->10:74 (total +231 XP)
    econ = cfg["economy"]
    up_costs = econ.get("upgrade_gold_cost_by_level", {
        "3_to_4": 3, "4_to_5": 8, "5_to_6": 20, "6_to_7": 32, "7_to_8": 40, "8_to_9": 54, "9_to_10": 74,
    })
    reconciled_thresholds = {"1": 0, "2": 2, "3": 4}
    cum = 4
    for lvl in range(3, int(econ.get("max_level", 10))):
        step_cost = int(up_costs.get(f"{lvl}_to_{lvl + 1}", 40))
        cum += step_cost
        reconciled_thresholds[str(lvl + 1)] = cum
    econ["level_xp_thresholds"] = reconciled_thresholds

    # Task 1.2: Separate Physical vs Magic ATK in synergies and item_archetypes
    for syn in cfg.get("synergies", []):
        sid = str(syn.get("id", ""))
        tmods = syn.get("tier_modifiers", {})
        if sid == "weapon_master":
            for tk, tm in tmods.items():
                if "atk_pct" in tm:
                    tm["phys_atk_pct"] = tm.pop("atk_pct")
        elif sid == "mage":
            for tk, tm in tmods.items():
                if "team_atk_pct" in tm:
                    tm["team_mag_atk_pct"] = tm.pop("team_atk_pct")
                if "atk_pct" in tm:
                    tm["mag_atk_pct"] = tm.pop("atk_pct")

    for it in cfg.get("item_archetypes", []):
        iid = str(it.get("id", ""))
        if iid == "item_phys_atk" and "atk_pct" in it:
            it["phys_atk_pct"] = it.pop("atk_pct")
        elif iid == "item_mag_atk" and "atk_pct" in it:
            it["mag_atk_pct"] = it.pop("atk_pct")
        elif iid == "item_hybrid_aspd" and "atk_pct" in it:
            it["hybrid_atk_pct"] = it.pop("atk_pct")
        elif iid == "item_mana_cast" and "atk_pct" in it:
            it["mag_atk_pct"] = it.pop("atk_pct")
        elif iid == "item_lifesteal_crit" and "atk_pct" in it:
            it["phys_atk_pct"] = it.pop("atk_pct")
    for ex_it in cfg.get("exclusive_items", []):
        if str(ex_it.get("id", "")) == "item_ruby_scythe" and "atk_pct" in ex_it:
            ex_it["hybrid_atk_pct"] = ex_it.pop("atk_pct")

    # Task 1.3: Sync cleaned unit descriptions, curated skills (rebuilt cleanly with zero stale keys),
    # damage_type, scaling_stat, scale_by_star & adjacent buffs
    units_updated = 0
    for u in cfg.get("units", []):
        uid = str(u["id"])
        db_u = db_by_id.get(uid, {})
        if db_u:
            for f in ("skill_title", "skill_description", "skill_attributes_raw"):
                if f in db_u:
                    u[f] = db_u[f]
            if db_u.get("skill_title"):
                u["skill_name"] = str(db_u["skill_title"]).strip()
            if isinstance(db_u.get("stats_by_star"), dict):
                # Preserve 3★ initial_mana / mana_max overrides cleanly
                u["stats_by_star"] = db_u["stats_by_star"]

        if uid in CURATED_SKILL_OVERRIDES:
            # Rebuild cleanly from curated spec so stale legacy keys (shield_pct/aspd_boost/heal_pct) never leak
            se = dict(CURATED_SKILL_OVERRIDES[uid])
        else:
            se = dict(u.get("skill_effect", {}))
            desc = str(u.get("skill_description", ""))
            attrs = [str(x) for x in (u.get("skill_attributes_raw") or [])]
            dmg_t, scal_s = _infer_damage_and_scaling(desc, attrs, str(se.get("kind", "single_burst")))
            se["damage_type"] = dmg_t
            se["scaling_stat"] = scal_s
            base_s = float(se.get("scale", 1.5))
            if base_s > 0.0 and not se.get("scale_by_star"):
                sbs = _extract_star_ratios(attrs, base_s, int(u.get("cost", 1)))
                if sbs:
                    se["scale_by_star"] = sbs
        u["skill_effect"] = se

        if uid in START_ADJACENT_BUFFS:
            u["start_adjacent_buff"] = dict(START_ADJACENT_BUFFS[uid])
        units_updated += 1

    # Task 1.4: Parameterize max_attacks_per_tick for continuous sub-tick attack accumulator
    cfg.setdefault("spatial_combat", {})["max_attacks_per_tick"] = int(
        cfg.get("spatial_combat", {}).get("max_attacks_per_tick", 6)
    )

    # Task 1.6 & Phase 2 config flags:
    # - Remove duplicate `commander_emblems` (keep canonical `emblem_archetypes`)
    cfg.pop("commander_emblems", None)
    # - Document fallback-only nature of win_match / lose_match
    cfg["rewards"]["legacy_terminal_fallback_note"] = (
        "win_match and lose_match are fallback-only when placement_rewards is absent; never double-counted."
    )
    # - Phase 2 parameterized observation schema & training / fast bot-vs-bot flags
    cfg.setdefault("obs_schema_version", "2.6.3")
    cfg.setdefault("training", {})["structured_obs_dropout"] = float(
        cfg.get("training", {}).get("structured_obs_dropout", 0.0)
    )
    cfg.setdefault("lobby_bots", {})["fast_bot_vs_bot_combat"] = False

    # Relativize all hardcoded Windows absolute paths across mcgg_config.json
    cfg = _relativize_obj(cfg)
    cfg_path.write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # 3. Clean configs/cv_rois.json (relative template_search_dirs + remove unused duplicate HSV keys)
    if cv_rois_path.exists():
        cv_rois = json.loads(cv_rois_path.read_text(encoding="utf-8"))
        cv_rois["template_search_dirs"] = ["data/Templates_Captured"]
        sd = cv_rois.get("star_detection", {})
        for dup_k in ("star3_hsv_low", "star3_hsv_high", "star3_min_ratio", "star2_hsv_low", "star2_hsv_high"):
            sd.pop(dup_k, None)
        cv_rois_path.write_text(json.dumps(cv_rois, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    return {
        "ocr_fixes_in_units_db": ocr_fixes,
        "units_updated": units_updated,
        "level_xp_thresholds": reconciled_thresholds,
        "obs_schema_version": cfg["obs_schema_version"],
        "commander_emblems_duplicate_removed": "commander_emblems" not in cfg,
    }


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    print(json.dumps(sync_units_skills_and_hygiene(root), indent=2))
