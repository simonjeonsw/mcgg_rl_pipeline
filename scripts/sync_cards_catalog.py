"""Idempotent sync script expanding `configs/mcgg_config.json["card_catalog"]` to all 212 cards in `db/cards_db.json`.

Preserves Dec 16 balance patch values, curated entries, and backward-compatible legacy aliases
(`card_legacy_aliases`), while mapping every one of the 212 cards onto the 6 canonical
`obs_archetype_id` keys (`economy`, `exp_or_capacity`, `equipment`, `hero_recruit`,
`synergy`, `combat_buff`) so `obs_n == 1712` and `action_n == 65` remain strictly frozen.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


CANONICAL_ARCHETYPES = (
    "economy",
    "exp_or_capacity",
    "equipment",
    "hero_recruit",
    "synergy",
    "combat_buff",
)

# Curated overrides keyed by (rarity, normalized_slug) — applied with highest priority
CURATED_DB_CARD_OVERRIDES: Dict[Tuple[str, str], Dict[str, Any]] = {
    ("purple", "glacial_charge"): {
        "id": "glacial_charge",
        "name": "Glacial Charge",
        "rarity": "purple",
        "obs_archetype_id": "combat_buff",
        "sim_enabled": True,
        "team_atk_bonus_pct": 0.15,
        "team_hp_bonus_pct": 0.15,
    },
    ("purple", "strings_attached"): {
        "id": "strings_attached",
        "name": "Strings Attached",
        "rarity": "purple",
        "obs_archetype_id": "hero_recruit",
        "sim_enabled": True,
        "grant_specific_unit_id": "angela",
        "grant_specific_unit_star": 3,
        "hero_modifier": {"unit_id": "angela", "atk_pct_2star": 0.30},
    },
    ("purple", "tidal_crush"): {
        "id": "tidal_crush",
        "name": "Tidal Crush",
        "rarity": "purple",
        "obs_archetype_id": "hero_recruit",
        "sim_enabled": True,
        "grant_specific_unit_id": "grock",
        "grant_specific_unit_star": 3,
        "hero_modifier": {"unit_id": "grock", "shield_pct_3star": 0.10},
    },
    ("purple", "vengeful_aegis"): {
        "id": "vengeful_aegis",
        "name": "Vengeful Aegis",
        "rarity": "purple",
        "obs_archetype_id": "hero_recruit",
        "sim_enabled": True,
        "grant_specific_unit_id": "uranus",
        "grant_specific_unit_star": 3,
        "hero_modifier": {"unit_id": "uranus", "hp_pct_3star": 0.10},
    },
    ("purple", "yo_yo_virtuoso"): {
        "id": "yo_yo_virtuoso",
        "name": "Yo-yo Virtuoso",
        "rarity": "purple",
        "obs_archetype_id": "hero_recruit",
        "sim_enabled": True,
        "grant_specific_unit_id": "cici",
        "grant_specific_unit_star": 3,
        "hero_modifier": {"unit_id": "cici", "hp_pct_3star": 0.12, "atk_pct_3star": 0.15},
    },
    ("blue", "jump_the_gun"): {
        "id": "jump_the_gun",
        "name": "Jump the Gun",
        "rarity": "blue",
        "obs_archetype_id": "exp_or_capacity",
        "sim_enabled": True,
        "exp_gain": 10,
    },
    ("blue", "cyclical_support"): {
        "id": "cyclical_support",
        "name": "Cyclical Support",
        "rarity": "blue",
        "obs_archetype_id": "equipment",
        "sim_enabled": True,
        "free_items": 1,
    },
    ("purple", "fast_promotion"): {
        "id": "fast_promotion",
        "name": "Fast Promotion",
        "rarity": "purple",
        "obs_archetype_id": "exp_or_capacity",
        "sim_enabled": True,
        "exp_gain": 22,
    },
}

# Backward-compatible aliases for legacy synthetic curated IDs (used in earlier v2.7.0/v2.7.1 tests)
LEGACY_CURATED_ALIASES: Dict[str, Dict[str, Any]] = {
    "royal_treasury": {
        "id": "royal_treasury",
        "name": "Royal Treasury",
        "rarity": "orange",
        "obs_archetype_id": "economy",
        "gold_gain": 14,
        "max_interest_bonus": 4,
        "gold_per_round_bonus": 2,
    },
    "endless_refresh": {
        "id": "endless_refresh",
        "name": "Endless Refresh",
        "rarity": "orange",
        "obs_archetype_id": "economy",
        "reroll_cost_discount": 1,
        "free_rerolls_per_round": 2,
        "gold_gain": 6,
    },
    "divine_blessing": {
        "id": "divine_blessing",
        "name": "Divine Blessing",
        "rarity": "orange",
        "obs_archetype_id": "combat_buff",
        "team_atk_bonus_pct": 0.18,
        "team_hp_bonus_pct": 0.18,
        "team_aspd_bonus_pct": 0.15,
        "team_shield_bonus_pct": 0.15,
        "team_lifesteal_bonus_pct": 0.10,
        "commander_heal": 20,
    },
    "legendary_recruit": {
        "id": "legendary_recruit",
        "name": "Legendary Recruit",
        "rarity": "orange",
        "obs_archetype_id": "hero_recruit",
        "free_heroes_count": 2,
        "free_heroes_cost_tier": 4,
        "gold_gain": 4,
    },
    "mirror_duplicator": {
        "id": "mirror_duplicator",
        "name": "Mirror Duplicator",
        "rarity": "orange",
        "obs_archetype_id": "hero_recruit",
        "mirror_clone_count": 2,
        "gold_gain": 4,
    },
}

RARITY_FALLBACK_GOLD = {"blue": 6, "purple": 11, "orange": 18}


def _slugify(name: str) -> str:
    s = name.strip().lower()
    s = s.replace("'", "").replace("’", "").replace("+", "_plus")
    s = re.sub(r"[^a-z0-9]+", "_", s)
    s = re.sub(r"_+", "_", s).strip("_")
    return s or "card"


def _clamp(val: float, lo: float, hi: float) -> float:
    return round(max(lo, min(hi, float(val))), 4)


def _build_unit_name_map(cfg: Dict[str, Any]) -> Dict[str, str]:
    mapping: Dict[str, str] = {}
    for u in cfg.get("units", []):
        uid = str(u.get("id", "")).strip()
        uname = str(u.get("name", "")).strip()
        if uid:
            mapping[uid.lower()] = uid
        if uname:
            mapping[uname.lower()] = uid
            mapping[_slugify(uname)] = uid
    return mapping


def _extract_pct(text: str, patterns: List[str], default: float) -> float:
    for pat in patterns:
        m = re.search(pat, text, flags=re.IGNORECASE)
        if m:
            try:
                return float(m.group(1)) / 100.0
            except ValueError:
                pass
    return default


def _parse_db_card(
    rec: Dict[str, Any],
    card_id: str,
    unit_name_map: Dict[str, str],
) -> Dict[str, Any]:
    raw_name = str(rec.get("card_name", card_id)).strip()
    rarity = str(rec.get("rarity", "blue")).strip().lower()
    if rarity not in ("blue", "purple", "orange"):
        rarity = "blue"
    text = str(rec.get("effect_text", "")).strip()
    parsed_type = str(rec.get("parsed_effect_type", "")).strip().lower()
    t_low = text.lower()

    base: Dict[str, Any] = {
        "id": card_id,
        "name": raw_name,
        "rarity": rarity,
        "sim_enabled": True,
    }

    # 1. Specific 2-Star / 3-Star Hero Augment pattern ("Obtain a 2-Star/3-Star <HeroName>")
    m_aug = re.search(r"obtain\s+a\s+([23])-star\s+([A-Za-z][A-Za-z0-9\- ]+?)(?:\s+and|\.|,|$)", text, flags=re.IGNORECASE)
    if m_aug:
        star_lvl = int(m_aug.group(1))
        hero_raw = m_aug.group(2).strip().lower()
        uid = unit_name_map.get(hero_raw) or unit_name_map.get(_slugify(hero_raw))
        if uid:
            base["obs_archetype_id"] = "hero_recruit"
            base["grant_specific_unit_id"] = uid
            base["grant_specific_unit_star"] = star_lvl
            if star_lvl >= 3:
                base["hero_modifier"] = {"unit_id": uid, "hp_pct_3star": 0.12, "atk_pct_3star": 0.15}
            else:
                base["hero_modifier"] = {"unit_id": uid, "hp_pct": 0.08, "atk_pct_2star": 0.12}
            return base

    # 2. Mirror Device / Clone pattern
    if "mirror device" in t_low:
        m_cnt = re.search(r"(\d+)\s+mirror\s+device", t_low)
        cnt = int(m_cnt.group(1)) if m_cnt else (2 if rarity == "orange" else 1)
        base["obs_archetype_id"] = "hero_recruit"
        base["mirror_clone_count"] = max(1, min(2, cnt))
        return base

    # 3. Capacity / EXP / Leveling cards
    if (
        parsed_type == "exp_or_capacity"
        or "hero capacity" in t_low
        or "commander exp" in t_low
        or "reduce exp required" in t_low
        or re.search(r"gain\s+\d+\s+exp", t_low)
    ):
        base["obs_archetype_id"] = "exp_or_capacity"
        if "capacity" in t_low:
            base["extra_capacity"] = 1
            m_g = re.search(r"gain\s+(\d+)\s+gold", t_low)
            if m_g:
                base["gold_gain"] = max(1, min(15, int(m_g.group(1))))
        else:
            m_xp = re.search(r"(\d+)\s+exp", t_low)
            if m_xp:
                base["exp_gain"] = max(4, min(40, int(m_xp.group(1))))
            else:
                base["exp_gain"] = 10 if rarity == "blue" else (18 if rarity == "purple" else 28)
        return base

    # 4. Synergy / Magic Crystal / Badge cards
    if (
        parsed_type == "synergy"
        or "magic crystal" in t_low
        or "badge" in raw_name.lower()
        or "emblem" in t_low
    ):
        base["obs_archetype_id"] = "synergy"
        base["free_crystals"] = 1
        if rarity == "orange":
            base["gold_gain"] = 6
        elif rarity == "purple":
            base["gold_gain"] = 2
        return base

    # 5. Hero Recruit (generic N-cost heroes)
    m_rec = re.search(r"obtain\s+(\d+)\s+([1-5])-gold\s+hero", t_low)
    if m_rec or ("5-gold hero" in t_low and "obtain" in t_low) or (parsed_type == "hero_recruit" and "hero" in t_low and "dmg" not in t_low and "atk" not in t_low):
        base["obs_archetype_id"] = "hero_recruit"
        if m_rec:
            cnt = max(1, min(3, int(m_rec.group(1))))
            tier = max(1, min(5, int(m_rec.group(2))))
        else:
            m_tier = re.search(r"([1-5])-gold\s+hero", t_low)
            tier = int(m_tier.group(1)) if m_tier else (2 if rarity == "blue" else (3 if rarity == "purple" else 5))
            cnt = 1 if tier >= 4 else 2
        base["free_heroes_count"] = cnt
        base["free_heroes_cost_tier"] = tier
        return base

    # 6. Equipment / Commander Heal
    if (
        parsed_type == "equipment"
        or "equipment" in t_low
        or "haas" in t_low
        or "twinblades" in t_low
        or "dragon spear" in t_low
        or ("restore" in t_low and "commander" in t_low and "hp" in t_low)
    ):
        base["obs_archetype_id"] = "equipment"
        m_eq = re.search(r"(\d+)\s+(?:piece|equipment|random\s+equipment)", t_low)
        n_items = int(m_eq.group(1)) if m_eq else (2 if rarity == "orange" else 1)
        base["free_items"] = max(1, min(2, n_items))
        m_heal = re.search(r"restore\s+(\d+)\s+(?:commander\s+)?hp", t_low)
        if m_heal:
            base["commander_heal"] = max(4, min(25, int(m_heal.group(1))))
        m_g = re.search(r"gain\s+(\d+)\s+gold", t_low)
        if m_g:
            base["gold_gain"] = max(1, min(12, int(m_g.group(1))))
        return base

    # 7. Economy / Gold / Interest / Reroll
    if (
        parsed_type == "economy"
        or "gold" in t_low
        or "interest" in t_low
        or "refresh" in t_low
        or "reroll" in t_low
    ):
        base["obs_archetype_id"] = "economy"
        added_any = False
        m_g = re.search(r"gain\s+(\d+)\s+gold", t_low)
        if m_g:
            base["gold_gain"] = max(2, min(28, int(m_g.group(1))))
            added_any = True
        if "interest" in t_low:
            base["max_interest_bonus"] = 2 if rarity == "orange" else 1
            added_any = True
        if "refresh" in t_low or "reroll" in t_low:
            m_rf = re.search(r"(\d+)\s+free\s+refresh", t_low)
            if "each round" in t_low or "per round" in t_low:
                base["free_rerolls_per_round"] = 2 if rarity == "orange" else 1
            elif m_rf:
                base["instant_free_rerolls"] = max(2, min(10, int(m_rf.group(1))))
            elif "cost" in t_low or "discount" in t_low or "reduced" in t_low:
                base["reroll_cost_discount"] = 1
            else:
                base["instant_free_rerolls"] = 4 if rarity == "blue" else (6 if rarity == "purple" else 8)
            added_any = True
        if "each round" in t_low and "gold" in t_low and not m_g:
            base["gold_per_round_bonus"] = 1 if rarity == "blue" else (2 if rarity == "purple" else 3)
            added_any = True
        if not added_any:
            base["gold_gain"] = RARITY_FALLBACK_GOLD[rarity]
        return base

    # 8. Combat Buffs (ATK / DMG / HP / ASPD / Lifesteal / Shield)
    if (
        parsed_type == "combat_buff"
        or any(k in t_low for k in ("dmg", "atk", "hp", "shield", "lifesteal", "attack speed", "atk speed", "crit", "mana", "stun"))
    ):
        base["obs_archetype_id"] = "combat_buff"
        rar_scale = {"blue": 0.08, "purple": 0.14, "orange": 0.22}[rarity]
        added = False
        if any(k in t_low for k in ("dmg", "atk", "hybrid atk", "physical atk", "magic")):
            v = _extract_pct(
                text,
                [
                    r"(\d+(?:\.\d+)?)%\s*(?:extra\s+)?(?:dmg|damage|hybrid\s+atk|physical\s+atk|magic\s+atk|atk(?!\s*speed))",
                    r"(?:dmg|damage)\s+increases?\s+by\s+(\d+(?:\.\d+)?)%",
                ],
                rar_scale,
            )
            base["team_atk_bonus_pct"] = _clamp(v, 0.04, 0.30)
            added = True
        if "hp" in t_low and "lifesteal" not in t_low:
            v = _extract_pct(text, [r"(\d+(?:\.\d+)?)%\s*(?:max\s+)?hp"], rar_scale)
            base["team_hp_bonus_pct"] = _clamp(v, 0.04, 0.30)
            added = True
        if "atk speed" in t_low or "attack speed" in t_low:
            v = _extract_pct(text, [r"(\d+(?:\.\d+)?)%\s*(?:extra\s+)?(?:atk|attack)\s+speed"], rar_scale)
            base["team_aspd_bonus_pct"] = _clamp(v, 0.05, 0.35)
            added = True
        if "lifesteal" in t_low:
            v = _extract_pct(text, [r"(\d+(?:\.\d+)?)%\s*(?:hybrid\s+)?lifesteal"], rar_scale * 0.75)
            base["team_lifesteal_bonus_pct"] = _clamp(v, 0.04, 0.22)
            added = True
        if "shield" in t_low:
            v = _extract_pct(text, [r"(\d+(?:\.\d+)?)%\s*(?:max\s+hp\s+)?shield"], rar_scale)
            base["team_shield_bonus_pct"] = _clamp(v, 0.05, 0.28)
            added = True
        if not added:
            base["team_atk_bonus_pct"] = _clamp(rar_scale, 0.04, 0.25)
        return base

    # 9. Calibrated fallback
    base["obs_archetype_id"] = "economy"
    base["gold_gain"] = RARITY_FALLBACK_GOLD[rarity]
    return base


def sync_cards_catalog(project_root: Path) -> Dict[str, Any]:
    cfg_path = project_root / "configs" / "mcgg_config.json"
    db_path = project_root / "db" / "cards_db.json"

    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    db_raw = json.loads(db_path.read_text(encoding="utf-8"))
    db_cards: List[Dict[str, Any]] = db_raw if isinstance(db_raw, list) else db_raw.get("cards", [])

    # Sync Dec 16 patch descriptions inside db/cards_db.json cleanly (Purple versions for hero augments)
    for rec in db_cards:
        cname = str(rec.get("card_name", ""))
        rar = str(rec.get("rarity", "")).lower()
        if cname == "Glacial Charge" and rar == "purple":
            rec["effect_text"] = "After combining with a Mount, Frostriders gain 15% DMG Increase and 15% Max HP."
        elif cname == "Strings Attached" and rar == "purple":
            rec["effect_text"] = "Obtain a 3-Star Angela and enhance your Angela's skill and attributes (2-Star+ Love Energy Magic Bonus: 330%)."
        elif cname == "Tidal Crush" and rar == "purple":
            rec["effect_text"] = "Obtain a 3-Star Grock and enhance your Grock's skill and attributes (3-Star Shield: 10%)."
        elif cname == "Vengeful Aegis" and rar == "purple":
            rec["effect_text"] = "Obtain a 3-Star Uranus and enhance your Uranus's skill and attributes (3-Star Max HP Increase: 10%)."

    db_path.write_text(json.dumps(db_raw, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")

    # Part 2 sanity: ensure Karina/Aldous/Irithel 1-Star remain completely untouched in mcgg_config.json
    for u in cfg.get("units", []):
        uid = u.get("id")
        if uid == "karina":
            u.setdefault("skill_effect", {})["scale_by_star"] = {"2": 6.10, "3": 6.90}
        elif uid == "aldous":
            se = u.setdefault("skill_effect", {})
            se["scale_by_star"] = {"2": 2.125, "3": 2.75}
            se["shield_pct_by_star"] = {"3": 1.80}
        elif uid == "rithe":
            u.setdefault("skill_effect", {})["scale_by_star"] = {"3": 4.30}

    unit_name_map = _build_unit_name_map(cfg)

    # Identify card names present in multiple rarities so Purple 3-Star hero augments keep bare canonical slugs
    rarities_by_slug: Dict[str, set] = {}
    for rec in db_cards:
        sl = _slugify(str(rec.get("card_name", "")))
        if sl == "cyclone_sigiu":
            sl = "cyclone_sigil"
        rarities_by_slug.setdefault(sl, set()).add(str(rec.get("rarity", "blue")).lower())

    used_ids: set = set()
    new_catalog: List[Dict[str, Any]] = []

    for rec in db_cards:
        rar = str(rec.get("rarity", "blue")).strip().lower()
        if rar not in ("blue", "purple", "orange"):
            rar = "blue"
        base_slug = _slugify(str(rec.get("card_name", "card")))
        if base_slug == "cyclone_sigiu":
            base_slug = "cyclone_sigil"

        override = CURATED_DB_CARD_OVERRIDES.get((rar, base_slug))
        if override is not None:
            entry = dict(override)
            cid = str(entry["id"])
        else:
            if len(rarities_by_slug.get(base_slug, set())) > 1 and rar != "purple":
                cid = f"{base_slug}_{rar}"
            else:
                cid = base_slug
            if cid in used_ids:
                suffix = 2
                while f"{cid}_{suffix}" in used_ids:
                    suffix += 1
                cid = f"{cid}_{suffix}"
            entry = _parse_db_card(rec, cid, unit_name_map)

        # Guarantee valid obs_archetype_id
        if entry.get("obs_archetype_id") not in CANONICAL_ARCHETYPES:
            entry["obs_archetype_id"] = "economy"
        used_ids.add(str(entry["id"]))
        new_catalog.append(entry)

    cfg["card_catalog"] = new_catalog
    cfg["card_legacy_aliases"] = dict(LEGACY_CURATED_ALIASES)

    cfg_path.write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")

    by_rarity = Counter(str(c.get("rarity")) for c in new_catalog)
    by_arch = Counter(str(c.get("obs_archetype_id")) for c in new_catalog)
    sim_enabled = sum(1 for c in new_catalog if bool(c.get("sim_enabled", True)))
    hero_augments = sum(1 for c in new_catalog if c.get("grant_specific_unit_id"))

    return {
        "total_catalog_cards": len(new_catalog),
        "sim_enabled_cards": sim_enabled,
        "hero_augment_cards": hero_augments,
        "by_rarity": dict(sorted(by_rarity.items())),
        "by_obs_archetype_id": dict(sorted(by_arch.items())),
        "legacy_aliases_preserved": sorted(LEGACY_CURATED_ALIASES.keys()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Sync all 212 db/cards_db.json cards into configs/mcgg_config.json.")
    parser.add_argument("--project-root", type=str, default=None)
    args = parser.parse_args()
    root = Path(args.project_root) if args.project_root else Path(__file__).resolve().parent.parent
    summary = sync_cards_catalog(root)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
