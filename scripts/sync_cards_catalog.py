"""Idempotent sync script syncing `db/cards_db.csv` -> `db/cards_db.json` -> `configs/mcgg_config.json["card_catalog"]`.

v2.7.8+ features:
- Supports `--from-csv` to import manual user edits from `db/cards_db.csv` (handling UTF-8 / CP1252 / CP949)
  into clean UTF-8 `db/cards_db.json` while preserving official Dec 16 balance patch values.
- Separates catalog completeness (all 212 records in `card_catalog`) from simulation eligibility (`sim_enabled`)
  using explicit `parse_status` (`curated | parsed_verified | commander_exclusive | unmodeled | ocr_corrupted`).
- Gates Commander-Exclusive cards via `exclusive_commander_id` (excluding non-roster commanders like Fanny/Cyclops)
  and Purple 3★ Hero Augments via `min_round: 7`.
- Routes synergy-specific combat buffs (`glacial_charge`, `hail_of_shots`, `critical_spellcraft`, etc.) into
  `synergy_modifier` so only units carrying that synergy receive the buff.
- Syncs normalized `parsed_effect_type` back into `db/cards_db.json` so `src/cv_adapter.py` benefits directly.
- Preserves calibrated hero skill multipliers (`aldous` ATK-scaled shield, normalized `karina`/`rithe`).
"""

from __future__ import annotations

import argparse
import csv
import io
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

# Repair residual minor typos in card titles cleanly
OCR_NAME_REPAIRS: Dict[str, str] = {
    "excellentlrecqui": "Excellent Recruit",
    "excellentl recquit": "Excellent Recruit",
    "littering jeweeje.,": "Glittering Jewels I",
    "glittering jewels i": "Glittering Jewels I",
    "reath of berserk": "Breath of Berserk",
    "ncertain fortune": "Uncertain Fortune",
    "untamed soull": "Untamed Soul I",
    "when your hero's hp": "Untamed Soul II",
    "cyclone sigiu": "Cyclone Sigil",
    "ppening promotion": "Opening Promotion",
    "hhe more, the merrier": "The More, the Merrier",
    "territory agreemen": "Territory Agreement",
    "agreemen": "Territory Agreement",
    "peculiar merchan": "Peculiar Merchant",
    "eculiar merchan": "Peculiar Merchant",
    "chomancer•s blessing": "Echomancer's Blessing",
    "airy tail's blessing": "FAIRY TAIL's Blessing",
    "s ectre's blessing": "SPECTRE's Blessing",
    "ys arbelle's blessing": "Starbelle's Blessing",
    "sarbelle's blessing": "Starbelle's Blessing",
    "awnbringer's blessing": "Dawnbringer's Blessing",
    "ruiser's blessing": "Bruiser's Blessing",
    "ield of fortune+": "Shield of Fortune+",
    "sield of fortune+": "Shield of Fortune+",
    "xperienced shu e": "Experienced Shuffle",
    "experienced shu e+": "Experienced Shuffle+",
    "rising festivi ies": "Rising Festivities",
    "talisman unleashe": "Talisman Unleashed",
    "ogue mercenary": "Rogue Mercenary",
    "dimensional sho ii": "Dimensional Shot II",
    "irl of carnage": "Whirl of Carnage",
    "critical spellciaft": "Critical Spellcraft",
    "eapon master's badge": "Weapon Master's Badge",
    "eéhomancer's badge": "Echomancer's Badge",
    "tail's badge": "FAIRY TAIL's Badge",
    "s arggægris blessing": "Stargazer's Blessing",
    "ally's call*": "Ally's Call",
    "•agura's power": "Kagura's Power",
}

OCR_CORRUPTED_RAW_LOWERS = {
    "2fylly armed",
    "hturret of guardians",
    "arqygqy iii",
    "geyqpey's windfall",
    "obtain golden staff,",
    "of holy objects",
    "copyca_tf",
    "for each 1 tile(s)",
}

# Curated overrides keyed by (rarity, normalized_slug) — highest priority
CURATED_DB_CARD_OVERRIDES: Dict[Tuple[str, str], Dict[str, Any]] = {
    # Dec 16 Patch Cards + Purple 3★ Hero Augments (min_round=7 blocks Round 2 I-2 instant 3★)
    ("purple", "glacial_charge"): {
        "id": "glacial_charge",
        "name": "Glacial Charge",
        "rarity": "purple",
        "obs_archetype_id": "combat_buff",
        "sim_enabled": True,
        "parse_status": "curated",
        "synergy_modifier": {"synergy_id": "frostrider", "atk_pct": 0.15, "hp_pct": 0.15},
    },
    ("purple", "strings_attached"): {
        "id": "strings_attached",
        "name": "Strings Attached",
        "rarity": "purple",
        "obs_archetype_id": "hero_recruit",
        "sim_enabled": True,
        "parse_status": "curated",
        "min_round": 7,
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
        "parse_status": "curated",
        "min_round": 7,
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
        "parse_status": "curated",
        "min_round": 7,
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
        "parse_status": "curated",
        "min_round": 7,
        "grant_specific_unit_id": "cici",
        "grant_specific_unit_star": 3,
        "hero_modifier": {"unit_id": "cici", "hp_pct_3star": 0.12, "atk_pct_3star": 0.15},
    },
    ("purple", "steel_cyclone"): {
        "id": "steel_cyclone",
        "name": "Steel Cyclone",
        "rarity": "purple",
        "obs_archetype_id": "hero_recruit",
        "sim_enabled": True,
        "parse_status": "curated",
        "min_round": 7,
        "grant_specific_unit_id": "jaw",
        "grant_specific_unit_star": 3,
        "hero_modifier": {"unit_id": "jaw", "hp_pct_3star": 0.12, "atk_pct_3star": 0.15},
    },
    ("purple", "cyclone_sigil"): {
        "id": "cyclone_sigil",
        "name": "Cyclone Sigil",
        "rarity": "purple",
        "obs_archetype_id": "hero_recruit",
        "sim_enabled": True,
        "parse_status": "curated",
        "min_round": 7,
        "grant_specific_unit_id": "vale",
        "grant_specific_unit_star": 3,
        "hero_modifier": {"unit_id": "vale", "hp_pct_3star": 0.12, "atk_pct_3star": 0.15},
    },
    # Synergy-scoped combat buff cards (never unconditional team-wide buffs)
    ("purple", "hail_of_shots"): {
        "id": "hail_of_shots",
        "name": "Hail of Shots",
        "rarity": "purple",
        "obs_archetype_id": "combat_buff",
        "sim_enabled": True,
        "parse_status": "curated",
        "synergy_modifier": {"synergy_id": "deadeye", "aspd_pct": 0.25},
    },
    ("purple", "critical_spellcraft"): {
        "id": "critical_spellcraft",
        "name": "Critical Spellcraft",
        "rarity": "purple",
        "obs_archetype_id": "combat_buff",
        "sim_enabled": True,
        "parse_status": "curated",
        "synergy_modifier": {"synergy_id": "mage", "atk_pct": 0.25},
    },
    ("purple", "knockout_punch"): {
        "id": "knockout_punch",
        "name": "Knockout Punch",
        "rarity": "purple",
        "obs_archetype_id": "combat_buff",
        "sim_enabled": True,
        "parse_status": "curated",
        "synergy_modifier": {"synergy_id": "bruiser", "atk_pct": 0.12, "hp_pct": 0.10},
    },
    ("purple", "aftershock"): {
        "id": "aftershock",
        "name": "Aftershock",
        "rarity": "purple",
        "obs_archetype_id": "combat_buff",
        "sim_enabled": True,
        "parse_status": "curated",
        "synergy_modifier": {"synergy_id": "defender", "hp_pct": 0.12, "shield_pct": 0.10},
    },
    ("purple", "blazing_valor"): {
        "id": "blazing_valor",
        "name": "Blazing Valor",
        "rarity": "purple",
        "obs_archetype_id": "combat_buff",
        "sim_enabled": True,
        "parse_status": "curated",
        "synergy_modifier": {"synergy_id": "dauntless", "hp_pct": 0.15, "atk_pct": 0.15},
    },
    ("purple", "whirl_of_carnage"): {
        "id": "whirl_of_carnage",
        "name": "Whirl of Carnage",
        "rarity": "purple",
        "obs_archetype_id": "combat_buff",
        "sim_enabled": True,
        "parse_status": "curated",
        "synergy_modifier": {"synergy_id": "weapon_master", "atk_pct": 0.18},
    },
    ("purple", "star_chorus"): {
        "id": "star_chorus",
        "name": "Star Chorus",
        "rarity": "purple",
        "obs_archetype_id": "combat_buff",
        "sim_enabled": True,
        "parse_status": "curated",
        "synergy_modifier": {"synergy_id": "stargazer", "atk_pct": 0.18},
    },
    ("purple", "shrouded_blade"): {
        "id": "shrouded_blade",
        "name": "Shrouded Blade",
        "rarity": "purple",
        "obs_archetype_id": "combat_buff",
        "sim_enabled": True,
        "parse_status": "curated",
        "synergy_modifier": {"synergy_id": "swiftblade", "atk_pct": 0.18},
    },
    ("purple", "titan_uplink"): {
        "id": "titan_uplink",
        "name": "Titan Uplink",
        "rarity": "purple",
        "obs_archetype_id": "combat_buff",
        "sim_enabled": True,
        "parse_status": "curated",
        "synergy_modifier": {"synergy_id": "titan", "atk_pct": 0.15, "hp_pct": 0.15},
    },
    ("purple", "kindred_flames"): {
        "id": "kindred_flames",
        "name": "Kindred Flames",
        "rarity": "purple",
        "obs_archetype_id": "combat_buff",
        "sim_enabled": True,
        "parse_status": "curated",
        "synergy_modifier": {"synergy_id": "fairy_tail", "atk_pct": 0.18},
    },
    ("purple", "seal_dispel"): {
        "id": "seal_dispel",
        "name": "Seal Dispel",
        "rarity": "purple",
        "obs_archetype_id": "combat_buff",
        "sim_enabled": True,
        "parse_status": "curated",
        "synergy_modifier": {"synergy_id": "dawnbringer", "atk_pct": 0.12, "hp_pct": 0.12},
    },
    # Fixed & newly cleaned cards from CSV audit
    ("purple", "forbidden_power"): {
        "id": "forbidden_power",
        "name": "Forbidden Power",
        "rarity": "purple",
        "obs_archetype_id": "combat_buff",
        "sim_enabled": True,
        "parse_status": "curated",
        "team_atk_bonus_pct": 0.22,
        "team_hp_bonus_pct": -0.08,
    },
    ("blue", "untamed_soul_i"): {
        "id": "untamed_soul_i",
        "name": "Untamed Soul I",
        "rarity": "blue",
        "obs_archetype_id": "combat_buff",
        "sim_enabled": True,
        "parse_status": "curated",
        "team_aspd_bonus_pct": 0.12,
    },
    ("purple", "untamed_soul_ii"): {
        "id": "untamed_soul_ii",
        "name": "Untamed Soul II",
        "rarity": "purple",
        "obs_archetype_id": "combat_buff",
        "sim_enabled": True,
        "parse_status": "curated",
        "team_aspd_bonus_pct": 0.18,
    },
    ("orange", "untamed_soul"): {
        "id": "untamed_soul",
        "name": "Untamed Soul",
        "rarity": "orange",
        "obs_archetype_id": "combat_buff",
        "sim_enabled": True,
        "parse_status": "curated",
        "team_aspd_bonus_pct": 0.25,
    },
    ("blue", "dimensional_shot_i"): {
        "id": "dimensional_shot_i",
        "name": "Dimensional Shot I",
        "rarity": "blue",
        "obs_archetype_id": "combat_buff",
        "sim_enabled": True,
        "parse_status": "curated",
        "team_atk_bonus_pct": 0.10,
    },
    ("purple", "dimensional_shot_ii"): {
        "id": "dimensional_shot_ii",
        "name": "Dimensional Shot II",
        "rarity": "purple",
        "obs_archetype_id": "combat_buff",
        "sim_enabled": True,
        "parse_status": "curated",
        "team_atk_bonus_pct": 0.16,
    },
    ("orange", "dimensional_shot_iii"): {
        "id": "dimensional_shot_iii",
        "name": "Dimensional Shot III",
        "rarity": "orange",
        "obs_archetype_id": "combat_buff",
        "sim_enabled": True,
        "parse_status": "curated",
        "team_atk_bonus_pct": 0.25,
    },
    ("blue", "purest_power_i"): {
        "id": "purest_power_i_blue",
        "name": "Purest Power I",
        "rarity": "blue",
        "obs_archetype_id": "combat_buff",
        "sim_enabled": True,
        "parse_status": "curated",
        "team_atk_bonus_pct": 0.10,
    },
    ("purple", "purest_power_ii"): {
        "id": "purest_power_ii",
        "name": "Purest Power II",
        "rarity": "purple",
        "obs_archetype_id": "combat_buff",
        "sim_enabled": True,
        "parse_status": "curated",
        "team_atk_bonus_pct": 0.15,
    },
    ("blue", "rogues_aid"): {
        "id": "rogues_aid",
        "name": "Rogue's Aid",
        "rarity": "blue",
        "obs_archetype_id": "equipment",
        "sim_enabled": True,
        "parse_status": "curated",
        "free_items": 1,
    },
    ("orange", "the_hunt"): {
        "id": "the_hunt",
        "name": "The Hunt",
        "rarity": "orange",
        "obs_archetype_id": "equipment",
        "sim_enabled": True,
        "parse_status": "curated",
        "free_items": 2,
        "gold_gain": 10,
    },
    ("orange", "box_of_holy_objects"): {
        "id": "box_of_holy_objects",
        "name": "Box of Holy Objects",
        "rarity": "orange",
        "obs_archetype_id": "equipment",
        "sim_enabled": True,
        "parse_status": "curated",
        "free_items": 2,
        "gold_gain": 10,
    },
    ("orange", "fortified"): {
        "id": "fortified",
        "name": "Fortified",
        "rarity": "orange",
        "obs_archetype_id": "equipment",
        "sim_enabled": True,
        "parse_status": "curated",
        "free_items": 2,
        "gold_gain": 10,
    },
    ("orange", "fully_armed"): {
        "id": "fully_armed",
        "name": "Fully Armed",
        "rarity": "orange",
        "obs_archetype_id": "combat_buff",
        "sim_enabled": True,
        "parse_status": "curated",
        "team_atk_bonus_pct": 0.15,
        "team_hp_bonus_pct": 0.15,
    },
    ("orange", "copycat"): {
        "id": "copycat",
        "name": "Copycat",
        "rarity": "orange",
        "obs_archetype_id": "equipment",
        "sim_enabled": True,
        "parse_status": "curated",
        "gold_gain": 6,
        "free_items": 1,
    },
    ("orange", "ethereal_essence"): {
        "id": "ethereal_essence",
        "name": "Ethereal Essence",
        "rarity": "orange",
        "obs_archetype_id": "combat_buff",
        "sim_enabled": True,
        "parse_status": "curated",
        "team_atk_bonus_pct": 0.16,
        "team_aspd_bonus_pct": 0.16,
    },
    ("orange", "glorious_claim"): {
        "id": "glorious_claim",
        "name": "Glorious Claim",
        "rarity": "orange",
        "obs_archetype_id": "economy",
        "sim_enabled": True,
        "parse_status": "curated",
        "gold_gain": 8,
        "gold_per_round_bonus": 2,
    },
    ("orange", "glorious_claim_plus"): {
        "id": "glorious_claim_plus",
        "name": "Glorious Claim+",
        "rarity": "orange",
        "obs_archetype_id": "economy",
        "sim_enabled": True,
        "parse_status": "curated",
        "gold_gain": 12,
        "gold_per_round_bonus": 2,
    },
    ("orange", "disco_fever"): {
        "id": "disco_fever",
        "name": "Disco Fever",
        "rarity": "orange",
        "obs_archetype_id": "combat_buff",
        "sim_enabled": True,
        "parse_status": "curated",
        "team_atk_bonus_pct": 0.18,
    },
    ("orange", "allys_call"): {
        "id": "allys_call",
        "name": "Ally's Call",
        "rarity": "orange",
        "obs_archetype_id": "economy",
        "sim_enabled": True,
        "parse_status": "curated",
        "gold_gain": 12,
        "free_heroes_count": 1,
        "free_heroes_cost_tier": 3,
    },
    ("purple", "payday"): {
        "id": "payday",
        "name": "Payday",
        "rarity": "purple",
        "obs_archetype_id": "economy",
        "sim_enabled": True,
        "parse_status": "curated",
        "gold_gain": 7,
        "temp_gold_per_round": 7,
        "temp_gold_rounds": 2,
    },
    ("orange", "payday_iii"): {
        "id": "payday_iii",
        "name": "Payday III",
        "rarity": "orange",
        "obs_archetype_id": "economy",
        "sim_enabled": True,
        "parse_status": "curated",
        "gold_gain": 12,
        "temp_gold_per_round": 12,
        "temp_gold_rounds": 2,
    },
    ("blue", "victorys_blessing"): {
        "id": "victorys_blessing",
        "name": "Victory's Blessing",
        "rarity": "blue",
        "obs_archetype_id": "combat_buff",
        "sim_enabled": True,
        "parse_status": "curated",
        "commander_shield_gain": 8,
    },
    ("blue", "rock_solid"): {
        "id": "rock_solid",
        "name": "Rock Solid",
        "rarity": "blue",
        "obs_archetype_id": "combat_buff",
        "sim_enabled": True,
        "parse_status": "curated",
        "commander_shield_gain": 20,
    },
    ("orange", "shield_of_fortune"): {
        "id": "shield_of_fortune",
        "name": "Shield of Fortune",
        "rarity": "orange",
        "obs_archetype_id": "economy",
        "sim_enabled": True,
        "parse_status": "curated",
        "gold_gain": 10,
        "commander_shield_gain": 30,
    },
    ("orange", "shield_of_fortune_plus"): {
        "id": "shield_of_fortune_plus",
        "name": "Shield of Fortune+",
        "rarity": "orange",
        "obs_archetype_id": "economy",
        "sim_enabled": True,
        "parse_status": "curated",
        "gold_gain": 15,
        "commander_shield_gain": 30,
    },
    ("orange", "death_oracle"): {
        "id": "death_oracle",
        "name": "Death Oracle",
        "rarity": "orange",
        "obs_archetype_id": "economy",
        "sim_enabled": True,
        "parse_status": "curated",
        "reroll_cost_discount": 1,
        "commander_shield_gain": 35,
    },
    ("blue", "rising_fury_i"): {
        "id": "rising_fury_i",
        "name": "Rising Fury I",
        "rarity": "blue",
        "obs_archetype_id": "combat_buff",
        "sim_enabled": True,
        "parse_status": "curated",
        "team_atk_bonus_pct": 0.08,
    },
    ("purple", "rising_fury_ii"): {
        "id": "rising_fury_ii",
        "name": "Rising Fury II",
        "rarity": "purple",
        "obs_archetype_id": "combat_buff",
        "sim_enabled": True,
        "parse_status": "curated",
        "team_atk_bonus_pct": 0.13,
    },
    ("orange", "rising_fury_iii"): {
        "id": "rising_fury_iii",
        "name": "Rising Fury III",
        "rarity": "orange",
        "obs_archetype_id": "combat_buff",
        "sim_enabled": True,
        "parse_status": "curated",
        "team_atk_bonus_pct": 0.22,
    },
    ("purple", "pas_de_deux"): {
        "id": "pas_de_deux",
        "name": "Pas de Deux",
        "rarity": "purple",
        "obs_archetype_id": "combat_buff",
        "sim_enabled": True,
        "parse_status": "curated",
        "team_atk_bonus_pct": 0.14,
        "team_hp_bonus_pct": 0.08,
    },
    ("purple", "exclusive_fan"): {
        "id": "exclusive_fan",
        "name": "Exclusive Fan",
        "rarity": "purple",
        "obs_archetype_id": "combat_buff",
        "sim_enabled": True,
        "parse_status": "curated",
        "synergy_modifier": {"synergy_id": "starbelle", "atk_pct": 0.16},
    },
    ("blue", "uncertain_fortune"): {
        "id": "uncertain_fortune",
        "name": "Uncertain Fortune",
        "rarity": "blue",
        "obs_archetype_id": "economy",
        "sim_enabled": True,
        "parse_status": "curated",
        "random_gold_choices": [7, 15],
    },
    ("orange", "journeys_windfall"): {
        "id": "journeys_windfall",
        "name": "Journey's Windfall",
        "rarity": "orange",
        "obs_archetype_id": "economy",
        "sim_enabled": True,
        "parse_status": "curated",
        "gold_gain": 10,
        "gold_per_round_bonus": 2,
    },
    ("purple", "total_domination"): {
        "id": "total_domination",
        "name": "Total Domination",
        "rarity": "purple",
        "obs_archetype_id": "equipment",
        "sim_enabled": True,
        "parse_status": "curated",
        "free_items": 1,
        "team_hp_bonus_pct": 0.06,
    },
    ("purple", "steel_front"): {
        "id": "steel_front",
        "name": "Steel Front",
        "rarity": "purple",
        "obs_archetype_id": "combat_buff",
        "sim_enabled": True,
        "parse_status": "curated",
        "team_hp_bonus_pct": 0.14,
    },
    ("purple", "peerless_valor"): {
        "id": "peerless_valor",
        "name": "Peerless Valor",
        "rarity": "purple",
        "obs_archetype_id": "combat_buff",
        "sim_enabled": True,
        "parse_status": "curated",
        "team_aspd_bonus_pct": 0.14,
    },
    ("purple", "reinforcement_plus"): {
        "id": "reinforcement_plus",
        "name": "Reinforcement+",
        "rarity": "purple",
        "obs_archetype_id": "hero_recruit",
        "sim_enabled": True,
        "parse_status": "curated",
        "free_heroes_count": 1,
        "free_heroes_cost_tier": 4,
        "free_heroes_star": 2,
    },
    ("orange", "premium_client_ii"): {
        "id": "premium_client_ii",
        "name": "Premium Client II",
        "rarity": "orange",
        "obs_archetype_id": "economy",
        "sim_enabled": True,
        "parse_status": "curated",
        "instant_free_rerolls": 6,
        "free_rerolls_per_round": 2,
        "reroll_cost_discount": 1,
    },
    ("orange", "golden_era"): {
        "id": "golden_era",
        "name": "Golden Era",
        "rarity": "orange",
        "obs_archetype_id": "economy",
        "sim_enabled": True,
        "parse_status": "curated",
        "instant_free_rerolls": 10,
        "free_rerolls_per_round": 2,
    },
    ("orange", "golden_era_plus"): {
        "id": "golden_era_plus",
        "name": "Golden Era+",
        "rarity": "orange",
        "obs_archetype_id": "economy",
        "sim_enabled": True,
        "parse_status": "curated",
        "instant_free_rerolls": 12,
        "free_rerolls_per_round": 3,
    },
    ("purple", "magic_surge"): {
        "id": "magic_surge",
        "name": "Magic Surge",
        "rarity": "purple",
        "obs_archetype_id": "combat_buff",
        "sim_enabled": True,
        "parse_status": "curated",
        "team_atk_bonus_pct": 0.14,
        "team_aspd_bonus_pct": 0.10,
    },
    ("purple", "glorious_rogue"): {
        "id": "glorious_rogue",
        "name": "Glorious Rogue",
        "rarity": "purple",
        "obs_archetype_id": "equipment",
        "sim_enabled": True,
        "parse_status": "curated",
        "free_items": 1,
        "team_atk_bonus_pct": 0.08,
    },
    ("purple", "trust_fund"): {
        "id": "trust_fund",
        "name": "Trust Fund",
        "rarity": "purple",
        "obs_archetype_id": "economy",
        "sim_enabled": True,
        "parse_status": "curated",
        "gold_gain": 12,
        "gold_per_round_bonus": 1,
    },
    ("purple", "neon_zenith"): {
        "id": "neon_zenith",
        "name": "Neon Zenith",
        "rarity": "purple",
        "obs_archetype_id": "exp_or_capacity",
        "sim_enabled": True,
        "parse_status": "curated",
        "exp_gain": 8,
        "free_heroes_count": 1,
        "free_heroes_cost_tier": 4,
    },
    ("purple", "fast_promotion"): {
        "id": "fast_promotion",
        "name": "Fast Promotion",
        "rarity": "purple",
        "obs_archetype_id": "hero_recruit",
        "sim_enabled": False,
        "parse_status": "unmodeled",
    },
    ("orange", "constellation"): {
        "id": "constellation",
        "name": "Constellation",
        "rarity": "orange",
        "obs_archetype_id": "combat_buff",
        "sim_enabled": True,
        "parse_status": "curated",
        "team_atk_bonus_pct": 0.15,
        "team_hp_bonus_pct": 0.15,
    },
    ("blue", "jump_the_gun"): {
        "id": "jump_the_gun",
        "name": "Jump the Gun",
        "rarity": "blue",
        "obs_archetype_id": "exp_or_capacity",
        "sim_enabled": True,
        "parse_status": "curated",
        "exp_gain": 8,
    },
    ("blue", "jump_the_gun_plus"): {
        "id": "jump_the_gun_plus",
        "name": "Jump the Gun+",
        "rarity": "blue",
        "obs_archetype_id": "exp_or_capacity",
        "sim_enabled": True,
        "parse_status": "curated",
        "exp_gain": 11,
    },
    ("blue", "cyclical_support"): {
        "id": "cyclical_support",
        "name": "Cyclical Support",
        "rarity": "blue",
        "obs_archetype_id": "equipment",
        "sim_enabled": True,
        "parse_status": "curated",
        "free_items": 1,
    },
    ("blue", "glittering_jewels_i"): {
        "id": "glittering_jewels_i",
        "name": "Glittering Jewels I",
        "rarity": "blue",
        "obs_archetype_id": "economy",
        "sim_enabled": True,
        "parse_status": "curated",
        "instant_free_rerolls": 5,
    },
    ("purple", "customize_recruitment_ii"): {
        "id": "customize_recruitment_ii",
        "name": "Customize Recruitment II",
        "rarity": "purple",
        "obs_archetype_id": "economy",
        "sim_enabled": True,
        "parse_status": "curated",
        "instant_free_rerolls": 6,
        "gold_gain": 4,
    },
    ("purple", "premium_client_i"): {
        "id": "premium_client_i",
        "name": "Premium Client I",
        "rarity": "purple",
        "obs_archetype_id": "economy",
        "sim_enabled": True,
        "parse_status": "curated",
        "instant_free_rerolls": 6,
        "free_rerolls_per_round": 1,
    },
    ("orange", "yu_zhongs_power"): {
        "id": "yu_zhongs_power",
        "name": "Yu Zhong's Power",
        "rarity": "orange",
        "obs_archetype_id": "economy",
        "sim_enabled": True,
        "parse_status": "commander_exclusive",
        "exclusive_commander_id": "yu_zhong",
        "gold_gain": 12,
        "free_items": 1,
        "team_atk_bonus_pct": 0.08,
    },
    ("orange", "kaleas_power"): {
        "id": "kaleas_power",
        "name": "Kalea's Power",
        "rarity": "orange",
        "obs_archetype_id": "economy",
        "sim_enabled": True,
        "parse_status": "commander_exclusive",
        "exclusive_commander_id": "kalea",
        "random_gold_choices": [21, 28, 35],
    },
    ("blue", "excellent_recruit"): {
        "id": "excellent_recruit",
        "name": "Excellent Recruit",
        "rarity": "blue",
        "obs_archetype_id": "hero_recruit",
        "sim_enabled": True,
        "parse_status": "curated",
        "free_heroes_count": 2,
        "free_heroes_cost_tier": 3,
    },
    ("orange", "opening_promotion"): {
        "id": "opening_promotion",
        "name": "Opening Promotion",
        "rarity": "orange",
        "obs_archetype_id": "economy",
        "sim_enabled": True,
        "parse_status": "curated",
        "gold_gain": 4,
        "gold_per_round_bonus": 3,
    },
    ("orange", "the_more_the_merrier"): {
        "id": "the_more_the_merrier",
        "name": "The More, the Merrier",
        "rarity": "orange",
        "obs_archetype_id": "economy",
        "sim_enabled": True,
        "parse_status": "curated",
        "gold_per_round_bonus": 3,
    },
    ("orange", "rising_festivities"): {
        "id": "rising_festivities",
        "name": "Rising Festivities",
        "rarity": "orange",
        "obs_archetype_id": "hero_recruit",
        "sim_enabled": True,
        "parse_status": "curated",
        "gold_gain": 5,
        "free_heroes_count": 2,
        "free_heroes_cost_tier": 4,
    },
    ("orange", "technological_revolution_plus"): {
        "id": "technological_revolution_plus",
        "name": "Technological Revolution+",
        "rarity": "orange",
        "obs_archetype_id": "exp_or_capacity",
        "sim_enabled": True,
        "parse_status": "curated",
        "exp_gain": 28,
    },
    ("orange", "technological_revolution"): {
        "id": "technological_revolution",
        "name": "Technological Revolution",
        "rarity": "orange",
        "obs_archetype_id": "exp_or_capacity",
        "sim_enabled": True,
        "parse_status": "curated",
        "exp_gain": 24,
    },
    # Symmetric 21-Roster Commander-Exclusive `<Name>'s Power` cards (strictly gated via exclusive_commander_id).
    # For commanders that have BOTH a generic and an `(Exclusive to ...)` DB record (Alice, Lunox, Ruby),
    # the exclusive variant is matched via `CURATED_EXCLUSIVE_POWER_OVERRIDES` and the generic variant
    # is matched via `CURATED_SHARED_POWER_OVERRIDES` with `exclude_commander_id` so the active commander
    # automatically receives their transformed Exclusive variant while other commanders roll the generic one.
    ("orange", "aamons_power"): {
        "id": "aamons_power",
        "name": "Aamon's Power",
        "rarity": "orange",
        "obs_archetype_id": "economy",
        "sim_enabled": True,
        "parse_status": "commander_exclusive",
        "exclusive_commander_id": "aamon",
        "gold_gain": 8,
        "gold_per_round_bonus": 2,
    },
    ("orange", "chous_power"): {
        "id": "chous_power",
        "name": "Chou's Power",
        "rarity": "orange",
        "obs_archetype_id": "equipment",
        "sim_enabled": True,
        "parse_status": "commander_exclusive",
        "exclusive_commander_id": "chou",
        "free_items": 2,
        "gold_gain": 4,
    },
    ("orange", "dyrroths_power"): {
        "id": "dyrroths_power",
        "name": "Dyrroth's Power",
        "rarity": "orange",
        "obs_archetype_id": "hero_recruit",
        "sim_enabled": True,
        "parse_status": "commander_exclusive",
        "exclusive_commander_id": "dyroth",
        "free_heroes_count": 2,
        "free_heroes_cost_tier": 4,
        "exp_gain": 6,
    },
    ("orange", "francos_power"): {
        "id": "francos_power",
        "name": "Franco's Power",
        "rarity": "orange",
        "obs_archetype_id": "equipment",
        "sim_enabled": True,
        "parse_status": "commander_exclusive",
        "exclusive_commander_id": "franco",
        "free_items": 1,
        "gold_gain": 10,
        "gold_per_round_bonus": 1,
    },
    ("orange", "guineveres_power"): {
        "id": "guineveres_power",
        "name": "Guinevere's Power",
        "rarity": "orange",
        "obs_archetype_id": "economy",
        "sim_enabled": True,
        "parse_status": "commander_exclusive",
        "exclusive_commander_id": "guinevere",
        "free_rerolls_per_round": 2,
        "gold_gain": 6,
    },
    ("orange", "gusions_power"): {
        "id": "gusions_power",
        "name": "Gusion's Power",
        "rarity": "orange",
        "obs_archetype_id": "synergy",
        "sim_enabled": True,
        "parse_status": "commander_exclusive",
        "exclusive_commander_id": "gusion",
        "free_crystals": 1,
        "gold_gain": 6,
    },
    ("orange", "harleys_power"): {
        "id": "harleys_power",
        "name": "Harley's Power",
        "rarity": "orange",
        "obs_archetype_id": "hero_recruit",
        "sim_enabled": True,
        "parse_status": "commander_exclusive",
        "exclusive_commander_id": "harley",
        "gold_gain": 6,
        "free_heroes_count": 2,
        "free_heroes_cost_tier": 4,
    },
    ("orange", "kaguras_power"): {
        "id": "kaguras_power",
        "name": "Kagura's Power",
        "rarity": "orange",
        "obs_archetype_id": "combat_buff",
        "sim_enabled": True,
        "parse_status": "commander_exclusive",
        "exclusive_commander_id": "kagura",
        "team_atk_bonus_pct": 0.12,
        "team_lifesteal_bonus_pct": 0.10,
        "gold_gain": 4,
    },
    ("orange", "lancelots_power"): {
        "id": "lancelots_power",
        "name": "Lancelot's Power",
        "rarity": "orange",
        "obs_archetype_id": "economy",
        "sim_enabled": True,
        "parse_status": "commander_exclusive",
        "exclusive_commander_id": "lancelot",
        "gold_gain": 8,
        "gold_per_round_bonus": 2,
    },
    ("orange", "laylas_power"): {
        "id": "laylas_power",
        "name": "Layla's Power",
        "rarity": "orange",
        "obs_archetype_id": "hero_recruit",
        "sim_enabled": True,
        "parse_status": "commander_exclusive",
        "exclusive_commander_id": "layla",
        "free_heroes_count": 2,
        "free_heroes_cost_tier": 4,
        "gold_gain": 6,
    },
    ("orange", "lings_power"): {
        "id": "lings_power",
        "name": "Ling's Power",
        "rarity": "orange",
        "obs_archetype_id": "hero_recruit",
        "sim_enabled": True,
        "parse_status": "commander_exclusive",
        "exclusive_commander_id": "ling",
        "free_heroes_count": 2,
        "free_heroes_cost_tier": 4,
        "gold_gain": 4,
    },
    ("orange", "minotaurs_power"): {
        "id": "minotaurs_power",
        "name": "Minotaur's Power",
        "rarity": "orange",
        "obs_archetype_id": "equipment",
        "sim_enabled": True,
        "parse_status": "commander_exclusive",
        "exclusive_commander_id": "minotaour",
        "free_items": 2,
        "gold_gain": 6,
    },
    ("orange", "moskovs_power"): {
        "id": "moskovs_power",
        "name": "Moskov's Power",
        "rarity": "orange",
        "obs_archetype_id": "hero_recruit",
        "sim_enabled": True,
        "parse_status": "commander_exclusive",
        "exclusive_commander_id": "moscov",
        "free_heroes_count": 2,
        "free_heroes_cost_tier": 4,
        "gold_gain": 4,
    },
    ("orange", "nanas_power"): {
        "id": "nanas_power",
        "name": "Nana's Power",
        "rarity": "orange",
        "obs_archetype_id": "equipment",
        "sim_enabled": True,
        "parse_status": "commander_exclusive",
        "exclusive_commander_id": "nana",
        "free_items": 1,
        "gold_gain": 8,
        "commander_shield_gain": 15,
    },
    ("orange", "paquitos_power"): {
        "id": "paquitos_power",
        "name": "Paquito's Power",
        "rarity": "orange",
        "obs_archetype_id": "hero_recruit",
        "sim_enabled": True,
        "parse_status": "commander_exclusive",
        "exclusive_commander_id": "paquito",
        "mirror_clone_count": 2,
        "gold_gain": 3,
    },
    ("orange", "vales_power"): {
        "id": "vales_power",
        "name": "Vale's Power",
        "rarity": "orange",
        "obs_archetype_id": "economy",
        "sim_enabled": True,
        "parse_status": "commander_exclusive",
        "exclusive_commander_id": "vale",
        "gold_gain": 9,
        "free_rerolls_per_round": 1,
    },
    ("orange", "valirs_power"): {
        "id": "valirs_power",
        "name": "Valir's Power",
        "rarity": "orange",
        "obs_archetype_id": "economy",
        "sim_enabled": True,
        "parse_status": "commander_exclusive",
        "exclusive_commander_id": "valir",
        "gold_gain": 10,
        "free_items": 1,
        "exp_gain": 6,
    },
    ("orange", "wanwans_power"): {
        "id": "wanwans_power",
        "name": "Wanwan's Power",
        "rarity": "orange",
        "obs_archetype_id": "economy",
        "sim_enabled": True,
        "parse_status": "commander_exclusive",
        "exclusive_commander_id": "wanwan",
        "gold_gain": 8,
        "gold_per_round_bonus": 2,
    },
    # Equipment-condition passive cards (must NOT falsely grant free_items)
    ("blue", "magic_immersion_i"): {
        "id": "magic_immersion_i",
        "name": "Magic Immersion I",
        "rarity": "blue",
        "obs_archetype_id": "combat_buff",
        "sim_enabled": True,
        "parse_status": "curated",
        "team_atk_bonus_pct": 0.06,
        "team_aspd_bonus_pct": 0.06,
    },
    ("purple", "magic_immersion_ii"): {
        "id": "magic_immersion_ii",
        "name": "Magic Immersion II",
        "rarity": "purple",
        "obs_archetype_id": "combat_buff",
        "sim_enabled": True,
        "parse_status": "curated",
        "team_atk_bonus_pct": 0.10,
        "team_aspd_bonus_pct": 0.10,
    },
    ("orange", "magic_immersion_iii"): {
        "id": "magic_immersion_iii",
        "name": "Magic Immersion III",
        "rarity": "orange",
        "obs_archetype_id": "combat_buff",
        "sim_enabled": True,
        "parse_status": "curated",
        "team_atk_bonus_pct": 0.16,
        "team_aspd_bonus_pct": 0.16,
    },
    ("purple", "fortified_defense"): {
        "id": "fortified_defense",
        "name": "Fortified Defense",
        "rarity": "purple",
        "obs_archetype_id": "combat_buff",
        "sim_enabled": True,
        "parse_status": "curated",
        "team_shield_bonus_pct": 0.14,
    },
    ("purple", "fully_loaded"): {
        "id": "fully_loaded",
        "name": "Fully Loaded",
        "rarity": "purple",
        "obs_archetype_id": "combat_buff",
        "sim_enabled": True,
        "parse_status": "curated",
        "team_atk_bonus_pct": 0.14,
    },
}

# Dual-variant Orange `<Commander>'s Power` pairs (Alice, Lunox, Ruby):
# When the active commander rolls their own Power card, it transforms into the `(Exclusive to ...)`
# variant (`exclusive_commander_id == cid`); other commanders roll the generic shared variant
# (`exclude_commander_id == cid`) with its distinct non-exclusive effect.
CURATED_EXCLUSIVE_POWER_OVERRIDES: Dict[Tuple[str, str], Dict[str, Any]] = {
    ("orange", "alices_power"): {
        "id": "alices_power",
        "name": "Alice's Power",
        "rarity": "orange",
        "obs_archetype_id": "combat_buff",
        "sim_enabled": True,
        "parse_status": "commander_exclusive",
        "exclusive_commander_id": "alice",
        "exp_gain": 5,
        "team_atk_bonus_pct": 0.14,
        "gold_gain": 6,
    },
    ("orange", "lunoxs_power"): {
        "id": "lunoxs_power",
        "name": "Lunox's Power",
        "rarity": "orange",
        "obs_archetype_id": "economy",
        "sim_enabled": True,
        "parse_status": "commander_exclusive",
        "exclusive_commander_id": "lunox",
        "gold_gain": 10,
        "gold_per_round_bonus": 2,
    },
    ("orange", "rubys_power"): {
        "id": "rubys_power",
        "name": "Ruby's Power",
        "rarity": "orange",
        "obs_archetype_id": "economy",
        "sim_enabled": True,
        "parse_status": "commander_exclusive",
        "exclusive_commander_id": "ruby",
        "gold_gain": 8,
        "gold_per_round_bonus": 2,
    },
    ("orange", "johnsons_power"): {
        "id": "johnsons_power",
        "name": "Johnson's Power",
        "rarity": "orange",
        "obs_archetype_id": "combat_buff",
        "sim_enabled": True,
        "parse_status": "commander_exclusive",
        "exclusive_commander_id": "johnson",
        "team_atk_bonus_pct": 0.12,
        "team_hp_bonus_pct": 0.12,
        "gold_gain": 8,
    },
    ("orange", "karinas_power"): {
        "id": "karinas_power",
        "name": "Karina's Power",
        "rarity": "orange",
        "obs_archetype_id": "combat_buff",
        "sim_enabled": True,
        "parse_status": "commander_exclusive",
        "exclusive_commander_id": "karina",
        "gold_gain": 6,
        "team_aspd_bonus_pct": 0.14,
    },
    ("orange", "diggies_power"): {
        "id": "diggies_power",
        "name": "Diggie's Power",
        "rarity": "orange",
        "obs_archetype_id": "economy",
        "sim_enabled": True,
        "parse_status": "commander_exclusive",
        "exclusive_commander_id": "diggie",
        "gold_gain": 14,
        "free_items": 1,
        "gold_per_round_bonus": 2,
    },
    ("orange", "odettes_power"): {
        "id": "odettes_power",
        "name": "Odette's Power",
        "rarity": "orange",
        "obs_archetype_id": "hero_recruit",
        "sim_enabled": True,
        "parse_status": "commander_exclusive",
        "exclusive_commander_id": "odette",
        "free_heroes_count": 1,
        "free_heroes_cost_tier": 4,
        "exp_gain": 16,
        "team_atk_bonus_pct": 0.08,
    },
}

CURATED_SHARED_POWER_OVERRIDES: Dict[Tuple[str, str], Dict[str, Any]] = {
    ("orange", "alices_power"): {
        "id": "alices_power_shared",
        "name": "Alice's Power",
        "rarity": "orange",
        "obs_archetype_id": "hero_recruit",
        "sim_enabled": True,
        "parse_status": "curated",
        "exclude_commander_id": "alice",
        "mirror_clone_count": 1,
        "free_heroes_count": 1,
        "free_heroes_cost_tier": 4,
        "gold_gain": 4,
    },
    ("orange", "lunoxs_power"): {
        "id": "lunoxs_power_shared",
        "name": "Lunox's Power",
        "rarity": "orange",
        "obs_archetype_id": "synergy",
        "sim_enabled": True,
        "parse_status": "curated",
        "exclude_commander_id": "lunox",
        "gold_gain": 6,
        "free_crystals": 1,
    },
    ("orange", "rubys_power"): {
        "id": "rubys_power_shared",
        "name": "Ruby's Power",
        "rarity": "orange",
        "obs_archetype_id": "equipment",
        "sim_enabled": True,
        "parse_status": "curated",
        "exclude_commander_id": "ruby",
        "free_items": 2,
        "team_lifesteal_bonus_pct": 0.06,
    },
    ("orange", "johnsons_power"): {
        "id": "johnsons_power_shared",
        "name": "Johnson's Power",
        "rarity": "orange",
        "obs_archetype_id": "hero_recruit",
        "sim_enabled": True,
        "parse_status": "curated",
        "exclude_commander_id": "johnson",
        "free_heroes_count": 1,
        "free_heroes_cost_tier": 3,
        "free_crystals": 1,
        "gold_gain": 4,
    },
    ("orange", "karinas_power"): {
        "id": "karinas_power_shared",
        "name": "Karina's Power",
        "rarity": "orange",
        "obs_archetype_id": "equipment",
        "sim_enabled": True,
        "parse_status": "curated",
        "exclude_commander_id": "karina",
        "free_items": 1,
        "team_atk_bonus_pct": 0.10,
        "team_hp_bonus_pct": 0.08,
    },
    ("orange", "diggies_power"): {
        "id": "diggies_power_shared",
        "name": "Diggie's Power",
        "rarity": "orange",
        "obs_archetype_id": "economy",
        "sim_enabled": True,
        "parse_status": "curated",
        "exclude_commander_id": "diggie",
        "gold_gain": 8,
        "gold_per_round_bonus": 2,
        "free_items": 1,
    },
    ("orange", "odettes_power"): {
        "id": "odettes_power_shared",
        "name": "Odette's Power",
        "rarity": "orange",
        "obs_archetype_id": "synergy",
        "sim_enabled": True,
        "parse_status": "curated",
        "exclude_commander_id": "odette",
        "free_crystals": 1,
        "team_atk_bonus_pct": 0.08,
        "team_hp_bonus_pct": 0.08,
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

_PERSISTENT_OR_STRONG_KEYS = (
    "gold_per_round_bonus",
    "temp_gold_per_round",
    "random_gold_choices",
    "max_interest_bonus",
    "free_rerolls_per_round",
    "reroll_cost_discount",
    "instant_free_rerolls",
    "extra_capacity",
    "team_atk_bonus_pct",
    "team_hp_bonus_pct",
    "team_aspd_bonus_pct",
    "team_lifesteal_bonus_pct",
    "team_shield_bonus_pct",
    "free_items",
    "free_crystals",
    "grant_specific_crystal_synergy",
    "free_heroes_count",
    "mirror_clone_count",
    "grant_specific_unit_id",
    "synergy_modifier",
    "hero_modifier",
    "commander_heal",
    "commander_shield_gain",
)


def _slugify(name: str) -> str:
    s = name.strip().lower()
    s = s.replace("'", "").replace("’", "").replace("+", "_plus")
    s = re.sub(r"[^a-z0-9]+", "_", s)
    s = re.sub(r"_+", "_", s).strip("_")
    return s or "card"


def _clamp(val: float, lo: float, hi: float) -> float:
    return round(max(lo, min(hi, float(val))), 4)


def _read_csv_text(csv_path: Path) -> str:
    raw = csv_path.read_bytes()
    for enc in ("utf-8-sig", "utf-8", "cp949", "cp1252", "latin-1"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("latin-1", errors="replace")


def _clean_text_glitches(text: str) -> str:
    s = text.strip()
    # Fix Excel cp1252 mangling of UTF-8 bullet '•' (e.g. '3?€?Gold' or '3â€¢Gold')
    s = s.replace("?€?", "-").replace("â€¢", "-").replace("•", "-")
    return s


def _clean_display_name(raw_name: str) -> str:
    key = raw_name.strip().lower()
    if key in OCR_NAME_REPAIRS:
        return OCR_NAME_REPAIRS[key]
    cleaned = re.sub(r"^[•,\s-]+", "", raw_name.strip())
    cleaned = re.sub(r"[\s,\.]+$", "", cleaned)
    # Strip stray trailing single apostrophe (e.g. "Mage's Blessing'") without touching possessive "Dauntless'"
    if cleaned.endswith("'") and not cleaned.lower().endswith("s'"):
        cleaned = cleaned[:-1].strip()
    if cleaned.lower().startswith("agusion"):
        cleaned = "Gusion" + cleaned[7:]
    if cleaned.lower() in OCR_NAME_REPAIRS:
        return OCR_NAME_REPAIRS[cleaned.lower()]
    return cleaned or raw_name.strip()


def _import_csv_into_db_cards(csv_path: Path, existing_db_cards: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Merge manual user edits from `db/cards_db.csv` into clean UTF-8 records for `db/cards_db.json`."""
    text = _read_csv_text(csv_path)
    reader = csv.DictReader(io.StringIO(text))
    merged: List[Dict[str, Any]] = []
    for idx, row in enumerate(reader):
        prev = existing_db_cards[idx] if idx < len(existing_db_cards) else {}
        rar = (row.get("rarity") or prev.get("rarity") or "blue").strip().lower()
        raw_name = (row.get("card_name") or prev.get("card_name") or "").strip()
        clean_name = _clean_display_name(raw_name)
        eff_text = _clean_text_glitches(row.get("effect_text") or prev.get("effect_text") or "")
        parsed_type = (row.get("parsed_effect_type") or prev.get("parsed_effect_type") or "other").strip().lower()
        src_img = (row.get("source_image") or prev.get("source_image") or "").strip()
        col_raw = row.get("column_index")
        try:
            col_idx = int(col_raw) if col_raw not in (None, "") else int(prev.get("column_index", 0))
        except ValueError:
            col_idx = int(prev.get("column_index", 0))
        raw_ocr = _clean_text_glitches(row.get("raw_ocr") or prev.get("raw_ocr") or "")
        nmc_raw = str(row.get("needs_manual_check", prev.get("needs_manual_check", False))).strip().lower()
        needs_manual = nmc_raw in ("true", "1", "yes")

        merged.append(
            {
                "rarity": rar,
                "card_name": clean_name,
                "effect_text": eff_text,
                "parsed_effect_type": parsed_type,
                "source_image": src_img,
                "column_index": col_idx,
                "raw_ocr": raw_ocr,
                "needs_manual_check": needs_manual,
            }
        )
    return merged


def _build_synergy_name_map(cfg: Dict[str, Any]) -> Dict[str, str]:
    mapping: Dict[str, str] = {}
    for s in cfg.get("synergies", []):
        sid = str(s.get("id", "")).strip()
        sname = str(s.get("name", "")).strip()
        if sid:
            mapping[sid.lower()] = sid
            mapping[sid.lower().replace("_", " ")] = sid
        if sname:
            mapping[sname.lower()] = sid
            mapping[_slugify(sname)] = sid
    return mapping


def _resolve_badge_blessing_synergy(
    clean_name: str,
    text: str,
    syn_name_map: Dict[str, str],
) -> Optional[str]:
    """Resolve the specific synergy ID for Badge/Blessing/named Magic Crystal cards."""
    n_low = clean_name.lower()
    t_low = text.lower()
    # Sort longest key first so "weapon master" matches before shorter substrings
    ordered = sorted(syn_name_map.items(), key=lambda kv: -len(kv[0]))
    for key, sid in ordered:
        if len(key) < 4:
            continue
        if re.search(rf"\b{re.escape(key)}(?:['’]s|['’])?\s+(?:badge|blessing)\b", n_low):
            return sid
        if re.search(rf"\b{re.escape(key)}\s+(?:i\s+)?(?:i)?magic\s+crystal\b", t_low):
            return sid
    return None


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


def _build_commander_name_map(cfg: Dict[str, Any]) -> Dict[str, str]:
    mapping: Dict[str, str] = {}
    for c in cfg.get("commander_archetypes", []):
        cid = str(c.get("id", "")).strip()
        cname = str(c.get("name", "")).strip()
        if cid:
            mapping[cid.lower()] = cid
        if cname:
            mapping[cname.lower()] = cid
            mapping[_slugify(cname)] = cid
    mapping["agusion"] = "gusion"
    mapping["agura"] = "kagura"
    mapping["dyrroth"] = "dyroth"
    mapping["minotaur"] = "minotaour"
    mapping["moskov"] = "moscov"
    return mapping


def _resolve_exclusive_commander(
    raw_name: str,
    text: str,
    cmd_name_map: Dict[str, str],
) -> Tuple[bool, Optional[str]]:
    t_low = text.lower()
    n_low = raw_name.lower()
    is_excl = (
        ("exclusive to" in t_low)
        or ("'s power" in n_low)
        or ("’s power" in n_low)
        or bool(re.search(r"['’]\s+power\b", n_low))
    )
    if not is_excl:
        return False, None

    m_ex = re.search(r"exclusive\s+to\s+(?:commander\s+)?([A-Za-z][A-Za-z0-9 \-]*)", text, flags=re.IGNORECASE)
    if m_ex:
        cand = m_ex.group(1).strip().lower()
        for k, cid in cmd_name_map.items():
            if cand.startswith(k):
                return True, cid
    m_pw = re.search(r"([A-Za-z][A-Za-z0-9 ]+?)['’]s?\s+power", raw_name, flags=re.IGNORECASE)
    if m_pw:
        cand = m_pw.group(1).strip().lower()
        if cand in cmd_name_map:
            return True, cmd_name_map[cand]
        for k, cid in cmd_name_map.items():
            if cand == k or cand.endswith(k):
                return True, cid
    return True, None


def _extract_pct(text: str, patterns: List[str], default: float) -> float:
    for pat in patterns:
        m = re.search(pat, text, flags=re.IGNORECASE)
        if m:
            try:
                return float(m.group(1)) / 100.0
            except ValueError:
                pass
    return default


def _enforce_orange_quality(entry: Dict[str, Any]) -> Dict[str, Any]:
    """Disable degraded Orange cards (<=6G or <=8 EXP without companion persistent/combat effect)."""
    if entry.get("rarity") != "orange" or not entry.get("sim_enabled", True):
        return entry
    has_companion = any(entry.get(k) for k in _PERSISTENT_OR_STRONG_KEYS)
    if has_companion:
        return entry
    g = entry.get("gold_gain")
    xp = entry.get("exp_gain")
    if (g is not None and int(g) <= 6) or (xp is not None and int(xp) <= 8):
        entry["sim_enabled"] = False
        if entry.get("parse_status") == "parsed_verified":
            entry["parse_status"] = "unmodeled"
    return entry


def _parse_db_card(
    rec: Dict[str, Any],
    card_id: str,
    clean_name: str,
    unit_name_map: Dict[str, str],
    cmd_name_map: Dict[str, str],
    syn_name_map: Dict[str, str],
    is_duplicate_power: bool,
    is_ocr_corrupted: bool,
) -> Dict[str, Any]:
    rarity = str(rec.get("rarity", "blue")).strip().lower()
    if rarity not in ("blue", "purple", "orange"):
        rarity = "blue"
    text = str(rec.get("effect_text", "")).strip()
    parsed_type = str(rec.get("parsed_effect_type", "")).strip().lower()
    t_low = text.lower()

    is_cmd_excl, matched_cid = _resolve_exclusive_commander(clean_name, text, cmd_name_map)

    base: Dict[str, Any] = {
        "id": card_id,
        "name": clean_name,
        "rarity": rarity,
        "sim_enabled": True,
        "parse_status": "parsed_verified",
    }

    if is_ocr_corrupted:
        base["obs_archetype_id"] = parsed_type if parsed_type in CANONICAL_ARCHETYPES else "economy"
        base["sim_enabled"] = False
        base["parse_status"] = "ocr_corrupted"
        return base

    if is_cmd_excl:
        base["parse_status"] = "commander_exclusive"
        if matched_cid:
            base["exclusive_commander_id"] = matched_cid
        if is_duplicate_power or not matched_cid:
            base["obs_archetype_id"] = parsed_type if parsed_type in CANONICAL_ARCHETYPES else "economy"
            base["sim_enabled"] = False
            return base

    # 1. Specific 2-Star / 3-Star Hero Augment pattern
    m_aug = re.search(
        r"obtain\s+a\s+([23])-star\s+([A-Za-z][A-Za-z0-9\- ]+?)(?:\s+and|\.|,|$)",
        text,
        flags=re.IGNORECASE,
    )
    if m_aug:
        star_lvl = int(m_aug.group(1))
        hero_raw = m_aug.group(2).strip().lower()
        uid = unit_name_map.get(hero_raw) or unit_name_map.get(_slugify(hero_raw))
        if uid:
            base["obs_archetype_id"] = "hero_recruit"
            base["grant_specific_unit_id"] = uid
            base["grant_specific_unit_star"] = star_lvl
            if star_lvl >= 3:
                base["min_round"] = 7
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
            m_xp = re.search(r"(\d+)\s+(?:commander\s+)?exp", t_low)
            if m_xp:
                base["exp_gain"] = max(4, min(40, int(m_xp.group(1))))
            else:
                base["exp_gain"] = 10 if rarity == "blue" else (18 if rarity == "purple" else 28)
        return _enforce_orange_quality(base)

    # 4. Synergy / Magic Crystal / Badge / Blessing cards (specific synergy crystal vs universal choice crystal)
    spec_syn = _resolve_badge_blessing_synergy(clean_name, text, syn_name_map)
    if spec_syn or (
        "magic crystal" in t_low
        or "badge" in clean_name.lower()
        or ("blessing" in clean_name.lower() and "victory" not in clean_name.lower())
        or "emblem" in t_low
    ):
        base["obs_archetype_id"] = "synergy"
        if spec_syn:
            base["grant_specific_crystal_synergy"] = spec_syn
        else:
            base["free_crystals"] = 1
        if rarity == "orange" and ("blessing" in clean_name.lower() or "equipment chest" in t_low):
            base["free_items"] = 1
        elif "equipment chest" in t_low:
            base["free_items"] = 1
        if rarity == "orange":
            base["gold_gain"] = 6
        elif rarity == "purple":
            base["gold_gain"] = 2
        return base

    # 5. Hero Recruit (generic N-cost heroes)
    m_rec = re.search(r"obtain\s+(\d+)\s+([1-5])-gold\s+hero", t_low)
    if m_rec or (re.search(r"(?:obtain|receive)\s+(?:a\s+)?(?:random\s+)?[1-5]-gold\s+hero", t_low)):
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

    # 6. Equipment / Commander Heal (ONLY when genuinely granting equipment or commander HP)
    obtains_equipment = bool(
        re.search(
            r"(?:obtain|get|gain|receive)\s+(?:a\s+|an\s+|up\s+to\s+)?(?:\d+\s+)?(?:piece\(s\)\s+of\s+)?(?:random\s+)?(?:enhanced\s+)?equipment",
            t_low,
        )
        or "equipment chest" in t_low
        or re.search(
            r"obtain\s+(?:winter\s+crown|haas|spellblade|twinblades|great\s+dragon|golden\s+staff|raging\s+scythe|dominance\s+ice|claude)",
            t_low,
        )
    )
    heals_commander = bool(re.search(r"(?:restore|recover|gain)\s+\d+\s+commander\s+hp|commander\s+restores?\s+\d+\s+hp", t_low))
    if obtains_equipment or heals_commander:
        base["obs_archetype_id"] = "equipment"
        if obtains_equipment:
            m_eq = re.search(r"(\d+)\s+(?:piece|equipment\s+chest|random\s+equipment)", t_low)
            n_items = int(m_eq.group(1)) if m_eq else (2 if rarity == "orange" else 1)
            base["free_items"] = max(1, min(2, n_items))
        if heals_commander:
            m_heal = re.search(r"(\d+)\s+(?:commander\s+)?hp", t_low)
            base["commander_heal"] = max(4, min(25, int(m_heal.group(1)))) if m_heal else 12
        m_g = re.search(r"(?:gain|and)\s+(\d+)\s+gold", t_low)
        if m_g:
            base["gold_gain"] = max(1, min(14, int(m_g.group(1))))
        return base

    # 7. Economy / Gold / Interest / Reroll
    if any(k in t_low for k in ("gold", "interest", "refresh", "reroll")):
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
            m_rf = re.search(r"(\d+)\s+free\s+(?:shop\s+)?refresh", t_low)
            if "each round" in t_low or "per round" in t_low:
                base["free_rerolls_per_round"] = 2 if rarity == "orange" else 1
            elif m_rf:
                base["instant_free_rerolls"] = max(2, min(10, int(m_rf.group(1))))
            elif "cost" in t_low or "discount" in t_low or "reduced" in t_low:
                base["reroll_cost_discount"] = 1
            else:
                base["instant_free_rerolls"] = 4 if rarity == "blue" else (6 if rarity == "purple" else 8)
            added_any = True
        m_temp = re.search(r"(\d+)\s+gold\s+(?:each|per)\s+round\s+for\s+(?:the\s+)?next\s+(\d+)\s+rounds?", t_low)
        if m_temp:
            base["temp_gold_per_round"] = max(1, min(20, int(m_temp.group(1))))
            base["temp_gold_rounds"] = max(1, min(5, int(m_temp.group(2))))
            added_any = True
        elif ("each round" in t_low or "per round" in t_low) and "gold" in t_low:
            base["gold_per_round_bonus"] = 1 if rarity == "blue" else (2 if rarity == "purple" else 3)
            added_any = True
        if not added_any:
            base["sim_enabled"] = False
            base["parse_status"] = "unmodeled"
            return base
        return _enforce_orange_quality(base)

    # 8. Unconditional Team Combat Buffs
    if any(k in t_low for k in ("dmg", "atk", "attack", "hp", "shield", "lifesteal", "attack speed", "atk speed")):
        base["obs_archetype_id"] = "combat_buff"
        rar_scale = {"blue": 0.08, "purple": 0.14, "orange": 0.20}[rarity]
        added = False
        if any(k in t_low for k in ("dmg", "atk", "hybrid attack", "hybrid atk", "physical atk", "magic")):
            v = _extract_pct(
                text,
                [
                    r"(\d+(?:\.\d+)?)%\s*(?:extra\s+)?(?:dmg|damage|hybrid\s+attack|hybrid\s+atk|physical\s+atk|magic\s+atk|atk(?!\s*speed))",
                    r"(?:dmg|damage)\s+increases?\s+by\s+(\d+(?:\.\d+)?)%",
                ],
                rar_scale,
            )
            base["team_atk_bonus_pct"] = _clamp(v, 0.04, 0.28)
            added = True
        if "hp" in t_low and "lifesteal" not in t_low and "lose" not in t_low and "below" not in t_low and "dies" not in t_low:
            v = _extract_pct(text, [r"(\d+(?:\.\d+)?)%\s*(?:max\s+)?hp"], rar_scale)
            base["team_hp_bonus_pct"] = _clamp(v, 0.04, 0.28)
            added = True
        if "atk speed" in t_low or "attack speed" in t_low:
            v = _extract_pct(text, [r"(\d+(?:\.\d+)?)%\s*(?:extra\s+)?(?:atk|attack)\s+speed"], rar_scale)
            base["team_aspd_bonus_pct"] = _clamp(v, 0.05, 0.30)
            added = True
        if "lifesteal" in t_low:
            v = _extract_pct(text, [r"(\d+(?:\.\d+)?)%\s*(?:hybrid\s+)?lifesteal"], rar_scale * 0.75)
            base["team_lifesteal_bonus_pct"] = _clamp(v, 0.04, 0.20)
            added = True
        if "shield" in t_low:
            v = _extract_pct(text, [r"(\d+(?:\.\d+)?)%\s*(?:max\s+hp\s+)?shield"], rar_scale)
            base["team_shield_bonus_pct"] = _clamp(v, 0.05, 0.25)
            added = True
        if added:
            return base

    # 9. Unmodeled exotic mechanic: keep in 212-card catalog with sim_enabled=False
    base["obs_archetype_id"] = parsed_type if parsed_type in CANONICAL_ARCHETYPES else "economy"
    base["sim_enabled"] = False
    base["parse_status"] = "unmodeled"
    return base


def sync_cards_catalog(project_root: Path, from_csv: bool = False) -> Dict[str, Any]:
    cfg_path = project_root / "configs" / "mcgg_config.json"
    db_path = project_root / "db" / "cards_db.json"
    csv_path = project_root / "db" / "cards_db.csv"

    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    db_raw = json.loads(db_path.read_text(encoding="utf-8"))
    db_cards: List[Dict[str, Any]] = db_raw if isinstance(db_raw, list) else db_raw.get("cards", [])

    if from_csv and csv_path.exists():
        db_cards = _import_csv_into_db_cards(csv_path, db_cards)

    # Preserve official Dec 16 patch descriptions inside db/cards_db.json (Purple versions for hero augments)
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

    # Task 2 calibrated hero skill scaling (1-Star left 100% untouched)
    for u in cfg.get("units", []):
        uid = u.get("id")
        if uid == "karina":
            se = u.setdefault("skill_effect", {"kind": "aoe_dmg", "scale": 2.8, "max_targets": 3})
            se["scale_by_star"] = {"2": 3.88, "3": 4.39}
            se["scale_normalization_note"] = "Normalized by 1-star simulator ratio 2.80/4.40 (raw 610%/690%)"
        elif uid == "aldous":
            se = u.setdefault("skill_effect", {"kind": "shield", "scale": 1.3, "shield_pct": 1.0})
            se["shield_basis"] = "atk"
            se["shield_pct"] = 1.0
            se["scale_by_star"] = {"2": 2.125, "3": 2.75}
            se["shield_pct_by_star"] = {"2": 1.40, "3": 1.80}
        elif uid == "rithe":
            se = u.setdefault("skill_effect", {"kind": "single_burst", "scale": 2.8})
            se["scale_by_star"] = {"3": 3.21}
            se["scale_normalization_note"] = "Normalized by 1-star simulator ratio 2.80/3.75 (raw 430%)"

    unit_name_map = _build_unit_name_map(cfg)
    cmd_name_map = _build_commander_name_map(cfg)
    syn_name_map = _build_synergy_name_map(cfg)

    # First pass: count rarities per normalized slug so Purple 3-Star augments keep bare canonical slugs
    rarities_by_slug: Dict[str, set] = {}
    for rec in db_cards:
        cname = _clean_display_name(str(rec.get("card_name", "")))
        sl = _slugify(cname)
        rarities_by_slug.setdefault(sl, set()).add(str(rec.get("rarity", "blue")).lower())

    used_ids: set = set()
    new_catalog: List[Dict[str, Any]] = []

    for rec in db_cards:
        rar = str(rec.get("rarity", "blue")).strip().lower()
        if rar not in ("blue", "purple", "orange"):
            rar = "blue"
        raw_name = str(rec.get("card_name", "card")).strip()
        is_ocr_bad = raw_name.lower() in OCR_CORRUPTED_RAW_LOWERS
        clean_name = raw_name if is_ocr_bad else _clean_display_name(raw_name)
        base_slug = _slugify(clean_name)

        raw_eff_low = str(rec.get("effect_text", "")).lower()
        is_explicit_excl_text = ("exclusive to" in raw_eff_low) or bool(re.search(r"commander\s+[a-z]+\s+only", raw_eff_low))

        override: Optional[Dict[str, Any]] = None
        if is_explicit_excl_text and (rar, base_slug) in CURATED_EXCLUSIVE_POWER_OVERRIDES:
            override = CURATED_EXCLUSIVE_POWER_OVERRIDES[(rar, base_slug)]
        elif (not is_explicit_excl_text) and (rar, base_slug) in CURATED_SHARED_POWER_OVERRIDES:
            override = CURATED_SHARED_POWER_OVERRIDES[(rar, base_slug)]
        else:
            override = CURATED_DB_CARD_OVERRIDES.get((rar, base_slug))

        if override is not None:
            entry = dict(override)
            cid = str(entry["id"])
        else:
            if len(rarities_by_slug.get(base_slug, set())) > 1 and rar != "purple":
                cid = f"{base_slug}_{rar}"
            else:
                cid = base_slug
            is_dup_power = False
            if cid in used_ids:
                is_dup_power = cid.endswith("_power")
                suffix = 2
                while f"{cid}_{suffix}" in used_ids:
                    suffix += 1
                cid = f"{cid}_{suffix}"
            entry = _parse_db_card(
                rec=rec,
                card_id=cid,
                clean_name=clean_name,
                unit_name_map=unit_name_map,
                cmd_name_map=cmd_name_map,
                syn_name_map=syn_name_map,
                is_duplicate_power=is_dup_power,
                is_ocr_corrupted=is_ocr_bad,
            )

        if entry.get("sim_enabled", True) and re.match(r"^[0-9]", str(entry.get("id", ""))):
            entry["sim_enabled"] = False
            entry["parse_status"] = "ocr_corrupted"

        if entry.get("obs_archetype_id") not in CANONICAL_ARCHETYPES:
            entry["obs_archetype_id"] = "economy"

        # Keep db/cards_db.json card_name & parsed_effect_type synchronized with canonical catalog entry (helps cv_adapter.py)
        rec["card_name"] = str(entry["name"])
        rec["parsed_effect_type"] = str(entry["obs_archetype_id"])

        used_ids.add(str(entry["id"]))
        new_catalog.append(entry)

    out_db: Any = db_cards if isinstance(db_raw, list) else {**db_raw, "cards": db_cards}
    db_path.write_text(json.dumps(out_db, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")

    cfg["card_catalog"] = new_catalog
    cfg["card_legacy_aliases"] = dict(LEGACY_CURATED_ALIASES)
    cfg_path.write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")

    by_rarity = Counter(str(c.get("rarity")) for c in new_catalog)
    by_rarity_enabled = Counter(str(c.get("rarity")) for c in new_catalog if c.get("sim_enabled", True))
    by_arch = Counter(str(c.get("obs_archetype_id")) for c in new_catalog)
    by_status = Counter(str(c.get("parse_status")) for c in new_catalog)
    sim_enabled = sum(1 for c in new_catalog if bool(c.get("sim_enabled", True)))
    cmd_gated = sum(1 for c in new_catalog if c.get("sim_enabled", True) and c.get("exclusive_commander_id"))
    syn_scoped = sum(1 for c in new_catalog if c.get("synergy_modifier"))
    hero_augments = sum(1 for c in new_catalog if c.get("grant_specific_unit_id"))

    return {
        "imported_from_csv": bool(from_csv),
        "total_catalog_cards": len(new_catalog),
        "sim_enabled_cards": sim_enabled,
        "commander_gated_enabled_cards": cmd_gated,
        "synergy_scoped_cards": syn_scoped,
        "hero_augment_cards": hero_augments,
        "by_rarity_total": dict(sorted(by_rarity.items())),
        "by_rarity_sim_enabled": dict(sorted(by_rarity_enabled.items())),
        "by_parse_status": dict(sorted(by_status.items())),
        "by_obs_archetype_id": dict(sorted(by_arch.items())),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Sync db/cards_db.csv & db/cards_db.json into configs/mcgg_config.json.")
    parser.add_argument("--project-root", type=str, default=None)
    parser.add_argument("--from-csv", action="store_true", help="Import edited card names/effects from db/cards_db.csv into db/cards_db.json first.")
    args = parser.parse_args()
    root = Path(args.project_root) if args.project_root else Path(__file__).resolve().parent.parent
    summary = sync_cards_catalog(root, from_csv=args.from_csv)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
