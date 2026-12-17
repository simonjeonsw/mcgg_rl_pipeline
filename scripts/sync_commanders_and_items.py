"""Sync the 16 new Commanders from data/Commander/*.png + exclusive items from db/items_db.json
into db/commanders_db.json, db/commanders_db.csv, and configs/mcgg_config.json.

Preserves frozen invariants:
- `legacy_obs_commander_ids` records the original 21 commander IDs so `obs_schema_version == "2.6.3"`
  keeps `obs_n == 1712` strictly unchanged, while `obs_schema_version == "3.0.0"` exposes all 37 commanders.
- All commander mechanics and exclusive items are parameterized cleanly via config.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Dict, List


NEW_COMMANDERS_DB: List[Dict[str, Any]] = [
    {
        "id": "angela",
        "name": "Angela",
        "skills": [
            {
                "title": "Love's Protection",
                "trigger": "Active",
                "description": (
                    "Select an ally to protect. The selected Hero fires Love Energy every 3s, restoring HP equal to "
                    "5% of their Max HP to allies in its path and dealing 100 / 190 / 320 / 540 Magic DMG based on "
                    "the Stage to enemies in its path."
                ),
            },
            {
                "title": "Ripples of Love",
                "trigger": "Passive",
                "description": "Angela protects 1 additional Hero with the highest combat power.",
            },
        ],
        "source_image": "data/Commander/Angela.png",
    },
    {
        "id": "brody",
        "name": "Brody",
        "skills": [
            {
                "title": "Abyssal Call",
                "trigger": "Passive",
                "description": (
                    "Brody creates an Abyss Domain beside the battlefield. Place 2 identical 1-Star Heroes in it "
                    "to gain 1 additional copy of that Hero, allowing an upgrade to 2-Star. Each Hero can activate "
                    "this effect only once. The Domain can be used once every 3 round(s)."
                ),
            },
            {
                "title": "Abyssal Surge",
                "trigger": "Passive",
                "description": "Gain 1 use of the Domain and 4 Gold every 3 round(s).",
            },
        ],
        "source_image": "data/Commander/Brody.png",
    },
    {
        "id": "diggie",
        "name": "Diggie",
        "skills": [
            {
                "title": "Alarm Chest",
                "trigger": "Passive",
                "description": (
                    "Diggie summons an Alarm Chest (1200 HP, 30 Hybrid DEF) on the battlefield. The Chest "
                    "accumulates 15 Time Point(s) per round. Each time the Chest reaches 100 points, it "
                    "automatically opens to grant Rewards (Blue: 1 Synergy Magic Crystal Chest; Purple: 1 Equipment "
                    "Chest + 5 Gold; Gold: 2 Enhanced Equipment Chests) and upgrades to a higher rarity. Max opens: 3."
                ),
            },
            {
                "title": "Time Acceleration",
                "trigger": "Passive",
                "description": (
                    "Round victory grants 10 extra Time Point(s). Round loss permanently increases Alarm Chest's "
                    "Max HP by 300."
                ),
            },
        ],
        "source_image": "data/Commander/Diggie.png",
    },
    {
        "id": "freya",
        "name": "Freya",
        "skills": [
            {
                "title": "Power of Einherjar",
                "trigger": "Active",
                "description": (
                    "Select a Role Synergy (Bruiser, Dauntless, Defender, Weapon Master, Deadeye, Mage, Stargazer, "
                    "Swiftblade) to infuse it with the Power of Einherjar, enhancing Synergy Effects at 2/4/6 count."
                ),
            },
            {
                "title": "Contract of Faith",
                "trigger": "Active",
                "description": (
                    "Claim Rewards at 2 / 4 / 6 count of the enhanced Synergy (2 Heroes of this Synergy with total "
                    "value of 4 / 6 / 8 Gold; once per tier per match)."
                ),
            },
        ],
        "source_image": "data/Commander/Freya.png",
    },
    {
        "id": "johnson",
        "name": "Johnson",
        "skills": [
            {
                "title": "Johnny, Go!",
                "trigger": "Active",
                "description": (
                    "Tap the skill to open an exclusive shop. Choose 1 out of 5 Johnnies (3-Gold) for free. Each "
                    "Johnny has 2 different Synergies randomly selected from Johnson's Synergy Pool (Synergies with "
                    "maximum activation count above 6)."
                ),
            },
            {
                "title": "Transform!",
                "trigger": "Passive",
                "description": (
                    "When battle starts, Johnny charges toward the area with the most enemies, dealing Magic DMG "
                    "equal to 10% of his Max HP to surrounding enemies."
                ),
            },
        ],
        "source_image": "data/Commander/Johnson.png",
    },
    {
        "id": "kalea",
        "name": "Kalea",
        "skills": [
            {
                "title": "Serpent's Favor",
                "trigger": "Passive",
                "description": (
                    "Kalea summons a Treasure Trove beside the battlefield. Starting from Round I-4, tap the Lucky "
                    "Dice each round to randomly gain 1-4 points. If the total exceeds 8 after a roll, points reset "
                    "to 0. Activate the Trove to claim Rewards based on current points (1-2: 6G; 3-4: 8G; 5: 9G; "
                    "6: 12G; 7: 14G; 8: 17G). Max activations per match: 2."
                ),
            },
            {
                "title": "Wave of Fortune",
                "trigger": "Passive",
                "description": "The maximum number of Treasure Trove activations is increased to 3.",
            },
        ],
        "source_image": "data/Commander/Kalea.png",
    },
    {
        "id": "karina",
        "name": "Karina",
        "exclusive_items": ["Shadow Twinblades", "Supreme Blades"],
        "skills": [
            {
                "title": "Shadow Twinblades",
                "trigger": "Passive",
                "description": (
                    "Obtain Shadow Twinblades (+35% Hybrid ATK, +25% Max HP) at the start: When an enemy Hero "
                    "adjacent to the carrier has HP below 18%, Karina executes the target."
                ),
            },
            {
                "title": "Twinblades Evolution",
                "trigger": "Passive",
                "description": "After Karina executes the target, the carrier gains 2% extra DMG, up to 36%.",
            },
        ],
        "source_image": "data/Commander/Karina.png",
    },
    {
        "id": "lukas",
        "name": "Lukas",
        "skills": [
            {
                "title": "Unleash the Beast",
                "trigger": "Passive",
                "description": (
                    "Summon a Sacred Beast to join the battle. Every 3 round(s), you can consume a 1-Star Hero. "
                    "The Sacred Beast gains 12% of that Hero's base Hybrid ATK and EXP equal to that Hero's Gold "
                    "Cost. Upgrades to 2-Star at 4 EXP, and 3-Star at 10 EXP."
                ),
            },
            {
                "title": "Sacred Gift",
                "trigger": "Passive",
                "description": "Placing a Hero into the altar also grants random Gold equal to 2 to 3 times the Hero's Gold-cost.",
            },
        ],
        "source_image": "data/Commander/Lukas.png",
    },
    {
        "id": "luo_yi",
        "name": "Luo Yi",
        "exclusive_items": ["Essence Core"],
        "skills": [
            {
                "title": "Duality Transformation",
                "trigger": "Passive",
                "description": (
                    "Summon a device beside the battlefield. Transforming a Hero creates Essence Core (+10% Hybrid "
                    "ATK, +10% Max HP) inheriting 40% of the Hero's Hybrid ATK and HP plus 40% of their Equipment "
                    "base attributes."
                ),
            },
            {
                "title": "Harmony of Essence",
                "trigger": "Passive",
                "description": (
                    "Based on the Role Synergy of the Hero providing power, Essence Core gains extra Role "
                    "Enhancement Effects (Bruiser +25% Basic ATK, Dauntless 25% Shield, Defender +15 DEF doubled "
                    "20s, Weapon Master +5% Lifesteal/+20% Phys ATK, Deadeye +20% Crit Chance/DMG, Mage +25% Mag "
                    "ATK, Stargazer +6 Mana/s, Swiftblade +30 Pen, Scavenger free hero every 2r, Phasewarper +10% "
                    "DMG + 40% HP warp/35% heal)."
                ),
            },
        ],
        "source_image": "data/Commander/Luo Yi.png",
    },
    {
        "id": "lylia",
        "name": "Lylia",
        "skills": [
            {
                "title": "Go, Tharz!",
                "trigger": "Active",
                "description": (
                    "Can be used after Capacity reaches 8: Tharz devours the Shop and replaces it with Little "
                    "Witch's Shop, where you spend Witch Coins (1G:2, 2G:4, 3G:6, 4G:10, 5G/7G:15) to purchase "
                    "deployed Heroes from the Shared Hero Pool. Gain 7 Witch Coin(s) at the start of each round."
                ),
            },
            {
                "title": "Party Time!",
                "trigger": "Passive",
                "description": (
                    "Gain 15 Witch Coin(s) immediately when the Shop is replaced. After each round win, gain 5 "
                    "extra Witch Coin(s) in the next round."
                ),
            },
        ],
        "source_image": "data/Commander/Lylia.png",
    },
    {
        "id": "miya",
        "name": "Miya",
        "exclusive_items": ["Lunar Longbow"],
        "skills": [
            {
                "title": "Lunar Longbow",
                "trigger": "Active",
                "description": (
                    "Choose an allied Hero for coordinated attacks. After every 6 Basic ATK(s) of the chosen Hero, "
                    "Miya rapidly fires 5 arrow(s) at enemies, each dealing Physical DMG equal to 7% of the target's Max HP."
                ),
            },
            {
                "title": "Moonshade Arrow",
                "trigger": "Passive",
                "description": (
                    "Miya fires additional 3 split arrow(s), each dealing Physical DMG equal to 4% of the enemy's "
                    "Max HP. Additionally, the chosen Hero gains 60% ATK Speed."
                ),
            },
        ],
        "source_image": "data/Commander/Miya.png",
    },
    {
        "id": "odette",
        "name": "Odette",
        "skills": [
            {
                "title": "Blessing",
                "trigger": "Active",
                "description": (
                    "Select 1 of 2 random Faction Synergies (Titan, Echomancer, FAIRY TAIL, SPECTRE, Starbelle, "
                    "Dawnbringer) as the Chosen Synergy. Its Synergy Count increases by 1 and Heroes with that "
                    "Synergy gain HP & Hybrid ATK scaling with count (2: 2%/5% .. 6: 12%/15%)."
                ),
            },
            {
                "title": "Supplication",
                "trigger": "Passive",
                "description": (
                    "When the Chosen Synergy count exceeds 6, HP and Hybrid ATK are greatly increased "
                    "(7: 15%/20%, 8: 25%/35%, 9: 45%/60%)."
                ),
            },
        ],
        "source_image": "data/Commander/Odette.png",
    },
    {
        "id": "popol_and_kupa",
        "name": "Popol and Kupa",
        "skills": [
            {
                "title": "Copy Trap",
                "trigger": "Passive",
                "description": (
                    "During the Preparation Stage, a movable Copy Trap will be generated on your side of the "
                    "battlefield. When an enemy Hero steps into the trap, obtain their 1-Star version, up to 1 time(s) per round."
                ),
            },
            {
                "title": "Hunter's Mark",
                "trigger": "Passive",
                "description": "Gain 1 Gold when copying a Hero. If no Hero is copied by the end of the round, gain 1 Gold.",
            },
        ],
        "source_image": "data/Commander/Popol And kupa.png",
    },
    {
        "id": "vexana",
        "name": "Vexana",
        "skills": [
            {
                "title": "I Want All of Them!",
                "trigger": "Passive",
                "description": (
                    "In each of the first 3 Go Go Box Stages, after all Commanders have made their selections, "
                    "Vexana can choose one additional reward (all options are available)."
                ),
            },
            {
                "title": "Unrestricted",
                "trigger": "Passive",
                "description": "Vexana gains 2 Gold in each Go Go Box Stage.",
            },
        ],
        "source_image": "data/Commander/Vexana.png",
    },
    {
        "id": "yu_zhong",
        "name": "Yu Zhong",
        "skills": [
            {
                "title": "Soul Grip",
                "trigger": "Passive",
                "description": (
                    "Go Go Cards at the start of Round II-3 are upgraded by 1 quality tier. If already at maximum "
                    "quality, receive a random Black Dragon Treasure instead (1: 1 Crystal, 2: 1 Equipment + 5G, "
                    "3: 4 Heroes of top active Synergy, 4: 13G)."
                ),
            },
            {
                "title": "Cursing Touch",
                "trigger": "Passive",
                "description": "The quality upgrade also applies to Go Go Cards at the start of Rounds I-2 and III-3.",
            },
        ],
        "source_image": "data/Commander/Yu Zhong.png",
    },
    {
        "id": "zilong",
        "name": "Zilong",
        "exclusive_items": ["Great Dragon Spear"],
        "skills": [
            {
                "title": "Great Dragon Spear",
                "trigger": "Passive",
                "description": (
                    "Gain Zilong's Great Dragon Spear at start of match, granting the carrier a 20% chance to "
                    "activate 2 extra ATKs every Basic ATK. You can purchase up to 1 trait(s) in the Shop to "
                    "enhance it (Control Immunity 25s & 16% Lifesteal; Gold Bandit 5% chance 1G/Basic ATK; "
                    "Low-HP Shield 50% Max HP below 30% HP with fatal save)."
                ),
            },
            {
                "title": "Dragon's Roar",
                "trigger": "Passive",
                "description": "You can purchase 2 additional trait(s) to enhance the Great Dragon Spear (max 3 traits).",
            },
        ],
        "source_image": "data/Commander/Zilong.png",
    },
]


NEW_COMMANDER_ARCHETYPES: List[Dict[str, Any]] = [
    {
        "id": "angela",
        "name": "Angela",
        "is_active": False,
        "skill_type": "combat_love_protection",
        "pulse_interval_s": 3.0,
        "heal_max_hp_pct": 0.05,
        "protected_count": 2,
        "dmg_by_stage": {"1": 100.0, "2": 190.0, "3": 320.0, "4": 540.0, "5": 540.0},
    },
    {
        "id": "brody",
        "name": "Brody",
        "is_active": True,
        "skill_type": "active_abyss_pair_upgrade",
        "unlock_round": 1,
        "initial_charges": 1,
        "domain_interval_rounds": 3,
        "gold_per_interval": 4,
    },
    {
        "id": "diggie",
        "name": "Diggie",
        "is_active": False,
        "skill_type": "passive_alarm_chest",
        "points_per_round": 15,
        "win_bonus_points": 10,
        "loss_chest_hp_bonus": 300.0,
        "chest_base_hp": 1200.0,
        "chest_def": 30.0,
        "points_threshold": 100,
        "max_opens": 3,
    },
    {
        "id": "freya",
        "name": "Freya",
        "is_active": False,
        "skill_type": "passive_einherjar_synergy",
        "eligible_role_synergies": [
            "bruiser", "dauntless", "defender", "weapon_master",
            "deadeye", "mage", "stargazer", "swiftblade",
        ],
        "tier_bonuses": {
            "bruiser": {"basic_atk_dmg_pct": {"2": 0.05, "4": 0.10, "6": 0.20}},
            "dauntless": {"shield_pct": {"2": 0.05, "4": 0.10, "6": 0.25}},
            "defender": {"bonus_def": {"2": 10.0, "4": 20.0, "6": 30.0}},
            "weapon_master": {"phys_atk_pct": {"2": 0.10, "4": 0.20, "6": 0.30}},
            "deadeye": {"crit_dmg_mult": {"2": 0.15, "4": 0.25, "6": 0.50}},
            "mage": {"mag_atk_pct": {"2": 0.10, "4": 0.20, "6": 0.30}},
            "stargazer": {"mana_per_sec": {"2": 2.0, "4": 4.0, "6": 6.0}},
            "swiftblade": {"pen_flat": {"2": 10.0, "4": 25.0, "6": 50.0}},
        },
        "reward_gold_budget_by_count": {"2": 4, "4": 6, "6": 8},
    },
    {
        "id": "johnson",
        "name": "Johnson",
        "is_active": True,
        "skill_type": "active_johnny_recruit",
        "unlock_round": 3,
        "initial_charges": 1,
        "charge_dmg_max_hp_pct": 0.10,
        "eligible_synergy_min_max_tier": 6,
    },
    {
        "id": "kalea",
        "name": "Kalea",
        "is_active": True,
        "skill_type": "active_treasure_trove",
        "unlock_round": 4,
        "max_activations": 3,
        "dice_min": 1,
        "dice_max": 4,
        "bust_threshold": 8,
        "reward_gold_by_points": {"1": 6, "2": 6, "3": 8, "4": 8, "5": 9, "6": 12, "7": 14, "8": 17},
    },
    {
        "id": "karina",
        "name": "Karina",
        "is_active": False,
        "skill_type": "exclusive_karina_twinblades",
        "grant_exclusive_items": ["item_karina_twinblades"],
        "execute_hp_pct": 0.18,
        "dmg_inc_per_execute": 0.02,
        "max_dmg_inc_pct": 0.36,
    },
    {
        "id": "lukas",
        "name": "Lukas",
        "is_active": True,
        "skill_type": "active_sacred_beast_altar",
        "unlock_round": 1,
        "initial_charges": 1,
        "altar_interval_rounds": 3,
        "atk_inherit_pct": 0.12,
        "star2_exp": 4,
        "star3_exp": 10,
        "gold_mult_min": 2,
        "gold_mult_max": 3,
        "beast_base_hp": 1100.0,
        "beast_base_atk": 110.0,
        "beast_def": 32.0,
    },
    {
        "id": "luo_yi",
        "name": "Luo Yi",
        "is_active": False,
        "skill_type": "exclusive_essence_core",
        "grant_exclusive_items": ["item_essence_core"],
        "inherit_stat_pct": 0.40,
    },
    {
        "id": "lylia",
        "name": "Lylia",
        "is_active": True,
        "skill_type": "active_tharz_witch_shop",
        "unlock_round": 5,
        "min_capacity": 8,
        "initial_coins": 15,
        "coins_per_round": 7,
        "win_bonus_coins": 5,
        "coin_cost_by_gold": {"1": 2, "2": 4, "3": 6, "4": 10, "5": 15, "7": 15},
    },
    {
        "id": "miya",
        "name": "Miya",
        "is_active": False,
        "skill_type": "combat_lunar_longbow",
        "chosen_aspd_bonus_pct": 0.60,
        "attacks_per_volley": 6,
        "main_arrows": 5,
        "main_arrow_max_hp_pct": 0.07,
        "split_arrows": 3,
        "split_arrow_max_hp_pct": 0.04,
    },
    {
        "id": "odette",
        "name": "Odette",
        "is_active": False,
        "skill_type": "passive_odette_blessing",
        "eligible_factions": ["titan", "echomancer", "fairy_tail", "spectre", "starbelle", "dawnbringer"],
        "buff_by_count": {
            "2": {"hp_pct": 0.02, "hybrid_atk_pct": 0.05},
            "3": {"hp_pct": 0.04, "hybrid_atk_pct": 0.06},
            "4": {"hp_pct": 0.08, "hybrid_atk_pct": 0.10},
            "5": {"hp_pct": 0.10, "hybrid_atk_pct": 0.12},
            "6": {"hp_pct": 0.12, "hybrid_atk_pct": 0.15},
            "7": {"hp_pct": 0.15, "hybrid_atk_pct": 0.20},
            "8": {"hp_pct": 0.25, "hybrid_atk_pct": 0.35},
            "9": {"hp_pct": 0.45, "hybrid_atk_pct": 0.60},
        },
    },
    {
        "id": "popol_and_kupa",
        "name": "Popol and Kupa",
        "is_active": False,
        "skill_type": "passive_copy_trap",
        "gold_per_round": 1,
        "allow_on_creep": False,
    },
    {
        "id": "vexana",
        "name": "Vexana",
        "is_active": False,
        "skill_type": "passive_gogo_box_double",
        "bonus_box_picks_stages": 3,
        "gold_per_box_stage": 2,
    },
    {
        "id": "yu_zhong",
        "name": "Yu Zhong",
        "is_active": False,
        "skill_type": "passive_card_tier_upgrade",
        "upgrade_all_card_rounds": True,
        "upgrade_rounds": [2, 7, 14],
    },
    {
        "id": "zilong",
        "name": "Zilong",
        "is_active": True,
        "skill_type": "exclusive_great_dragon_spear",
        "unlock_round": 2,
        "grant_exclusive_items": ["item_great_dragon_spear"],
        "max_traits": 3,
        "trait_gold_cost": 4,
    },
]


NEW_EXCLUSIVE_ITEMS: List[Dict[str, Any]] = [
    {
        "id": "item_karina_twinblades",
        "name": "Supreme Blades (Karina's Twinblades)",
        "obs_archetype_id": "item_hybrid_aspd",
        "source_item_db": ["Shadow Twinblades", "Supreme Blades"],
        "owner_commander_id": "karina",
        "preferred_role": "melee",
        "hybrid_atk_pct": 0.35,
        "hp_pct": 0.25,
        "execute_hp_pct": 0.18,
        "dmg_inc_per_execute": 0.02,
        "max_dmg_inc_pct": 0.36,
        "special_tag": "karina_twinblades",
    },
    {
        "id": "item_great_dragon_spear",
        "name": "Great Dragon Spear",
        "obs_archetype_id": "item_hybrid_aspd",
        "source_item_db": ["Great Dragon Spear", "Enhanced Great Dragon Spear"],
        "owner_commander_id": "zilong",
        "preferred_role": "ranged",
        "hybrid_atk_pct": 0.15,
        "dragon_flurry_chance": 0.20,
        "dragon_flurry_extra_hits": 2,
        "trait_lifesteal_pct": 0.16,
        "trait_gold_bandit_chance": 0.05,
        "trait_low_hp_shield_thresh": 0.30,
        "trait_low_hp_shield_pct": 0.50,
        "special_tag": "great_dragon_spear",
    },
    {
        "id": "item_essence_core",
        "name": "Essence Core",
        "obs_archetype_id": "item_hybrid_aspd",
        "source_item_db": ["Essence Core", "Enhanced Essence Core"],
        "owner_commander_id": "luo_yi",
        "hybrid_atk_pct": 0.25,
        "hp_pct": 0.20,
        "special_tag": "luo_yi_essence_core",
    },
    {
        "id": "item_lunar_longbow",
        "name": "Lunar Longbow",
        "obs_archetype_id": "item_hybrid_aspd",
        "source_item_db": ["Lunar Longbow", "Enhanced Lunar Longbow"],
        "owner_commander_id": "miya",
        "preferred_role": "ranged",
        "aspd_pct": 0.20,
        "kill_ally_heal_pct": 0.20,
        "special_tag": "lunar_longbow",
    },
    {
        "id": "item_chous_sash",
        "name": "Chou's Sash",
        "obs_archetype_id": "item_phys_atk",
        "source_item_db": ["Chou's Sash", "Enhanced Chou's Sash"],
        "owner_commander_id": "chou",
        "hybrid_atk_pct": 0.50,
        "special_tag": "chous_sash",
        "reference_only": True,
    },
    {
        "id": "item_plunderers_claw",
        "name": "Plunderer's Claw",
        "obs_archetype_id": "item_defense",
        "source_item_db": ["Plunderer's Claw", "Enhanced Plunderer's Claw"],
        "owner_commander_id": "franco",
        "preferred_role": "melee",
        "hybrid_atk_pct": 0.20,
        "hp_pct": 0.20,
        "special_tag": "plunderers_claw",
        "reference_only": True,
    },
]


def sync_commanders_and_items(project_root: Path) -> Dict[str, Any]:
    cmd_json_path = project_root / "db" / "commanders_db.json"
    cmd_csv_path = project_root / "db" / "commanders_db.csv"
    cfg_path = project_root / "configs" / "mcgg_config.json"

    # 1. Update db/commanders_db.json
    cmd_db = json.loads(cmd_json_path.read_text(encoding="utf-8"))
    if isinstance(cmd_db, dict) and "commanders" in cmd_db:
        cmd_list = cmd_db["commanders"]
    else:
        cmd_list = cmd_db
    existing_by_id = {str(c["id"]): c for c in cmd_list if isinstance(c, dict) and c.get("id")}
    added_db = 0
    for entry in NEW_COMMANDERS_DB:
        cid = entry["id"]
        if cid not in existing_by_id:
            cmd_list.append(entry)
            existing_by_id[cid] = entry
            added_db += 1
        else:
            existing_by_id[cid].update(entry)

    # Normalize source_image across ALL 37 commander rows (legacy + new) to project-relative POSIX path
    for rec in cmd_list:
        if isinstance(rec, dict) and isinstance(rec.get("source_image"), str) and rec["source_image"].strip():
            raw_img = rec["source_image"].strip().replace("\\", "/")
            idx = raw_img.lower().find("data/commander/")
            if idx >= 0:
                rec["source_image"] = "data/Commander/" + raw_img[idx + len("data/commander/"):]
            elif "/" in raw_img:
                rec["source_image"] = "data/Commander/" + raw_img.rsplit("/", 1)[-1]
            else:
                rec["source_image"] = "data/Commander/" + raw_img

    cmd_json_path.write_text(json.dumps(cmd_db, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # 2. Sync db/commanders_db.csv
    if cmd_csv_path.exists():
        with cmd_csv_path.open("r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            fieldnames = list(reader.fieldnames or ["id", "name", "skills_count", "skills_json", "source_image"])
        with cmd_csv_path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for c in cmd_list:
                row: Dict[str, Any] = {}
                for col in fieldnames:
                    if col == "id":
                        row[col] = c.get("id", "")
                    elif col == "name":
                        row[col] = c.get("name", "")
                    elif col == "skills_count":
                        row[col] = len(c.get("skills", []))
                    elif col == "skills_json":
                        row[col] = json.dumps(c.get("skills", []), ensure_ascii=False)
                    elif col == "source_image":
                        row[col] = c.get("source_image", "")
                    elif col == "skill_1_title":
                        row[col] = c["skills"][0]["title"] if len(c.get("skills", [])) > 0 else ""
                    elif col == "skill_1_trigger":
                        row[col] = c["skills"][0].get("trigger", "") if len(c.get("skills", [])) > 0 else ""
                    elif col == "skill_1_description":
                        row[col] = c["skills"][0].get("description", "") if len(c.get("skills", [])) > 0 else ""
                    elif col == "skill_2_title":
                        row[col] = c["skills"][1]["title"] if len(c.get("skills", [])) > 1 else ""
                    elif col == "skill_2_trigger":
                        row[col] = c["skills"][1].get("trigger", "") if len(c.get("skills", [])) > 1 else ""
                    elif col == "skill_2_description":
                        row[col] = c["skills"][1].get("description", "") if len(c.get("skills", [])) > 1 else ""
                    else:
                        row[col] = c.get(col, "")
                writer.writerow(row)

    # 3. Update configs/mcgg_config.json
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    archs = list(cfg.get("commander_archetypes", []))

    # Record the exact 21 legacy commander IDs for obs_schema_version == "2.6.3" (obs_n == 1712)
    if "legacy_obs_commander_ids" not in cfg:
        cfg["legacy_obs_commander_ids"] = [str(c["id"]) for c in archs[:21]]

    arch_by_id = {str(c["id"]): c for c in archs if isinstance(c, dict) and c.get("id")}
    added_cfg = 0
    for a in NEW_COMMANDER_ARCHETYPES:
        cid = a["id"]
        if cid not in arch_by_id:
            archs.append(a)
            arch_by_id[cid] = a
            added_cfg += 1
        else:
            arch_by_id[cid].update(a)
    cfg["commander_archetypes"] = archs

    # Sync cfg["commanders"] mirror list too
    cfg["commanders"] = [
        {
            "id": str(c["id"]),
            "name": str(c.get("name", c["id"])),
            "skills": c.get("skills", []),
            **({"exclusive_items": c["exclusive_items"]} if c.get("exclusive_items") else {}),
        }
        for c in cmd_list
    ]

    # Add new exclusive items cleanly (idempotent)
    excl_items = list(cfg.get("exclusive_items", []))
    excl_by_id = {str(it["id"]): it for it in excl_items if isinstance(it, dict) and it.get("id")}
    added_items = 0
    for item_def in NEW_EXCLUSIVE_ITEMS:
        iid = item_def["id"]
        if iid not in excl_by_id:
            excl_items.append(item_def)
            excl_by_id[iid] = item_def
            added_items += 1
        else:
            excl_by_id[iid].update(item_def)
    cfg["exclusive_items"] = excl_items

    cfg_path.write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return {
        "total_commanders": len(archs),
        "added_db": added_db,
        "added_cfg": added_cfg,
        "total_exclusive_items": len(excl_items),
        "added_exclusive_items": added_items,
        "legacy_obs_commander_count": len(cfg["legacy_obs_commander_ids"]),
    }


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    print(json.dumps(sync_commanders_and_items(root), indent=2))
