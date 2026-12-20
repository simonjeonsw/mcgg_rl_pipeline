"""Exact-spatial SoA combat kernel with optional Numba acceleration.

Keeps `src.combat_sim._build_actors()` and `_apply_start_of_combat_mechanics()` as the
single source of truth in Python, packs `CombatActor` instances into flat typed
Structure-of-Arrays (SoA) NumPy buffers, and executes the full 60-tick spatial combat
simulation with an identical logic path under both `@njit(cache=True, nogil=True)` (when
`numba` is installed) and pure Python/NumPy (when `numba` is absent).
"""

from __future__ import annotations

import logging
import os
import random
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

_DEFAULT_NUMBA_CACHE_DIR = Path(tempfile.gettempdir()) / "mcgg_numba_cache"
os.environ.setdefault("NUMBA_CACHE_DIR", str(_DEFAULT_NUMBA_CACHE_DIR))
try:
    Path(os.environ["NUMBA_CACHE_DIR"]).mkdir(parents=True, exist_ok=True)
except OSError as _nc_exc:
    logger.debug("Could not pre-create NUMBA_CACHE_DIR=%s: %s", os.environ.get("NUMBA_CACHE_DIR"), _nc_exc)

try:
    from numba import njit  # type: ignore

    HAS_NUMBA = True
except ImportError:  # pragma: no cover
    njit = None  # type: ignore
    HAS_NUMBA = False

_LOGGED_NUMBA_FALLBACK = False

# Skill kind integer codes (shared between Python packer and @njit kernel)
SKILL_SINGLE_BURST = 0
SKILL_AOE_DMG = 1
SKILL_SHIELD = 2
SKILL_HEAL = 3
SKILL_ATK_BUFF = 4
SKILL_CC_BURST = 5

_SKILL_KIND_MAP: Dict[str, int] = {
    "single_burst": SKILL_SINGLE_BURST,
    "aoe_dmg": SKILL_AOE_DMG,
    "shield": SKILL_SHIELD,
    "heal": SKILL_HEAL,
    "atk_buff": SKILL_ATK_BUFF,
    "cc_burst": SKILL_CC_BURST,
}

# Scaling stat codes
SCALE_PHYS = 0
SCALE_MAG = 1
SCALE_HYBRID = 2

# Shield basis codes
SHIELD_BASIS_MAX_HP = 0
SHIELD_BASIS_PHYS = 1
SHIELD_BASIS_MAG = 2

# Mechanics telemetry bitmask (returned as int64 from @njit kernel with zero Python overhead)
_MECH_BITS = (
    ("battle_acceleration", 1 << 0),
    ("cast_resource_economy", 1 << 1),
    ("cmd_kagura_umbrella", 1 << 2),
    ("cmd_ruby_revive", 1 << 3),
    ("cmd_ruby_scythe", 1 << 4),
    ("crit", 1 << 5),
    ("double_hit", 1 << 6),
    ("early_def_mult", 1 << 7),
    ("item_anti_heal", 1 << 8),
    ("item_armor_shred", 1 << 9),
    ("item_max_hp_burn", 1 << 10),
    ("item_revive_once", 1 << 11),
    ("kill_stack_buff", 1 << 12),
    ("low_hp_warp", 1 << 13),
    ("mana_per_sec", 1 << 14),
    ("mark_skill_amp", 1 << 15),
    ("mecha_aoe_execute", 1 << 16),
    ("mecha_atk_debuff", 1 << 17),
    ("mecha_bonus_skill_dmg", 1 << 18),
    ("mecha_death_immunity", 1 << 19),
    ("mecha_followup", 1 << 20),
    ("pen_flat", 1 << 21),
    ("skill_debuff_aspd", 1 << 22),
)


def resolve_spatial_combat_backend(requested: str = "auto", warn_fallback: bool = False) -> str:
    """Resolve effective spatial combat backend (`'numba'` or `'python'`).

    When `requested == 'numba'` and `numba` is not installed, falls back cleanly to `'python'`.
    """
    global _LOGGED_NUMBA_FALLBACK
    req = str(requested or "auto").strip().lower()
    if req == "python":
        return "python"
    if req == "numba":
        if HAS_NUMBA:
            return "numba"
        if warn_fallback and not _LOGGED_NUMBA_FALLBACK:
            logger.warning(
                "spatial_combat.backend='numba' requested, but 'numba' is not installed; "
                "falling back to 'python' SoA kernel."
            )
            _LOGGED_NUMBA_FALLBACK = True
        return "python"
    # "auto"
    if HAS_NUMBA:
        return "numba"
    if warn_fallback and not _LOGGED_NUMBA_FALLBACK:
        logger.info(
            "spatial_combat.backend='auto': 'numba' not installed; using 'python' SoA kernel."
        )
        _LOGGED_NUMBA_FALLBACK = True
    return "python"


def pack_actors_soa(
    actors: List[Any],
    max_actors: int = 32,
    skill_mult_default: float = 1.65,
) -> Dict[str, np.ndarray]:
    """Pack a list of `CombatActor` objects into fixed-size Structure-of-Arrays buffers."""
    n = min(len(actors), max_actors)
    m = max(max_actors, n)

    soa: Dict[str, np.ndarray] = {
        "count": np.array([n], dtype=np.int32),
        # Core identity / spatial
        "team": np.zeros(m, dtype=np.int8),
        "star": np.zeros(m, dtype=np.int8),
        "row": np.zeros(m, dtype=np.int32),
        "col": np.zeros(m, dtype=np.int32),
        "last_row": np.full(m, -1, dtype=np.int32),
        "last_col": np.full(m, -1, dtype=np.int32),
        "alive": np.zeros(m, dtype=np.int8),
        "is_summon": np.zeros(m, dtype=np.int8),
        # Core stats
        "hp": np.zeros(m, dtype=np.float64),
        "max_hp": np.ones(m, dtype=np.float64),
        "shield_hp": np.zeros(m, dtype=np.float64),
        "atk": np.zeros(m, dtype=np.float64),
        "physical_atk": np.zeros(m, dtype=np.float64),
        "magic_atk": np.zeros(m, dtype=np.float64),
        "defense": np.zeros(m, dtype=np.float64),
        "aspd": np.full(m, 0.75, dtype=np.float64),
        "arange": np.ones(m, dtype=np.int32),
        "mana": np.zeros(m, dtype=np.float64),
        "mana_cap": np.full(m, 100.0, dtype=np.float64),
        "mana_per_sec": np.zeros(m, dtype=np.float64),
        "mana_per_atk_bonus": np.zeros(m, dtype=np.float64),
        "lifesteal_pct": np.zeros(m, dtype=np.float64),
        # Status / timers / targeting
        "stun_ticks_left": np.zeros(m, dtype=np.int32),
        "invuln_ticks_left": np.zeros(m, dtype=np.int32),
        "cc_immune": np.zeros(m, dtype=np.int8),
        "attack_accum": np.zeros(m, dtype=np.float64),
        "attacks_made": np.zeros(m, dtype=np.int32),
        "locked_target_idx": np.full(m, -1, dtype=np.int32),
        # Combat modifiers
        "crit_chance": np.zeros(m, dtype=np.float64),
        "crit_dmg_mult": np.zeros(m, dtype=np.float64),
        "pen_flat": np.zeros(m, dtype=np.float64),
        "basic_atk_dmg_pct": np.zeros(m, dtype=np.float64),
        "basic_scaling_is_magic": np.zeros(m, dtype=np.int8),
        "double_hit_chance": np.zeros(m, dtype=np.float64),
        "dmg_inc_pct": np.zeros(m, dtype=np.float64),
        "dmg_red_pct": np.zeros(m, dtype=np.float64),
        "early_def_bonus": np.zeros(m, dtype=np.float64),
        "early_def_seconds": np.zeros(m, dtype=np.float64),
        # Skill parameters
        "skill_kind": np.zeros(m, dtype=np.int32),
        "skill_scale": np.full(m, skill_mult_default, dtype=np.float64),
        "skill_scaling_stat": np.zeros(m, dtype=np.int8),
        "skill_dmg_is_true": np.zeros(m, dtype=np.int8),
        "skill_aoe_ratio": np.full(m, 0.75, dtype=np.float64),
        "skill_max_targets": np.full(m, 3, dtype=np.int32),
        "skill_has_shield": np.zeros(m, dtype=np.int8),
        "skill_shield_flat": np.zeros(m, dtype=np.float64),
        "skill_shield_pct": np.zeros(m, dtype=np.float64),
        "skill_shield_basis": np.zeros(m, dtype=np.int8),
        "skill_heal_pct": np.full(m, 0.18, dtype=np.float64),
        "skill_aspd_boost": np.full(m, 0.25, dtype=np.float64),
        "skill_stun_ticks": np.full(m, 2, dtype=np.int32),
        "skill_self_aspd_boost": np.zeros(m, dtype=np.float64),
        "skill_self_lifesteal_boost": np.zeros(m, dtype=np.float64),
        "skill_invuln_ticks": np.zeros(m, dtype=np.int32),
        "skill_debuff_aspd_pct": np.zeros(m, dtype=np.float64),
        "skill_debuff_aspd_ticks": np.full(m, 6, dtype=np.int32),
        "skill_exec_lost_hp_pct": np.zeros(m, dtype=np.float64),
        # Regen & item passives
        "hp_regen_per_sec": np.zeros(m, dtype=np.float64),
        "low_hp_regen_pct_per_s": np.zeros(m, dtype=np.float64),
        "low_hp_regen_ticks_left": np.zeros(m, dtype=np.int32),
        "low_hp_regen_used": np.zeros(m, dtype=np.int8),
        "item_anti_heal_pct": np.zeros(m, dtype=np.float64),
        "item_anti_heal_ticks": np.zeros(m, dtype=np.int32),
        "item_armor_shred_pct": np.zeros(m, dtype=np.float64),
        "item_armor_shred_ticks": np.zeros(m, dtype=np.int32),
        "item_max_hp_burn_pct": np.zeros(m, dtype=np.float64),
        "item_revive_hp_pct": np.zeros(m, dtype=np.float64),
        "item_revived": np.zeros(m, dtype=np.int8),
        "anti_heal_debuff_pct": np.zeros(m, dtype=np.float64),
        "anti_heal_ticks_left": np.zeros(m, dtype=np.int32),
        "armor_shred_debuff_pct": np.zeros(m, dtype=np.float64),
        "armor_shred_ticks_left": np.zeros(m, dtype=np.int32),
        "aspd_debuff_pct": np.zeros(m, dtype=np.float64),
        "aspd_debuff_ticks_left": np.zeros(m, dtype=np.int32),
        # Economy / summon / special mechanics
        "cast_resource_per_cast": np.zeros(m, dtype=np.int32),
        "summon_death_aoe_dmg": np.zeros(m, dtype=np.float64),
        "umbrella_hp_thresh": np.zeros(m, dtype=np.float64),
        "umbrella_shield_pct": np.zeros(m, dtype=np.float64),
        "umbrella_used": np.zeros(m, dtype=np.int8),
        "has_ruby_cloak": np.zeros(m, dtype=np.int8),
        "ruby_cloak_heal_pct": np.zeros(m, dtype=np.float64),
        "ruby_cloak_revive_pct": np.zeros(m, dtype=np.float64),
        "ruby_cloak_revived": np.zeros(m, dtype=np.int8),
        "has_ruby_scythe": np.zeros(m, dtype=np.int8),
        "ruby_scythe_interval_s": np.full(m, 2.0, dtype=np.float64),
        "ruby_scythe_scale": np.full(m, 1.9, dtype=np.float64),
        "ruby_scythe_revive_atk_pct": np.full(m, 0.45, dtype=np.float64),
        "ruby_scythe_timer": np.zeros(m, dtype=np.float64),
        "ruby_marked_by_team": np.full(m, -1, dtype=np.int8),
        "has_karina_twinblades": np.zeros(m, dtype=np.int8),
        "karina_true_dmg_pct": np.zeros(m, dtype=np.float64),
        "has_lunar_longbow": np.zeros(m, dtype=np.int8),
        "lunar_longbow_volley_pct": np.zeros(m, dtype=np.float64),
        "has_low_hp_warp": np.zeros(m, dtype=np.int8),
        "low_hp_warp_hp_thresh": np.full(m, 0.30, dtype=np.float64),
        "low_hp_warp_heal_pct": np.full(m, 0.30, dtype=np.float64),
        "low_hp_warp_dmg_inc_pct": np.zeros(m, dtype=np.float64),
        "warped_once": np.zeros(m, dtype=np.int8),
        "has_kill_stack": np.zeros(m, dtype=np.int8),
        "kill_stack_shield_pct": np.zeros(m, dtype=np.float64),
        "kill_stack_atk_pct": np.zeros(m, dtype=np.float64),
        "has_mark_amp": np.zeros(m, dtype=np.int8),
        "mark_amp_max_marks": np.full(m, 2, dtype=np.int32),
        "mark_amp_dmg_inc_pct": np.full(m, 0.2, dtype=np.float64),
        "marks_on_self": np.zeros(m, dtype=np.int32),
        "mecha_atk_debuff_pct": np.zeros(m, dtype=np.float64),
        "debuffed_by_mecha": np.zeros(m, dtype=np.int8),
        "mecha_death_immunity_once": np.zeros(m, dtype=np.int8),
        "mecha_death_immunity_ticks": np.full(m, 3, dtype=np.int32),
        "death_immunity_used": np.zeros(m, dtype=np.int8),
        "mecha_followup_dmg_pct": np.zeros(m, dtype=np.float64),
        "mecha_aoe_execute_once": np.zeros(m, dtype=np.int8),
        "mecha_execute_hp_threshold": np.full(m, 0.20, dtype=np.float64),
        "mecha_aoe_execute_scale": np.full(m, 1.20, dtype=np.float64),
        "aoe_execute_used": np.zeros(m, dtype=np.int8),
        "mecha_bonus_skill_dmg_pct": np.zeros(m, dtype=np.float64),
    }

    for i in range(n):
        a = actors[i]
        raw_team = getattr(a, "team", 0)
        team_val = 0 if (raw_team == 0 or raw_team == "player") else 1
        soa["team"][i] = team_val
        star_val = int(getattr(a, "star", 1))
        soa["star"][i] = star_val
        soa["row"][i] = int(getattr(a, "row", 0))
        soa["col"][i] = int(getattr(a, "col", 0))
        lp = getattr(a, "last_pos", None)
        if lp is not None:
            soa["last_row"][i] = int(lp[0])
            soa["last_col"][i] = int(lp[1])
        hp_val = float(getattr(a, "hp", 1.0))
        soa["hp"][i] = hp_val
        soa["max_hp"][i] = max(1.0, float(getattr(a, "max_hp", 1.0)))
        soa["shield_hp"][i] = float(getattr(a, "shield_hp", getattr(a, "shield", 0.0)))
        atk_val = float(getattr(a, "atk", 0.0))
        phys_atk = float(getattr(a, "physical_atk", getattr(a, "phys_atk", atk_val)))
        mag_atk = float(getattr(a, "magic_atk", getattr(a, "mag_atk", atk_val)))
        soa["atk"][i] = atk_val
        soa["physical_atk"][i] = phys_atk
        soa["magic_atk"][i] = mag_atk
        soa["defense"][i] = float(getattr(a, "defense", getattr(a, "def_val", 0.0)))
        soa["aspd"][i] = float(getattr(a, "aspd", 0.75))
        soa["arange"][i] = int(getattr(a, "arange", getattr(a, "atk_range", 1)))
        soa["mana"][i] = float(getattr(a, "mana", 0.0))
        soa["mana_cap"][i] = float(getattr(a, "mana_cap", getattr(a, "mana_max", 100.0)))
        soa["mana_per_sec"][i] = float(getattr(a, "mana_per_sec", 0.0))
        soa["mana_per_atk_bonus"][i] = float(getattr(a, "mana_per_atk_bonus", 0.0))
        soa["lifesteal_pct"][i] = float(getattr(a, "lifesteal_pct", 0.0))
        soa["stun_ticks_left"][i] = int(getattr(a, "stun_ticks_left", 0))
        soa["invuln_ticks_left"][i] = int(getattr(a, "invuln_ticks_left", 0))
        soa["cc_immune"][i] = 1 if getattr(a, "cc_immune", False) else 0
        soa["attack_accum"][i] = float(getattr(a, "attack_accum", 0.0))
        soa["attacks_made"][i] = int(getattr(a, "attacks_made", 0))
        soa["locked_target_idx"][i] = int(getattr(a, "locked_target_idx", -1))
        soa["alive"][i] = 1 if hp_val > 0.0 else 0
        soa["is_summon"][i] = 1 if getattr(a, "is_summon", False) else 0

        soa["crit_chance"][i] = float(getattr(a, "crit_chance", 0.0))
        soa["crit_dmg_mult"][i] = float(getattr(a, "crit_dmg_mult", 0.0))
        soa["pen_flat"][i] = float(getattr(a, "pen_flat", 0.0))
        soa["basic_atk_dmg_pct"][i] = float(getattr(a, "basic_atk_dmg_pct", 0.0))
        soa["double_hit_chance"][i] = float(getattr(a, "double_hit_chance", 0.0))
        soa["dmg_inc_pct"][i] = float(getattr(a, "dmg_inc_pct", 0.0))
        soa["dmg_red_pct"][i] = float(getattr(a, "dmg_red_pct", 0.0))
        soa["early_def_bonus"][i] = float(getattr(a, "early_def_bonus", 0.0))
        soa["early_def_seconds"][i] = float(getattr(a, "early_def_seconds", 0.0))

        eff = getattr(a, "skill_effect", None) or {}
        soa["basic_scaling_is_magic"][i] = (
            1 if str(eff.get("basic_atk_scaling", "")).lower() == "magic_atk" else 0
        )
        ekind = str(eff.get("kind", "single_burst"))
        soa["skill_kind"][i] = _SKILL_KIND_MAP.get(ekind, SKILL_SINGLE_BURST)

        scale_by_star = eff.get("scale_by_star")
        if isinstance(scale_by_star, dict) and str(star_val) in scale_by_star:
            escale = float(scale_by_star[str(star_val)])
        else:
            escale = float(eff.get("scale", skill_mult_default))
        if getattr(a, "has_great_dragon_spear", False) and float(getattr(a, "spear_skill_dmg_pct", 0.0)) > 0.0:
            escale *= 1.0 + float(getattr(a, "spear_skill_dmg_pct", 0.0))
        soa["skill_scale"][i] = escale

        scaling_stat = str(eff.get("scaling_stat", "physical_atk")).strip().lower()
        if scaling_stat == "magic_atk":
            soa["skill_scaling_stat"][i] = SCALE_MAG
        elif scaling_stat == "hybrid_atk":
            soa["skill_scaling_stat"][i] = SCALE_HYBRID
        else:
            soa["skill_scaling_stat"][i] = SCALE_PHYS
        soa["skill_dmg_is_true"][i] = (
            1 if str(eff.get("damage_type", "physical")).strip().lower() == "true" else 0
        )
        soa["skill_aoe_ratio"][i] = float(eff.get("aoe_ratio", 0.75))
        soa["skill_max_targets"][i] = max(1, int(eff.get("max_targets", 3)))

        has_sh = (
            ekind == "shield"
            or "shield_pct" in eff
            or "shield_pct_by_star" in eff
            or "shield_flat" in eff
            or "shield_flat_by_star" in eff
        )
        soa["skill_has_shield"][i] = 1 if has_sh else 0
        sh_flat_by_star = eff.get("shield_flat_by_star")
        if isinstance(sh_flat_by_star, dict) and str(star_val) in sh_flat_by_star:
            soa["skill_shield_flat"][i] = float(sh_flat_by_star[str(star_val)])
        elif "shield_flat" in eff:
            soa["skill_shield_flat"][i] = float(eff["shield_flat"])
        sh_pct_by_star = eff.get("shield_pct_by_star")
        if isinstance(sh_pct_by_star, dict) and str(star_val) in sh_pct_by_star:
            soa["skill_shield_pct"][i] = float(sh_pct_by_star[str(star_val)])
        elif "shield_pct" in eff or ekind == "shield":
            soa["skill_shield_pct"][i] = float(eff.get("shield_pct", 0.22))
        else:
            soa["skill_shield_pct"][i] = 0.0
        sh_basis = str(eff.get("shield_basis", "max_hp")).strip().lower()
        if sh_basis in ("atk", "physical_atk"):
            soa["skill_shield_basis"][i] = SHIELD_BASIS_PHYS
        elif sh_basis == "magic_atk":
            soa["skill_shield_basis"][i] = SHIELD_BASIS_MAG
        else:
            soa["skill_shield_basis"][i] = SHIELD_BASIS_MAX_HP

        soa["skill_heal_pct"][i] = float(eff.get("heal_pct", 0.18))
        soa["skill_aspd_boost"][i] = float(eff.get("aspd_boost", 0.25))
        soa["skill_stun_ticks"][i] = int(eff.get("stun_ticks", 2))
        soa["skill_self_aspd_boost"][i] = float(eff.get("self_aspd_boost", 0.0))
        soa["skill_self_lifesteal_boost"][i] = float(eff.get("self_lifesteal_boost", 0.0))
        soa["skill_invuln_ticks"][i] = int(eff.get("invuln_ticks", 0))
        soa["skill_debuff_aspd_pct"][i] = float(eff.get("debuff_aspd_pct", 0.0))
        soa["skill_debuff_aspd_ticks"][i] = int(eff.get("debuff_aspd_ticks", eff.get("debuff_ticks", 6)))
        soa["skill_exec_lost_hp_pct"][i] = float(eff.get("execute_lost_hp_pct", 0.0))

        soa["hp_regen_per_sec"][i] = float(getattr(a, "hp_regen_per_sec", 0.0))
        soa["low_hp_regen_pct_per_s"][i] = float(getattr(a, "low_hp_regen_pct_per_s", 0.0))
        soa["low_hp_regen_ticks_left"][i] = int(getattr(a, "low_hp_regen_ticks_left", 0))
        soa["low_hp_regen_used"][i] = 1 if getattr(a, "low_hp_regen_used", False) else 0
        soa["item_anti_heal_pct"][i] = float(getattr(a, "item_anti_heal_pct", 0.0))
        soa["item_anti_heal_ticks"][i] = int(getattr(a, "item_anti_heal_ticks", 0))
        soa["item_armor_shred_pct"][i] = float(getattr(a, "item_armor_shred_pct", 0.0))
        soa["item_armor_shred_ticks"][i] = int(getattr(a, "item_armor_shred_ticks", 0))
        soa["item_max_hp_burn_pct"][i] = float(getattr(a, "item_max_hp_burn_pct", 0.0))
        soa["item_revive_hp_pct"][i] = float(getattr(a, "item_revive_hp_pct", 0.0))
        soa["item_revived"][i] = 1 if getattr(a, "item_revived", False) else 0
        soa["anti_heal_debuff_pct"][i] = float(getattr(a, "anti_heal_debuff_pct", 0.0))
        soa["anti_heal_ticks_left"][i] = int(getattr(a, "anti_heal_ticks_left", 0))
        soa["armor_shred_debuff_pct"][i] = float(getattr(a, "armor_shred_debuff_pct", 0.0))
        soa["armor_shred_ticks_left"][i] = int(getattr(a, "armor_shred_ticks_left", 0))
        soa["aspd_debuff_pct"][i] = float(getattr(a, "aspd_debuff_pct", 0.0))
        soa["aspd_debuff_ticks_left"][i] = int(getattr(a, "aspd_debuff_ticks_left", 0))

        soa["cast_resource_per_cast"][i] = int(getattr(a, "cast_resource_per_cast", 0))
        soa["summon_death_aoe_dmg"][i] = float(getattr(a, "summon_death_aoe_dmg", 0.0))
        soa["umbrella_hp_thresh"][i] = float(getattr(a, "umbrella_hp_thresh", 0.0))
        soa["umbrella_shield_pct"][i] = float(getattr(a, "umbrella_shield_pct", 0.0))
        soa["umbrella_used"][i] = 1 if getattr(a, "umbrella_used", False) else 0
        soa["has_ruby_cloak"][i] = 1 if getattr(a, "has_ruby_cloak", False) else 0
        soa["ruby_cloak_heal_pct"][i] = float(getattr(a, "ruby_cloak_heal_pct", 0.0))
        soa["ruby_cloak_revive_pct"][i] = float(getattr(a, "ruby_cloak_revive_pct", 0.0))
        soa["ruby_cloak_revived"][i] = 1 if getattr(a, "ruby_cloak_revived", False) else 0
        soa["has_ruby_scythe"][i] = 1 if getattr(a, "has_ruby_scythe", False) else 0
        soa["ruby_scythe_interval_s"][i] = float(getattr(a, "ruby_scythe_interval_s", 2.0))
        soa["ruby_scythe_scale"][i] = float(getattr(a, "ruby_scythe_scale", 1.9))
        soa["ruby_scythe_revive_atk_pct"][i] = float(getattr(a, "ruby_scythe_revive_atk_pct", 0.45))
        soa["ruby_scythe_timer"][i] = float(getattr(a, "ruby_scythe_timer", 0.0))
        soa["ruby_marked_by_team"][i] = int(getattr(a, "ruby_marked_by_team", -1))
        soa["has_karina_twinblades"][i] = 1 if getattr(a, "has_karina_twinblades", False) else 0
        soa["karina_true_dmg_pct"][i] = float(getattr(a, "karina_true_dmg_pct", 0.0))
        soa["has_lunar_longbow"][i] = 1 if getattr(a, "has_lunar_longbow", False) else 0
        soa["lunar_longbow_volley_pct"][i] = float(getattr(a, "lunar_longbow_volley_pct", 0.0))

        lw_cfg = getattr(a, "low_hp_warp_cfg", None)
        if isinstance(lw_cfg, dict):
            soa["has_low_hp_warp"][i] = 1
            soa["low_hp_warp_hp_thresh"][i] = float(lw_cfg.get("hp_threshold", 0.30))
            soa["low_hp_warp_heal_pct"][i] = float(lw_cfg.get("heal_pct", 0.30))
            soa["low_hp_warp_dmg_inc_pct"][i] = float(lw_cfg.get("dmg_inc_pct", 0.0))
        soa["warped_once"][i] = 1 if getattr(a, "warped_once", False) else 0

        ks_cfg = getattr(a, "kill_stack_cfg", None)
        if isinstance(ks_cfg, dict):
            soa["has_kill_stack"][i] = 1
            soa["kill_stack_shield_pct"][i] = float(ks_cfg.get("shield_pct", 0.0))
            soa["kill_stack_atk_pct"][i] = float(ks_cfg.get("atk_pct", 0.0))

        ma_cfg = getattr(a, "mark_amp_cfg", None)
        if isinstance(ma_cfg, dict):
            soa["has_mark_amp"][i] = 1
            soa["mark_amp_max_marks"][i] = max(1, int(ma_cfg.get("max_marks", 2)))
            soa["mark_amp_dmg_inc_pct"][i] = float(ma_cfg.get("dmg_inc_pct", 0.2))
        soa["marks_on_self"][i] = int(getattr(a, "marks_on_self", 0))

        mt = getattr(a, "mecha_traits", None) or {}
        soa["mecha_atk_debuff_pct"][i] = float(mt.get("attacker_atk_debuff_pct", 0.0))
        soa["debuffed_by_mecha"][i] = 1 if getattr(a, "debuffed_by_mecha", False) else 0
        soa["mecha_death_immunity_once"][i] = 1 if mt.get("death_immunity_once") else 0
        soa["mecha_death_immunity_ticks"][i] = max(1, int(mt.get("death_immunity_ticks", 3)))
        soa["death_immunity_used"][i] = 1 if getattr(a, "death_immunity_used", False) else 0
        soa["mecha_followup_dmg_pct"][i] = float(mt.get("followup_dmg_pct", 0.0))
        soa["mecha_aoe_execute_once"][i] = 1 if mt.get("aoe_execute_once") else 0
        soa["mecha_execute_hp_threshold"][i] = float(mt.get("execute_hp_threshold", 0.20))
        soa["mecha_aoe_execute_scale"][i] = float(mt.get("aoe_execute_scale", 1.20))
        soa["aoe_execute_used"][i] = 1 if getattr(a, "aoe_execute_used", False) else 0
        soa["mecha_bonus_skill_dmg_pct"][i] = float(mt.get("bonus_skill_dmg_pct", 0.0))

    return soa


def _run_spatial_ticks_core_impl(
    count: int,
    team: np.ndarray,
    star: np.ndarray,
    row: np.ndarray,
    col: np.ndarray,
    last_row: np.ndarray,
    last_col: np.ndarray,
    alive: np.ndarray,
    is_summon: np.ndarray,
    hp: np.ndarray,
    max_hp: np.ndarray,
    shield_hp: np.ndarray,
    atk: np.ndarray,
    physical_atk: np.ndarray,
    magic_atk: np.ndarray,
    defense: np.ndarray,
    aspd: np.ndarray,
    arange: np.ndarray,
    mana: np.ndarray,
    mana_cap: np.ndarray,
    mana_per_sec: np.ndarray,
    mana_per_atk_bonus: np.ndarray,
    lifesteal_pct: np.ndarray,
    stun_ticks_left: np.ndarray,
    invuln_ticks_left: np.ndarray,
    cc_immune: np.ndarray,
    attack_accum: np.ndarray,
    attacks_made: np.ndarray,
    locked_target_idx: np.ndarray,
    crit_chance: np.ndarray,
    crit_dmg_mult: np.ndarray,
    pen_flat: np.ndarray,
    basic_atk_dmg_pct: np.ndarray,
    basic_scaling_is_magic: np.ndarray,
    double_hit_chance: np.ndarray,
    dmg_inc_pct: np.ndarray,
    dmg_red_pct: np.ndarray,
    early_def_bonus: np.ndarray,
    early_def_seconds: np.ndarray,
    skill_kind: np.ndarray,
    skill_scale: np.ndarray,
    skill_scaling_stat: np.ndarray,
    skill_dmg_is_true: np.ndarray,
    skill_aoe_ratio: np.ndarray,
    skill_max_targets: np.ndarray,
    skill_has_shield: np.ndarray,
    skill_shield_flat: np.ndarray,
    skill_shield_pct: np.ndarray,
    skill_shield_basis: np.ndarray,
    skill_heal_pct: np.ndarray,
    skill_aspd_boost: np.ndarray,
    skill_stun_ticks: np.ndarray,
    skill_self_aspd_boost: np.ndarray,
    skill_self_lifesteal_boost: np.ndarray,
    skill_invuln_ticks: np.ndarray,
    skill_debuff_aspd_pct: np.ndarray,
    skill_debuff_aspd_ticks: np.ndarray,
    skill_exec_lost_hp_pct: np.ndarray,
    hp_regen_per_sec: np.ndarray,
    low_hp_regen_pct_per_s: np.ndarray,
    low_hp_regen_ticks_left: np.ndarray,
    low_hp_regen_used: np.ndarray,
    item_anti_heal_pct: np.ndarray,
    item_anti_heal_ticks: np.ndarray,
    item_armor_shred_pct: np.ndarray,
    item_armor_shred_ticks: np.ndarray,
    item_max_hp_burn_pct: np.ndarray,
    item_revive_hp_pct: np.ndarray,
    item_revived: np.ndarray,
    anti_heal_debuff_pct: np.ndarray,
    anti_heal_ticks_left: np.ndarray,
    armor_shred_debuff_pct: np.ndarray,
    armor_shred_ticks_left: np.ndarray,
    aspd_debuff_pct: np.ndarray,
    aspd_debuff_ticks_left: np.ndarray,
    cast_resource_per_cast: np.ndarray,
    summon_death_aoe_dmg: np.ndarray,
    umbrella_hp_thresh: np.ndarray,
    umbrella_shield_pct: np.ndarray,
    umbrella_used: np.ndarray,
    has_ruby_cloak: np.ndarray,
    ruby_cloak_heal_pct: np.ndarray,
    ruby_cloak_revive_pct: np.ndarray,
    ruby_cloak_revived: np.ndarray,
    has_ruby_scythe: np.ndarray,
    ruby_scythe_interval_s: np.ndarray,
    ruby_scythe_scale: np.ndarray,
    ruby_scythe_revive_atk_pct: np.ndarray,
    ruby_scythe_timer: np.ndarray,
    ruby_marked_by_team: np.ndarray,
    has_karina_twinblades: np.ndarray,
    karina_true_dmg_pct: np.ndarray,
    has_lunar_longbow: np.ndarray,
    lunar_longbow_volley_pct: np.ndarray,
    has_low_hp_warp: np.ndarray,
    low_hp_warp_hp_thresh: np.ndarray,
    low_hp_warp_heal_pct: np.ndarray,
    low_hp_warp_dmg_inc_pct: np.ndarray,
    warped_once: np.ndarray,
    has_kill_stack: np.ndarray,
    kill_stack_shield_pct: np.ndarray,
    kill_stack_atk_pct: np.ndarray,
    has_mark_amp: np.ndarray,
    mark_amp_max_marks: np.ndarray,
    mark_amp_dmg_inc_pct: np.ndarray,
    marks_on_self: np.ndarray,
    mecha_atk_debuff_pct: np.ndarray,
    debuffed_by_mecha: np.ndarray,
    mecha_death_immunity_once: np.ndarray,
    mecha_death_immunity_ticks: np.ndarray,
    death_immunity_used: np.ndarray,
    mecha_followup_dmg_pct: np.ndarray,
    mecha_aoe_execute_once: np.ndarray,
    mecha_execute_hp_threshold: np.ndarray,
    mecha_aoe_execute_scale: np.ndarray,
    aoe_execute_used: np.ndarray,
    mecha_bonus_skill_dmg_pct: np.ndarray,
    max_ticks: int,
    dt: float,
    max_attacks_per_tick: int,
    mana_per_atk: float,
    mana_per_hit_taken: float,
    def_const: float,
    total_rows: int,
    cols: int,
    base_dmg: int,
    rng_seed: np.uint64,
    turn_orders: np.ndarray,
    use_external_turn_orders: int,
    rand_buf: np.ndarray,
    use_external_rand: int,
) -> Tuple[int, int, int, int, int, int, int, int, int, int, float, float, int, int]:
    """Execute full spatial combat ticks on packed SoA arrays.

    Returns:
        (winner, player_damage, opponent_damage, p_survivors, e_survivors,
         ticks_elapsed, p_total_attacks, e_total_attacks, p_kills, e_kills,
         p_cmd_dmg, e_cmd_dmg, p_cast_res_packed)
    """
    n = count
    # Occupancy grid: total_rows x cols (0 = free, 1 = occupied)
    occ = np.zeros((total_rows, cols), dtype=np.int8)
    for i in range(n):
        if hp[i] > 0.0 and alive[i] != 0:
            rr = row[i]
            cc = col[i]
            if 0 <= rr < total_rows and 0 <= cc < cols:
                occ[rr, cc] = 1

    # Team counters
    p_cast_res = 0
    e_cast_res = 0
    p_kills = 0
    e_kills = 0
    p_cmd_dmg = 0.0
    e_cmd_dmg = 0.0
    mech_flags = 0

    # Simple xorshift64 PRNG state for standalone fast mode
    rng_state = rng_seed if rng_seed != np.uint64(0) else np.uint64(0x9E3779B97F4A7C15)
    rand_idx = 0
    rand_len = rand_buf.shape[0]

    # Scratch arrays (Numba-friendly fixed buffers)
    order = np.zeros(n, dtype=np.int32)
    aoe_sel = np.zeros(n, dtype=np.int32)
    aoe_dist = np.zeros(n, dtype=np.int32)
    dmg_stack_att = np.zeros(64, dtype=np.int32)
    dmg_stack_def = np.zeros(64, dtype=np.int32)
    dmg_stack_raw = np.zeros(64, dtype=np.float64)
    dmg_stack_af = np.zeros(64, dtype=np.int8)
    dmg_stack_dt = np.zeros(64, dtype=np.int8)  # 0=phys/mag, 1=true

    ticks_done = 0
    in_overtime = False

    for tick in range(max_ticks):
        elapsed_s = tick * dt
        p_alive_cnt = 0
        e_alive_cnt = 0
        for i in range(n):
            if hp[i] > 0.0:
                alive[i] = 1
                if team[i] == 0:
                    p_alive_cnt += 1
                else:
                    e_alive_cnt += 1
            else:
                alive[i] = 0
        ticks_done = tick + 1
        if p_alive_cnt == 0 or e_alive_cnt == 0:
            break
        in_overtime = elapsed_s >= 20.0
        if in_overtime:
            mech_flags |= (1 << 0)
            for i in range(n):
                if hp[i] > 0.0:
                    nv = aspd[i] * (1.0 + 0.12 * dt)
                    aspd[i] = 5.0 if nv > 5.0 else nv
                    dmg_inc_pct[i] += 0.15 * dt

        # Determine turn order for this tick
        if use_external_turn_orders != 0:
            for k in range(n):
                order[k] = turn_orders[tick, k]
        else:
            for k in range(n):
                order[k] = k
            # Fisher-Yates shuffle matching rng.shuffle
            for k in range(n - 1, 0, -1):
                rng_state ^= rng_state << np.uint64(13)
                rng_state ^= rng_state >> np.uint64(7)
                rng_state ^= rng_state << np.uint64(17)
                j = int(rng_state % np.uint64(k + 1))
                tmp = order[k]
                order[k] = order[j]
                order[j] = tmp

        for ok in range(n):
            ai = order[ok]
            if hp[ai] <= 0.0:
                continue

            # Tick debuffs
            if anti_heal_ticks_left[ai] > 0:
                anti_heal_ticks_left[ai] -= 1
                if anti_heal_ticks_left[ai] == 0:
                    anti_heal_debuff_pct[ai] = 0.0
            if armor_shred_ticks_left[ai] > 0:
                armor_shred_ticks_left[ai] -= 1
                if armor_shred_ticks_left[ai] == 0:
                    armor_shred_debuff_pct[ai] = 0.0
            if aspd_debuff_ticks_left[ai] > 0:
                aspd_debuff_ticks_left[ai] -= 1
                if aspd_debuff_ticks_left[ai] == 0:
                    aspd_debuff_pct[ai] = 0.0

            # Passive HP regen
            if hp_regen_per_sec[ai] > 0.0 and hp[ai] > 0.0:
                eff_h = hp_regen_per_sec[ai] * dt * (0.50 if in_overtime else 1.0)
                if anti_heal_ticks_left[ai] > 0 and anti_heal_debuff_pct[ai] > 0.0:
                    mult_h = 1.0 - anti_heal_debuff_pct[ai]
                    if mult_h < 0.0:
                        mult_h = 0.0
                    eff_h *= mult_h
                nh = hp[ai] + eff_h
                hp[ai] = max_hp[ai] if nh > max_hp[ai] else nh

            # Low-HP regen
            if low_hp_regen_pct_per_s[ai] > 0.0 and low_hp_regen_ticks_left[ai] > 0:
                denom = max_hp[ai] if max_hp[ai] > 1.0 else 1.0
                if low_hp_regen_used[ai] != 0 or (hp[ai] / denom) <= 0.50:
                    low_hp_regen_used[ai] = 1
                    eff_h = max_hp[ai] * low_hp_regen_pct_per_s[ai] * dt * (0.50 if in_overtime else 1.0)
                    if anti_heal_ticks_left[ai] > 0 and anti_heal_debuff_pct[ai] > 0.0:
                        mult_h = 1.0 - anti_heal_debuff_pct[ai]
                        if mult_h < 0.0:
                            mult_h = 0.0
                        eff_h *= mult_h
                    nh = hp[ai] + eff_h
                    hp[ai] = max_hp[ai] if nh > max_hp[ai] else nh
                    low_hp_regen_ticks_left[ai] -= 1

            if invuln_ticks_left[ai] > 0:
                invuln_ticks_left[ai] -= 1

            if mana_per_sec[ai] > 0.0:
                mech_flags |= (1 << 14)
                nm = mana[ai] + mana_per_sec[ai] * dt
                mana[ai] = mana_cap[ai] if nm > mana_cap[ai] else nm

            # Ruby Scythe periodic proc
            if has_ruby_scythe[ai] != 0:
                ruby_scythe_timer[ai] -= dt
                if ruby_scythe_timer[ai] <= 0.0:
                    ruby_scythe_timer[ai] += ruby_scythe_interval_s[ai]
                    sc_tgt = -1
                    first_opp = -1
                    for j in range(n):
                        if team[j] != team[ai] and hp[j] > 0.0:
                            if first_opp == -1:
                                first_opp = j
                            if ruby_marked_by_team[j] == team[ai]:
                                sc_tgt = j
                                break
                    if sc_tgt == -1:
                        sc_tgt = first_opp
                    if sc_tgt != -1:
                        mech_flags |= (1 << 4)
                        sp = 1
                        dmg_stack_att[0] = ai
                        dmg_stack_def[0] = sc_tgt
                        dmg_stack_raw[0] = atk[ai] * ruby_scythe_scale[ai]
                        dmg_stack_af[0] = 0
                        dmg_stack_dt[0] = 0
                        while sp > 0:
                            sp -= 1
                            sa = dmg_stack_att[sp]
                            sd = dmg_stack_def[sp]
                            sraw = dmg_stack_raw[sp]
                            sdt = dmg_stack_dt[sp]
                            if hp[sd] <= 0.0 or invuln_ticks_left[sd] > 0:
                                continue
                            if item_anti_heal_pct[sa] > 0.0:
                                mech_flags |= (1 << 8)
                                if item_anti_heal_pct[sa] > anti_heal_debuff_pct[sd]:
                                    anti_heal_debuff_pct[sd] = item_anti_heal_pct[sa]
                                if item_anti_heal_ticks[sa] > anti_heal_ticks_left[sd]:
                                    anti_heal_ticks_left[sd] = item_anti_heal_ticks[sa]
                            if item_armor_shred_pct[sa] > 0.0:
                                mech_flags |= (1 << 9)
                                if item_armor_shred_pct[sa] > armor_shred_debuff_pct[sd]:
                                    armor_shred_debuff_pct[sd] = item_armor_shred_pct[sa]
                                if item_armor_shred_ticks[sa] > armor_shred_ticks_left[sd]:
                                    armor_shred_ticks_left[sd] = item_armor_shred_ticks[sa]
                            eff_def = defense[sd]
                            if early_def_bonus[sd] > 0.0 and elapsed_s <= early_def_seconds[sd]:
                                mech_flags |= (1 << 7)
                                eff_def += early_def_bonus[sd]
                            if armor_shred_ticks_left[sd] > 0 and armor_shred_debuff_pct[sd] > 0.0:
                                mech_flags |= (1 << 9)
                                eff_def = eff_def * (1.0 - armor_shred_debuff_pct[sd])
                                if eff_def < 0.0:
                                    eff_def = 0.0
                            if pen_flat[sa] > 0.0:
                                mech_flags |= (1 << 21)
                                eff_def -= pen_flat[sa]
                                if eff_def < 0.0:
                                    eff_def = 0.0
                            tot_raw = sraw
                            if item_max_hp_burn_pct[sa] > 0.0:
                                mech_flags |= (1 << 10)
                                tot_raw += max_hp[sd] * item_max_hp_burn_pct[sa]
                            scaled_raw = tot_raw * (1.0 + dmg_inc_pct[sa])
                            if sdt == 1:
                                dmg = scaled_raw
                            else:
                                red_m = 1.0 - dmg_red_pct[sd]
                                if red_m < 0.15:
                                    red_m = 0.15
                                dmg = scaled_raw * red_m * (def_const / (def_const + eff_def))
                            dealt = dmg
                            if shield_hp[sd] > 0.0:
                                abs_v = shield_hp[sd] if shield_hp[sd] < dmg else dmg
                                shield_hp[sd] -= abs_v
                                dmg -= abs_v
                            hp[sd] -= dmg
                            nm_d = mana[sd] + mana_per_hit_taken
                            mana[sd] = mana_cap[sd] if nm_d > mana_cap[sd] else nm_d
                            if lifesteal_pct[sa] > 0.0 and dealt > 0.0 and hp[sa] > 0.0:
                                eff_h = dealt * lifesteal_pct[sa] * (0.50 if in_overtime else 1.0)
                                if anti_heal_ticks_left[sa] > 0 and anti_heal_debuff_pct[sa] > 0.0:
                                    mh = 1.0 - anti_heal_debuff_pct[sa]
                                    if mh < 0.0:
                                        mh = 0.0
                                    eff_h *= mh
                                nh_a = hp[sa] + eff_h
                                hp[sa] = max_hp[sa] if nh_a > max_hp[sa] else nh_a
                            if hp[sd] <= 0.0:
                                if 0 <= row[sd] < total_rows and 0 <= col[sd] < cols:
                                    occ[row[sd], col[sd]] = 0
                                alive[sd] = 0
                                if team[sa] == 0:
                                    p_kills += 1
                                else:
                                    e_kills += 1

            # Stun / CC immunity check
            if stun_ticks_left[ai] > 0:
                if cc_immune[ai] != 0:
                    stun_ticks_left[ai] = 0
                else:
                    stun_ticks_left[ai] -= 1
                    continue

            # Check if any enemies remain alive
            any_enemy = False
            for j in range(n):
                if team[j] != team[ai] and hp[j] > 0.0:
                    any_enemy = True
                    break
            if not any_enemy:
                break

            # Target lock
            tgt = -1
            prev_t = locked_target_idx[ai]
            if 0 <= prev_t < n:
                if (
                    team[prev_t] != team[ai]
                    and hp[prev_t] > 0.0
                    and invuln_ticks_left[prev_t] <= 0
                ):
                    dr = row[prev_t] - row[ai]
                    dc = col[prev_t] - col[ai]
                    cheb = abs(dr) if abs(dr) >= abs(dc) else abs(dc)
                    if cheb <= arange[ai]:
                        tgt = prev_t
            if tgt == -1:
                best_manh = 1000000
                best_hp = 1e30
                for j in range(n):
                    if team[j] != team[ai] and hp[j] > 0.0:
                        manh = abs(row[j] - row[ai]) + abs(col[j] - col[ai])
                        if manh < best_manh or (manh == best_manh and hp[j] < best_hp):
                            best_manh = manh
                            best_hp = hp[j]
                            tgt = j
                locked_target_idx[ai] = tgt

            if tgt == -1:
                break

            cur_dr = abs(row[tgt] - row[ai])
            cur_dc = abs(col[tgt] - col[ai])
            cur_cheb = cur_dr if cur_dr >= cur_dc else cur_dc
            cur_manh = cur_dr + cur_dc

            if cur_cheb > arange[ai]:
                # Exact _pick_step_tile logic (strictly_closer then sidestep)
                best_c_cheb = cur_cheb
                best_c_manh = cur_manh
                found_c = False
                best_cr = -1
                best_cc = -1

                best_s_pen = 2
                best_s_cheb = cur_cheb + 1
                best_s_manh = 1000000
                found_s = False
                best_sr = -1
                best_sc = -1

                for dr in (-1, 0, 1):
                    for dc in (-1, 0, 1):
                        if dr == 0 and dc == 0:
                            continue
                        nr = row[ai] + dr
                        nc = col[ai] + dc
                        if 0 <= nr < total_rows and 0 <= nc < cols and occ[nr, nc] == 0:
                            c_dr = abs(row[tgt] - nr)
                            c_dc = abs(col[tgt] - nc)
                            cand_cheb = c_dr if c_dr >= c_dc else c_dc
                            cand_manh = c_dr + c_dc
                            if (cand_cheb < cur_cheb) or (cand_cheb == cur_cheb and cand_manh < cur_manh):
                                if (not found_c) or (cand_cheb < best_c_cheb) or (
                                    cand_cheb == best_c_cheb and cand_manh < best_c_manh
                                ):
                                    found_c = True
                                    best_c_cheb = cand_cheb
                                    best_c_manh = cand_manh
                                    best_cr = nr
                                    best_cc = nc
                            elif cand_cheb <= cur_cheb:
                                pen = 1 if (nr == last_row[ai] and nc == last_col[ai]) else 0
                                if (not found_s) or (pen < best_s_pen) or (
                                    pen == best_s_pen and cand_cheb < best_s_cheb
                                ) or (
                                    pen == best_s_pen and cand_cheb == best_s_cheb and cand_manh < best_s_manh
                                ):
                                    found_s = True
                                    best_s_pen = pen
                                    best_s_cheb = cand_cheb
                                    best_s_manh = cand_manh
                                    best_sr = nr
                                    best_sc = nc

                if found_c:
                    last_row[ai] = row[ai]
                    last_col[ai] = col[ai]
                    occ[row[ai], col[ai]] = 0
                    row[ai] = best_cr
                    col[ai] = best_cc
                    occ[best_cr, best_cc] = 1
                elif found_s:
                    last_row[ai] = row[ai]
                    last_col[ai] = col[ai]
                    occ[row[ai], col[ai]] = 0
                    row[ai] = best_sr
                    col[ai] = best_sc
                    occ[best_sr, best_sc] = 1
                continue

            # Continuous sub-tick attack accumulator
            eff_aspd = aspd[ai] * (1.0 - aspd_debuff_pct[ai])
            if eff_aspd < 0.2:
                eff_aspd = 0.2
            attack_accum[ai] += eff_aspd * dt
            attacks_done = 0

            while attack_accum[ai] >= 1.0 and attacks_done < max_attacks_per_tick:
                if hp[ai] <= 0.0 or stun_ticks_left[ai] > 0:
                    break
                t_dr = abs(row[tgt] - row[ai])
                t_dc = abs(col[tgt] - col[ai])
                t_cheb = t_dr if t_dr >= t_dc else t_dc
                if hp[tgt] <= 0.0 or t_cheb > arange[ai]:
                    # Re-acquire closest alive enemy within range
                    new_tgt = -1
                    best_manh = 1000000
                    best_hp = 1e30
                    for j in range(n):
                        if team[j] != team[ai] and hp[j] > 0.0:
                            j_dr = abs(row[j] - row[ai])
                            j_dc = abs(col[j] - col[ai])
                            j_cheb = j_dr if j_dr >= j_dc else j_dc
                            if j_cheb <= arange[ai]:
                                j_manh = j_dr + j_dc
                                if j_manh < best_manh or (j_manh == best_manh and hp[j] < best_hp):
                                    best_manh = j_manh
                                    best_hp = hp[j]
                                    new_tgt = j
                    if new_tgt == -1:
                        break
                    tgt = new_tgt
                    locked_target_idx[ai] = tgt

                attack_accum[ai] -= 1.0
                attacks_done += 1
                attacks_made[ai] += 1
                mana[ai] += mana_per_atk + mana_per_atk_bonus[ai]

                # Damage work-queue reset
                sp = 0

                if mana[ai] >= mana_cap[ai]:
                    mana[ai] = 0.0
                    if cast_resource_per_cast[ai] > 0:
                        mech_flags |= (1 << 1)
                        if team[ai] == 0:
                            p_cast_res += cast_resource_per_cast[ai]
                        else:
                            e_cast_res += cast_resource_per_cast[ai]

                    ekind = skill_kind[ai]
                    escale = skill_scale[ai]
                    if skill_scaling_stat[ai] == SCALE_MAG:
                        s_base_atk = magic_atk[ai]
                    elif skill_scaling_stat[ai] == SCALE_HYBRID:
                        s_base_atk = physical_atk[ai] if physical_atk[ai] >= magic_atk[ai] else magic_atk[ai]
                    else:
                        s_base_atk = physical_atk[ai]

                    s_dt = 1 if skill_dmg_is_true[ai] != 0 else 0

                    if has_mark_amp[ai] != 0 and marks_on_self[tgt] > 0:
                        mech_flags |= (1 << 15)
                        mm = mark_amp_max_marks[ai]
                        m_use = marks_on_self[tgt] if marks_on_self[tgt] < mm else mm
                        escale *= 1.0 + (m_use / mm) * mark_amp_dmg_inc_pct[ai]

                    if mecha_bonus_skill_dmg_pct[ai] > 0.0:
                        mech_flags |= (1 << 18)
                        escale *= 1.0 + mecha_bonus_skill_dmg_pct[ai]

                    if skill_self_aspd_boost[ai] > 0.0:
                        nv = aspd[ai] * (1.0 + skill_self_aspd_boost[ai])
                        aspd[ai] = 5.0 if nv > 5.0 else nv
                    if skill_self_lifesteal_boost[ai] > 0.0:
                        nl = lifesteal_pct[ai] + skill_self_lifesteal_boost[ai]
                        lifesteal_pct[ai] = 0.85 if nl > 0.85 else nl
                    if skill_invuln_ticks[ai] > 0:
                        if skill_invuln_ticks[ai] > invuln_ticks_left[ai]:
                            invuln_ticks_left[ai] = skill_invuln_ticks[ai]
                    if skill_debuff_aspd_pct[ai] > 0.0:
                        mech_flags |= (1 << 22)
                        d_pct = skill_debuff_aspd_pct[ai]
                        if d_pct > aspd_debuff_pct[tgt]:
                            aspd_debuff_pct[tgt] = 0.65 if d_pct > 0.65 else d_pct
                        if skill_debuff_aspd_ticks[ai] > aspd_debuff_ticks_left[tgt]:
                            aspd_debuff_ticks_left[tgt] = skill_debuff_aspd_ticks[ai]

                    if skill_has_shield[ai] != 0:
                        if skill_shield_flat[ai] > 0.0:
                            shield_hp[ai] += skill_shield_flat[ai]
                        if skill_shield_pct[ai] > 0.0:
                            if skill_shield_basis[ai] == SHIELD_BASIS_PHYS:
                                b_val = physical_atk[ai]
                            elif skill_shield_basis[ai] == SHIELD_BASIS_MAG:
                                b_val = magic_atk[ai]
                            else:
                                b_val = max_hp[ai]
                            shield_hp[ai] += b_val * skill_shield_pct[ai]

                    if ekind == SKILL_HEAL:
                        eff_h = max_hp[ai] * skill_heal_pct[ai] * (0.50 if in_overtime else 1.0)
                        if anti_heal_ticks_left[ai] > 0 and anti_heal_debuff_pct[ai] > 0.0:
                            mh = 1.0 - anti_heal_debuff_pct[ai]
                            if mh < 0.0:
                                mh = 0.0
                            eff_h *= mh
                        nh_s = hp[ai] + eff_h
                        hp[ai] = max_hp[ai] if nh_s > max_hp[ai] else nh_s
                    elif ekind == SKILL_ATK_BUFF:
                        nv = aspd[ai] * (1.0 + skill_aspd_boost[ai])
                        aspd[ai] = 5.0 if nv > 5.0 else nv
                    elif ekind == SKILL_CC_BURST:
                        if skill_stun_ticks[ai] > stun_ticks_left[tgt]:
                            stun_ticks_left[tgt] = skill_stun_ticks[ai]

                    if escale <= 0.0:
                        continue

                    exec_lp = skill_exec_lost_hp_pct[ai]
                    if ekind == SKILL_AOE_DMG:
                        # Gather alive enemies sorted by Manhattan distance
                        aoe_cnt = 0
                        for j in range(n):
                            if team[j] != team[ai] and hp[j] > 0.0:
                                aoe_sel[aoe_cnt] = j
                                aoe_dist[aoe_cnt] = abs(row[j] - row[ai]) + abs(col[j] - col[ai])
                                aoe_cnt += 1
                        # Insertion sort (small N, stable)
                        for p in range(1, aoe_cnt):
                            ki = aoe_sel[p]
                            kd = aoe_dist[p]
                            q = p - 1
                            while q >= 0 and aoe_dist[q] > kd:
                                aoe_sel[q + 1] = aoe_sel[q]
                                aoe_dist[q + 1] = aoe_dist[q]
                                q -= 1
                            aoe_sel[q + 1] = ki
                            aoe_dist[q + 1] = kd
                        lim = skill_max_targets[ai] if skill_max_targets[ai] < aoe_cnt else aoe_cnt
                        # Push in reverse so first target executes first
                        for p in range(lim - 1, -1, -1):
                            et = aoe_sel[p]
                            raw_s = s_base_atk * escale * skill_aoe_ratio[ai]
                            if exec_lp > 0.0:
                                lost = max_hp[et] - hp[et]
                                if lost > 0.0:
                                    raw_s += lost * exec_lp
                            dmg_stack_att[sp] = ai
                            dmg_stack_def[sp] = et
                            dmg_stack_raw[sp] = raw_s
                            dmg_stack_af[sp] = 1
                            dmg_stack_dt[sp] = s_dt
                            sp += 1
                    else:
                        raw_single = s_base_atk * escale
                        if exec_lp > 0.0:
                            lost = max_hp[tgt] - hp[tgt]
                            if lost > 0.0:
                                raw_single += lost * exec_lp
                        dmg_stack_att[sp] = ai
                        dmg_stack_def[sp] = tgt
                        dmg_stack_raw[sp] = raw_single
                        dmg_stack_af[sp] = 1
                        dmg_stack_dt[sp] = s_dt
                        sp += 1
                else:
                    # Basic attack
                    if has_ruby_cloak[ai] != 0:
                        for j in range(n):
                            if team[j] != team[ai] and ruby_marked_by_team[j] == team[ai]:
                                ruby_marked_by_team[j] = -1
                        ruby_marked_by_team[tgt] = team[ai]
                    if has_mark_amp[ai] != 0:
                        mm = mark_amp_max_marks[ai]
                        if marks_on_self[tgt] + 1 < mm:
                            marks_on_self[tgt] += 1
                        else:
                            marks_on_self[tgt] = mm

                    # Roll basic damage
                    b_stat = magic_atk[ai] if basic_scaling_is_magic[ai] != 0 else physical_atk[ai]
                    b_dmg = b_stat * (1.0 + basic_atk_dmg_pct[ai])
                    if crit_chance[ai] > 0.0:
                        if use_external_rand != 0 and rand_idx < rand_len:
                            rval = rand_buf[rand_idx]
                            rand_idx += 1
                        else:
                            rng_state ^= rng_state << np.uint64(13)
                            rng_state ^= rng_state >> np.uint64(7)
                            rng_state ^= rng_state << np.uint64(17)
                            rval = float(rng_state & np.uint64(0xFFFFFFFF)) / 4294967296.0
                        if rval < crit_chance[ai]:
                            b_dmg *= 1.5 + crit_dmg_mult[ai]
                            mech_flags |= (1 << 5)

                    dmg_stack_att[sp] = ai
                    dmg_stack_def[sp] = tgt
                    dmg_stack_raw[sp] = b_dmg
                    dmg_stack_af[sp] = 1
                    dmg_stack_dt[sp] = 0
                    sp += 1

                # Process damage work-queue (iterative, @njit safe)
                while sp > 0:
                    sp -= 1
                    sa = dmg_stack_att[sp]
                    sd = dmg_stack_def[sp]
                    sraw = dmg_stack_raw[sp]
                    saf = dmg_stack_af[sp]
                    sdt = dmg_stack_dt[sp]
                    if hp[sd] <= 0.0 or invuln_ticks_left[sd] > 0:
                        continue

                    if item_anti_heal_pct[sa] > 0.0:
                        mech_flags |= (1 << 8)
                        if item_anti_heal_pct[sa] > anti_heal_debuff_pct[sd]:
                            anti_heal_debuff_pct[sd] = item_anti_heal_pct[sa]
                        if item_anti_heal_ticks[sa] > anti_heal_ticks_left[sd]:
                            anti_heal_ticks_left[sd] = item_anti_heal_ticks[sa]
                    if item_armor_shred_pct[sa] > 0.0:
                        mech_flags |= (1 << 9)
                        if item_armor_shred_pct[sa] > armor_shred_debuff_pct[sd]:
                            armor_shred_debuff_pct[sd] = item_armor_shred_pct[sa]
                        if item_armor_shred_ticks[sa] > armor_shred_ticks_left[sd]:
                            armor_shred_ticks_left[sd] = item_armor_shred_ticks[sa]

                    eff_def = defense[sd]
                    if early_def_bonus[sd] > 0.0 and elapsed_s <= early_def_seconds[sd]:
                        mech_flags |= (1 << 7)
                        eff_def += early_def_bonus[sd]
                    if armor_shred_ticks_left[sd] > 0 and armor_shred_debuff_pct[sd] > 0.0:
                        mech_flags |= (1 << 9)
                        eff_def = eff_def * (1.0 - armor_shred_debuff_pct[sd])
                        if eff_def < 0.0:
                            eff_def = 0.0
                    if pen_flat[sa] > 0.0:
                        mech_flags |= (1 << 21)
                        eff_def -= pen_flat[sa]
                        if eff_def < 0.0:
                            eff_def = 0.0

                    tot_raw = sraw
                    if item_max_hp_burn_pct[sa] > 0.0:
                        mech_flags |= (1 << 10)
                        tot_raw += max_hp[sd] * item_max_hp_burn_pct[sa]

                    scaled_raw = tot_raw * (1.0 + dmg_inc_pct[sa])
                    if sdt == 1:
                        dmg = scaled_raw
                    else:
                        red_m = 1.0 - dmg_red_pct[sd]
                        if red_m < 0.15:
                            red_m = 0.15
                        dmg = scaled_raw * red_m * (def_const / (def_const + eff_def))

                    dealt = dmg
                    if shield_hp[sd] > 0.0:
                        abs_v = shield_hp[sd] if shield_hp[sd] < dmg else dmg
                        shield_hp[sd] -= abs_v
                        dmg -= abs_v
                    hp[sd] -= dmg
                    nm_d = mana[sd] + mana_per_hit_taken
                    mana[sd] = mana_cap[sd] if nm_d > mana_cap[sd] else nm_d

                    if lifesteal_pct[sa] > 0.0 and dealt > 0.0 and hp[sa] > 0.0:
                        eff_h = dealt * lifesteal_pct[sa] * (0.50 if in_overtime else 1.0)
                        if anti_heal_ticks_left[sa] > 0 and anti_heal_debuff_pct[sa] > 0.0:
                            mh = 1.0 - anti_heal_debuff_pct[sa]
                            if mh < 0.0:
                                mh = 0.0
                            eff_h *= mh
                        nh_a = hp[sa] + eff_h
                        hp[sa] = max_hp[sa] if nh_a > max_hp[sa] else nh_a

                    # Kagura Shield Umbrella
                    if (
                        umbrella_shield_pct[sd] > 0.0
                        and umbrella_used[sd] == 0
                        and (hp[sd] / (max_hp[sd] if max_hp[sd] > 1.0 else 1.0)) <= umbrella_hp_thresh[sd]
                    ):
                        umbrella_used[sd] = 1
                        mech_flags |= (1 << 2)
                        saved_lethal = hp[sd] <= 0.0
                        if saved_lethal:
                            hp[sd] = 1.0
                        shield_hp[sd] += max_hp[sd] * umbrella_shield_pct[sd]
                        if saved_lethal:
                            continue

                    # Super Mecha Helcurt ATK debuff
                    if mecha_atk_debuff_pct[sd] > 0.0 and debuffed_by_mecha[sa] == 0 and dealt > 0.0:
                        m_deb = 1.0 - mecha_atk_debuff_pct[sd]
                        if m_deb < 0.25:
                            m_deb = 0.25
                        physical_atk[sa] *= m_deb
                        magic_atk[sa] *= m_deb
                        atk[sa] = physical_atk[sa] if physical_atk[sa] >= magic_atk[sa] else magic_atk[sa]
                        debuffed_by_mecha[sa] = 1
                        mech_flags |= (1 << 17)

                    # Super Mecha Argus death immunity once
                    if hp[sd] <= 0.0 and mecha_death_immunity_once[sd] != 0 and death_immunity_used[sd] == 0:
                        death_immunity_used[sd] = 1
                        mech_flags |= (1 << 19)
                        rv = max_hp[sd] * 0.05
                        hp[sd] = 1.0 if rv < 1.0 else rv
                        if mecha_death_immunity_ticks[sd] > invuln_ticks_left[sd]:
                            invuln_ticks_left[sd] = mecha_death_immunity_ticks[sd]
                        continue

                    # Ruby Cloak revive once
                    if hp[sd] <= 0.0 and has_ruby_cloak[sd] != 0 and ruby_cloak_revived[sd] == 0:
                        ruby_cloak_revived[sd] = 1
                        mech_flags |= (1 << 3)
                        rv = max_hp[sd] * ruby_cloak_revive_pct[sd]
                        hp[sd] = 1.0 if rv < 1.0 else rv
                        for j in range(n):
                            if team[j] == team[sd] and hp[j] > 0.0 and has_ruby_scythe[j] != 0:
                                mr = 1.0 + ruby_scythe_revive_atk_pct[j]
                                physical_atk[j] *= mr
                                magic_atk[j] *= mr
                                atk[j] = physical_atk[j] if physical_atk[j] >= magic_atk[j] else magic_atk[j]
                        continue

                    # Guardian Armor / Immortality revive once
                    if hp[sd] <= 0.0 and item_revive_hp_pct[sd] > 0.0 and item_revived[sd] == 0:
                        item_revived[sd] = 1
                        mech_flags |= (1 << 11)
                        rv = max_hp[sd] * item_revive_hp_pct[sd]
                        hp[sd] = 1.0 if rv < 1.0 else rv
                        if 2 > invuln_ticks_left[sd]:
                            invuln_ticks_left[sd] = 2
                        continue

                    # Low-HP warp & heal
                    if hp[sd] > 0.0 and has_low_hp_warp[sd] != 0 and warped_once[sd] == 0:
                        if (hp[sd] / (max_hp[sd] if max_hp[sd] > 1.0 else 1.0)) <= low_hp_warp_hp_thresh[sd]:
                            warped_once[sd] = 1
                            mech_flags |= (1 << 13)
                            occ[row[sd], col[sd]] = 0
                            # Pick safest unoccupied own-side backline tile
                            back_r = 0 if team[sd] == 0 else (total_rows - 1)
                            best_wr = -1
                            best_wc = -1
                            best_wd = -1
                            r_start = back_r
                            r_step = 1 if team[sd] == 0 else -1
                            for ri in range(2):
                                rr = r_start + ri * r_step
                                if rr < 0 or rr >= total_rows:
                                    continue
                                for cc in range(cols):
                                    if occ[rr, cc] == 0:
                                        min_ed = 1000000
                                        for j in range(n):
                                            if team[j] != team[sd] and hp[j] > 0.0:
                                                ed = abs(row[j] - rr) + abs(col[j] - cc)
                                                if ed < min_ed:
                                                    min_ed = ed
                                        if min_ed > best_wd:
                                            best_wd = min_ed
                                            best_wr = rr
                                            best_wc = cc
                            if best_wr != -1:
                                row[sd] = best_wr
                                col[sd] = best_wc
                            occ[row[sd], col[sd]] = 1
                            eff_h = max_hp[sd] * low_hp_warp_heal_pct[sd] * (0.50 if in_overtime else 1.0)
                            if anti_heal_ticks_left[sd] > 0 and anti_heal_debuff_pct[sd] > 0.0:
                                mh = 1.0 - anti_heal_debuff_pct[sd]
                                if mh < 0.0:
                                    mh = 0.0
                                eff_h *= mh
                            nh_w = hp[sd] + eff_h
                            hp[sd] = max_hp[sd] if nh_w > max_hp[sd] else nh_w
                            dmg_inc_pct[sd] += low_hp_warp_dmg_inc_pct[sd]

                    # Super Mecha Pharsa follow-up
                    if saf != 0 and hp[sd] > 0.0 and mecha_followup_dmg_pct[sa] > 0.0 and sp < 63:
                        mech_flags |= (1 << 20)
                        dmg_stack_att[sp] = sa
                        dmg_stack_def[sp] = sd
                        dmg_stack_raw[sp] = sraw * mecha_followup_dmg_pct[sa]
                        dmg_stack_af[sp] = 0
                        dmg_stack_dt[sp] = 0
                        sp += 1

                    # Super Mecha Balmond AoE execute once
                    if (
                        saf != 0
                        and hp[sd] > 0.0
                        and mecha_aoe_execute_once[sa] != 0
                        and aoe_execute_used[sa] == 0
                        and (hp[sd] / (max_hp[sd] if max_hp[sd] > 1.0 else 1.0)) <= mecha_execute_hp_threshold[sa]
                    ):
                        aoe_execute_used[sa] = 1
                        mech_flags |= (1 << 16)
                        if invuln_ticks_left[sd] <= 0:
                            hp[sd] = 0.0
                        for j in range(n):
                            if team[j] != team[sa] and hp[j] > 0.0 and j != sd and sp < 63:
                                jd_r = abs(row[j] - row[sd])
                                jd_c = abs(col[j] - col[sd])
                                if (jd_r if jd_r >= jd_c else jd_c) <= 2:
                                    dmg_stack_att[sp] = sa
                                    dmg_stack_def[sp] = j
                                    dmg_stack_raw[sp] = atk[sa] * mecha_aoe_execute_scale[sa]
                                    dmg_stack_af[sp] = 0
                                    dmg_stack_dt[sp] = 0
                                    sp += 1

                    # Death handling
                    if hp[sd] <= 0.0:
                        if 0 <= row[sd] < total_rows and 0 <= col[sd] < cols:
                            occ[row[sd], col[sd]] = 0
                        alive[sd] = 0
                        if team[sa] == 0:
                            p_kills += 1
                        else:
                            e_kills += 1
                        if summon_death_aoe_dmg[sd] > 0.0:
                            for j in range(n):
                                if team[j] != team[sd] and hp[j] > 0.0:
                                    jd_r = abs(row[j] - row[sd])
                                    jd_c = abs(col[j] - col[sd])
                                    if (jd_r if jd_r >= jd_c else jd_c) <= 2:
                                        if invuln_ticks_left[j] <= 0:
                                            ed_def = defense[j]
                                            if early_def_bonus[j] > 0.0 and elapsed_s <= early_def_seconds[j]:
                                                ed_def += early_def_bonus[j]
                                            if armor_shred_ticks_left[j] > 0 and armor_shred_debuff_pct[j] > 0.0:
                                                ed_def = ed_def * (1.0 - armor_shred_debuff_pct[j])
                                                if ed_def < 0.0:
                                                    ed_def = 0.0
                                            red_m = 1.0 - dmg_red_pct[j]
                                            if red_m < 0.15:
                                                red_m = 0.15
                                            cdmg = summon_death_aoe_dmg[sd] * red_m * (def_const / (def_const + ed_def))
                                            if team[sd] == 0:
                                                p_cmd_dmg += cdmg
                                            else:
                                                e_cmd_dmg += cdmg
                                            if shield_hp[j] > 0.0:
                                                ab = shield_hp[j] if shield_hp[j] < cdmg else cdmg
                                                shield_hp[j] -= ab
                                                cdmg -= ab
                                            hp[j] -= cdmg
                                            if hp[j] <= 0.0:
                                                if 0 <= row[j] < total_rows and 0 <= col[j] < cols:
                                                    occ[row[j], col[j]] = 0
                                                alive[j] = 0
                                                if team[sd] == 0:
                                                    p_kills += 1
                                                else:
                                                    e_kills += 1
                        if ruby_marked_by_team[sd] == team[sa]:
                            for j in range(n):
                                if team[j] == team[sa] and hp[j] > 0.0 and has_ruby_cloak[j] != 0:
                                    eff_h = max_hp[j] * ruby_cloak_heal_pct[j] * (0.50 if in_overtime else 1.0)
                                    nh_j = hp[j] + eff_h
                                    hp[j] = max_hp[j] if nh_j > max_hp[j] else nh_j
                        if has_kill_stack[sa] != 0 and hp[sa] > 0.0:
                            mech_flags |= (1 << 12)
                            shield_hp[sa] += max_hp[sa] * kill_stack_shield_pct[sa]
                            mks = 1.0 + kill_stack_atk_pct[sa]
                            physical_atk[sa] *= mks
                            magic_atk[sa] *= mks
                            atk[sa] = physical_atk[sa] if physical_atk[sa] >= magic_atk[sa] else magic_atk[sa]

                # Basic-attack follow-ups (Karina twinblades, double hit, Lunar Longbow)
                if mana[ai] != 0.0:
                    if has_karina_twinblades[ai] != 0 and hp[tgt] > 0.0 and karina_true_dmg_pct[ai] > 0.0:
                        kraw = max_hp[tgt] * karina_true_dmg_pct[ai] * (1.0 + dmg_inc_pct[ai])
                        if invuln_ticks_left[tgt] <= 0:
                            if shield_hp[tgt] > 0.0:
                                ab = shield_hp[tgt] if shield_hp[tgt] < kraw else kraw
                                shield_hp[tgt] -= ab
                                kraw -= ab
                            hp[tgt] -= kraw
                            if hp[tgt] <= 0.0:
                                if 0 <= row[tgt] < total_rows and 0 <= col[tgt] < cols:
                                    occ[row[tgt], col[tgt]] = 0
                                alive[tgt] = 0
                                if team[ai] == 0:
                                    p_kills += 1
                                else:
                                    e_kills += 1
                    if double_hit_chance[ai] > 0.0 and hp[tgt] > 0.0:
                        if use_external_rand != 0 and rand_idx < rand_len:
                            rval2 = rand_buf[rand_idx]
                            rand_idx += 1
                        else:
                            rng_state ^= rng_state << np.uint64(13)
                            rng_state ^= rng_state >> np.uint64(7)
                            rng_state ^= rng_state << np.uint64(17)
                            rval2 = float(rng_state & np.uint64(0xFFFFFFFF)) / 4294967296.0
                        if rval2 < double_hit_chance[ai] and invuln_ticks_left[tgt] <= 0:
                            mech_flags |= (1 << 6)
                            b_stat2 = magic_atk[ai] if basic_scaling_is_magic[ai] != 0 else physical_atk[ai]
                            b_dmg2 = b_stat2 * (1.0 + basic_atk_dmg_pct[ai])
                            ed_def2 = defense[tgt]
                            if early_def_bonus[tgt] > 0.0 and elapsed_s <= early_def_seconds[tgt]:
                                ed_def2 += early_def_bonus[tgt]
                            if armor_shred_ticks_left[tgt] > 0 and armor_shred_debuff_pct[tgt] > 0.0:
                                ed_def2 = ed_def2 * (1.0 - armor_shred_debuff_pct[tgt])
                                if ed_def2 < 0.0:
                                    ed_def2 = 0.0
                            if pen_flat[ai] > 0.0:
                                ed_def2 -= pen_flat[ai]
                                if ed_def2 < 0.0:
                                    ed_def2 = 0.0
                            red_m2 = 1.0 - dmg_red_pct[tgt]
                            if red_m2 < 0.15:
                                red_m2 = 0.15
                            d2 = b_dmg2 * (1.0 + dmg_inc_pct[ai]) * red_m2 * (def_const / (def_const + ed_def2))
                            if shield_hp[tgt] > 0.0:
                                ab = shield_hp[tgt] if shield_hp[tgt] < d2 else d2
                                shield_hp[tgt] -= ab
                                d2 -= ab
                            hp[tgt] -= d2
                            if hp[tgt] <= 0.0:
                                if 0 <= row[tgt] < total_rows and 0 <= col[tgt] < cols:
                                    occ[row[tgt], col[tgt]] = 0
                                alive[tgt] = 0
                                if team[ai] == 0:
                                    p_kills += 1
                                else:
                                    e_kills += 1
                    if has_lunar_longbow[ai] != 0 and (attacks_made[ai] % 6) == 0:
                        v_hit = 0
                        for j in range(n):
                            if team[j] != team[ai] and hp[j] > 0.0 and v_hit < 3:
                                v_hit += 1
                                if invuln_ticks_left[j] <= 0:
                                    vd_def = defense[j]
                                    if pen_flat[ai] > 0.0:
                                        vd_def -= pen_flat[ai]
                                        if vd_def < 0.0:
                                            vd_def = 0.0
                                    red_mv = 1.0 - dmg_red_pct[j]
                                    if red_mv < 0.15:
                                        red_mv = 0.15
                                    vd = (
                                        physical_atk[ai]
                                        * lunar_longbow_volley_pct[ai]
                                        * (1.0 + dmg_inc_pct[ai])
                                        * red_mv
                                        * (def_const / (def_const + vd_def))
                                    )
                                    if shield_hp[j] > 0.0:
                                        ab = shield_hp[j] if shield_hp[j] < vd else vd
                                        shield_hp[j] -= ab
                                        vd -= ab
                                    hp[j] -= vd
                                    if hp[j] <= 0.0:
                                        if 0 <= row[j] < total_rows and 0 <= col[j] < cols:
                                            occ[row[j], col[j]] = 0
                                        alive[j] = 0
                                        if team[ai] == 0:
                                            p_kills += 1
                                        else:
                                            e_kills += 1

    p_surv = 0
    e_surv = 0
    p_hp_sum = 0.0
    e_hp_sum = 0.0
    p_star_sum = 0
    e_star_sum = 0
    p_tot_atk = 0
    e_tot_atk = 0
    for i in range(n):
        if team[i] == 0:
            p_tot_atk += attacks_made[i]
            if hp[i] > 0.0:
                p_surv += 1
                p_hp_sum += hp[i]
                if is_summon[i] == 0:
                    p_star_sum += star[i]
        else:
            e_tot_atk += attacks_made[i]
            if hp[i] > 0.0:
                e_surv += 1
                e_hp_sum += hp[i]
                if is_summon[i] == 0:
                    e_star_sum += star[i]

    p_won = 1 if (p_surv > e_surv or (p_surv == e_surv and p_hp_sum >= e_hp_sum)) else 0
    if p_won == 1:
        p_dmg_out = 0
        e_dmg_out = base_dmg + p_star_sum
    else:
        p_dmg_out = base_dmg + e_star_sum
        e_dmg_out = 0

    packed_cast = (p_cast_res << 16) | (e_cast_res & 0xFFFF)
    return (
        p_won,
        p_dmg_out,
        e_dmg_out,
        p_surv,
        e_surv,
        ticks_done,
        p_tot_atk,
        e_tot_atk,
        p_kills,
        e_kills,
        p_cmd_dmg,
        e_cmd_dmg,
        packed_cast,
        mech_flags,
    )


_run_spatial_ticks_core_python = _run_spatial_ticks_core_impl

if HAS_NUMBA:
    _run_spatial_ticks_core = njit(cache=True, nogil=True)(_run_spatial_ticks_core_impl)
else:
    _run_spatial_ticks_core = _run_spatial_ticks_core_python


# Backward-compatible aliases kept for earlier callers
_run_spatial_ticks_python_stub = _run_spatial_ticks_core_python
_run_spatial_ticks_njit = _run_spatial_ticks_core


def run_spatial_combat_soa(
    actors: List[Any],
    max_ticks: int = 60,
    dt: float = 0.5,
    max_attacks_per_tick: int = 6,
    mana_per_atk: float = 10.0,
    mana_per_hit_taken: float = 2.0,
    skill_mult: float = 1.65,
    def_const: float = 120.0,
    total_rows: int = 6,
    cols: int = 7,
    base_dmg: int = 0,
    rng: Optional[random.Random] = None,
    backend: str = "auto",
    collision_detected: bool = False,
    turn_orders: Optional[np.ndarray] = None,
    rand_buf: Optional[np.ndarray] = None,
    warn_fallback: bool = False,
) -> Dict[str, Any]:
    """Run exact spatial combat using SoA arrays and return `resolve_spatial_combat_detailed` dict."""
    eff_backend = resolve_spatial_combat_backend(backend, warn_fallback=warn_fallback)
    n = len(actors)
    soa = pack_actors_soa(actors, max_actors=max(n, 1), skill_mult_default=skill_mult)

    rng_seed = np.uint64(rng.getrandbits(64) if rng is not None else 123456789)
    if turn_orders is not None:
        ext_to = 1
        to_arr = np.asarray(turn_orders, dtype=np.int32)
    else:
        ext_to = 0
        to_arr = np.zeros((1, 1), dtype=np.int32)

    if rand_buf is not None:
        ext_rb = 1
        rb_arr = np.asarray(rand_buf, dtype=np.float64)
    else:
        ext_rb = 0
        rb_arr = np.zeros(1, dtype=np.float64)

    kernel = _run_spatial_ticks_core if eff_backend == "numba" else _run_spatial_ticks_core_python
    res = kernel(
        int(soa["count"][0]),
        soa["team"],
        soa["star"],
        soa["row"],
        soa["col"],
        soa["last_row"],
        soa["last_col"],
        soa["alive"],
        soa["is_summon"],
        soa["hp"],
        soa["max_hp"],
        soa["shield_hp"],
        soa["atk"],
        soa["physical_atk"],
        soa["magic_atk"],
        soa["defense"],
        soa["aspd"],
        soa["arange"],
        soa["mana"],
        soa["mana_cap"],
        soa["mana_per_sec"],
        soa["mana_per_atk_bonus"],
        soa["lifesteal_pct"],
        soa["stun_ticks_left"],
        soa["invuln_ticks_left"],
        soa["cc_immune"],
        soa["attack_accum"],
        soa["attacks_made"],
        soa["locked_target_idx"],
        soa["crit_chance"],
        soa["crit_dmg_mult"],
        soa["pen_flat"],
        soa["basic_atk_dmg_pct"],
        soa["basic_scaling_is_magic"],
        soa["double_hit_chance"],
        soa["dmg_inc_pct"],
        soa["dmg_red_pct"],
        soa["early_def_bonus"],
        soa["early_def_seconds"],
        soa["skill_kind"],
        soa["skill_scale"],
        soa["skill_scaling_stat"],
        soa["skill_dmg_is_true"],
        soa["skill_aoe_ratio"],
        soa["skill_max_targets"],
        soa["skill_has_shield"],
        soa["skill_shield_flat"],
        soa["skill_shield_pct"],
        soa["skill_shield_basis"],
        soa["skill_heal_pct"],
        soa["skill_aspd_boost"],
        soa["skill_stun_ticks"],
        soa["skill_self_aspd_boost"],
        soa["skill_self_lifesteal_boost"],
        soa["skill_invuln_ticks"],
        soa["skill_debuff_aspd_pct"],
        soa["skill_debuff_aspd_ticks"],
        soa["skill_exec_lost_hp_pct"],
        soa["hp_regen_per_sec"],
        soa["low_hp_regen_pct_per_s"],
        soa["low_hp_regen_ticks_left"],
        soa["low_hp_regen_used"],
        soa["item_anti_heal_pct"],
        soa["item_anti_heal_ticks"],
        soa["item_armor_shred_pct"],
        soa["item_armor_shred_ticks"],
        soa["item_max_hp_burn_pct"],
        soa["item_revive_hp_pct"],
        soa["item_revived"],
        soa["anti_heal_debuff_pct"],
        soa["anti_heal_ticks_left"],
        soa["armor_shred_debuff_pct"],
        soa["armor_shred_ticks_left"],
        soa["aspd_debuff_pct"],
        soa["aspd_debuff_ticks_left"],
        soa["cast_resource_per_cast"],
        soa["summon_death_aoe_dmg"],
        soa["umbrella_hp_thresh"],
        soa["umbrella_shield_pct"],
        soa["umbrella_used"],
        soa["has_ruby_cloak"],
        soa["ruby_cloak_heal_pct"],
        soa["ruby_cloak_revive_pct"],
        soa["ruby_cloak_revived"],
        soa["has_ruby_scythe"],
        soa["ruby_scythe_interval_s"],
        soa["ruby_scythe_scale"],
        soa["ruby_scythe_revive_atk_pct"],
        soa["ruby_scythe_timer"],
        soa["ruby_marked_by_team"],
        soa["has_karina_twinblades"],
        soa["karina_true_dmg_pct"],
        soa["has_lunar_longbow"],
        soa["lunar_longbow_volley_pct"],
        soa["has_low_hp_warp"],
        soa["low_hp_warp_hp_thresh"],
        soa["low_hp_warp_heal_pct"],
        soa["low_hp_warp_dmg_inc_pct"],
        soa["warped_once"],
        soa["has_kill_stack"],
        soa["kill_stack_shield_pct"],
        soa["kill_stack_atk_pct"],
        soa["has_mark_amp"],
        soa["mark_amp_max_marks"],
        soa["mark_amp_dmg_inc_pct"],
        soa["marks_on_self"],
        soa["mecha_atk_debuff_pct"],
        soa["debuffed_by_mecha"],
        soa["mecha_death_immunity_once"],
        soa["mecha_death_immunity_ticks"],
        soa["death_immunity_used"],
        soa["mecha_followup_dmg_pct"],
        soa["mecha_aoe_execute_once"],
        soa["mecha_execute_hp_threshold"],
        soa["mecha_aoe_execute_scale"],
        soa["aoe_execute_used"],
        soa["mecha_bonus_skill_dmg_pct"],
        int(max_ticks),
        float(dt),
        int(max_attacks_per_tick),
        float(mana_per_atk),
        float(mana_per_hit_taken),
        float(def_const),
        int(total_rows),
        int(cols),
        int(base_dmg),
        rng_seed,
        to_arr,
        int(ext_to),
        rb_arr,
        int(ext_rb),
    )

    (
        p_won,
        p_dmg_out,
        e_dmg_out,
        p_surv,
        e_surv,
        ticks_elapsed,
        p_tot_atk,
        e_tot_atk,
        p_kills,
        e_kills,
        p_cmd_dmg,
        e_cmd_dmg,
        packed_cast,
        mech_flags,
    ) = res
    mechs_out = [name for name, bit in _MECH_BITS if (int(mech_flags) & bit) != 0]
    p_cast_res = int(packed_cast) >> 16
    e_cast_res = int(packed_cast) & 0xFFFF

    return {
        "player_won": bool(p_won),
        "player_damage": int(p_dmg_out),
        "opponent_damage": int(e_dmg_out),
        "collision_detected": bool(collision_detected),
        "player_survivors": int(p_surv),
        "opponent_survivors": int(e_surv),
        "player_cast_resource": int(p_cast_res),
        "opponent_cast_resource": int(e_cast_res),
        "player_commander_dmg": round(float(p_cmd_dmg), 1),
        "opponent_commander_dmg": round(float(e_cmd_dmg), 1),
        "player_enemy_kills": int(p_kills),
        "opponent_enemy_kills": int(e_kills),
        "player_total_attacks": int(p_tot_atk),
        "opponent_total_attacks": int(e_tot_atk),
        "ticks_elapsed": int(ticks_elapsed),
        "mechanics_triggered": mechs_out,
        "combat_backend": eff_backend,
    }


def warmup_numba_combat_kernels(
    config: Optional[Any] = None,
    force_soa_python_check: bool = False,
) -> Dict[str, Any]:
    """Pre-compile Numba combat kernels into NUMBA_CACHE_DIR before spawning SubprocVecEnv workers.

    When `HAS_NUMBA` is False and `force_soa_python_check` is False, returns immediately.
    When `force_soa_python_check` is True, executes the exact same `_build_actors` +
    `run_spatial_combat_soa(..., backend="soa_python")` path so warmup is 100% testable without numba.
    """
    import time as _time

    cache_dir = os.environ.get("NUMBA_CACHE_DIR", str(_DEFAULT_NUMBA_CACHE_DIR))
    t0 = _time.perf_counter()
    if not HAS_NUMBA and not force_soa_python_check:
        return {
            "has_numba": False,
            "warmed": False,
            "numba_cache_dir": cache_dir,
            "elapsed_sec": round(_time.perf_counter() - t0, 4),
            "backend": "python_soa_fallback",
            "ticks_elapsed": 0,
        }
    try:
        from src.combat_sim import _build_actors
        from src.config_loader import load_config, resolve_project_root
        from src.state_schema import UnitInstance

        eff_cfg = config
        if eff_cfg is None:
            proj_root = resolve_project_root(None)
            eff_cfg = load_config(proj_root / "configs" / "mcgg_config.json")
        if not eff_cfg.units:
            return {
                "has_numba": bool(HAS_NUMBA),
                "warmed": False,
                "numba_cache_dir": cache_dir,
                "elapsed_sec": round(_time.perf_counter() - t0, 4),
                "backend": "numba_skipped_empty_units",
                "ticks_elapsed": 0,
            }
        u0 = eff_cfg.units[0].id
        p_board = [UnitInstance(unit_id=u0, star=1, row=0, col=2)]
        e_board = [UnitInstance(unit_id=u0, star=1, row=0, col=2)]
        mechs_p: set[str] = set()
        mechs_e: set[str] = set()
        p_actors, _ = _build_actors(
            board=p_board,
            team=0,
            config=eff_cfg,
            match_bonus_synergies={},
            team_hp_buff=0.0,
            team_atk_buff=0.0,
            aspd_bonus=0.0,
            team_echo_energy=0,
            mechanics_triggered=mechs_p,
            round_num=1,
        )
        e_actors, _ = _build_actors(
            board=e_board,
            team=1,
            config=eff_cfg,
            match_bonus_synergies={},
            team_hp_buff=0.0,
            team_atk_buff=0.0,
            aspd_bonus=0.0,
            team_echo_energy=0,
            mechanics_triggered=mechs_e,
            round_num=1,
        )
        target_backend = "numba" if HAS_NUMBA else "soa_python"
        res = run_spatial_combat_soa(
            actors=list(p_actors) + list(e_actors),
            max_ticks=8,
            rng=random.Random(12345),
            backend=target_backend,
            collision_detected=False,
        )
        return {
            "has_numba": bool(HAS_NUMBA),
            "warmed": True,
            "numba_cache_dir": cache_dir,
            "elapsed_sec": round(_time.perf_counter() - t0, 4),
            "backend": str(res.get("combat_backend", target_backend)),
            "ticks_elapsed": int(res.get("ticks_elapsed", 0)),
            "unit_id": u0,
        }
    except Exception as exc:
        logger.warning("Numba combat kernel warmup failed (%s); workers will fall back cleanly.", exc)
        return {
            "has_numba": bool(HAS_NUMBA),
            "warmed": False,
            "numba_cache_dir": cache_dir,
            "elapsed_sec": round(_time.perf_counter() - t0, 4),
            "error": str(exc),
        }
