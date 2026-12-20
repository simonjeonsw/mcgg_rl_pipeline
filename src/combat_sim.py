"""Spatial 7x6 (7x3 per side) collision-free combat, mana, synergy, and skill simulator.

All synergy modifiers, special mechanics, and item archetype stats are read
generically from `configs/mcgg_config.json` with zero hardcoded unit/synergy IDs.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

from src.config_loader import MCGGConfig, UnitDef
from src.state_schema import UnitInstance, compute_active_synergies


@dataclass
class CombatActor:
    team: int  # 0 = player (rows 0..2), 1 = enemy (rows 3..5)
    unit_id: str
    star: int
    row: int
    col: int
    hp: float
    max_hp: float
    atk: float
    aspd: float
    arange: int
    defense: float
    mana: float
    mana_cap: float
    backline_access: bool
    skill_effect: Dict[str, Any]
    physical_atk: float = 0.0
    magic_atk: float = 0.0
    synergies: Set[str] = field(default_factory=set)
    bonus_synergies: Set[str] = field(default_factory=set)
    lifesteal_pct: float = 0.0
    shield_hp: float = 0.0
    stun_ticks_left: int = 0
    invuln_ticks_left: int = 0
    attack_cooldown: float = 0.0
    attack_accum: float = 0.0
    attacks_made: int = 0
    last_pos: Optional[Tuple[int, int]] = None
    # Parameterized combat modifiers (v2.5)
    crit_chance: float = 0.0
    crit_dmg_mult: float = 0.0
    pen_flat: float = 0.0
    basic_atk_dmg_pct: float = 0.0
    double_hit_chance: float = 0.0
    mana_per_sec: float = 0.0
    mana_per_atk_bonus: float = 0.0
    dmg_inc_pct: float = 0.0
    dmg_red_pct: float = 0.0
    early_def_bonus: float = 0.0
    early_def_seconds: float = 0.0
    low_hp_warp_cfg: Optional[Dict[str, Any]] = None
    warped_once: bool = False
    kill_stack_cfg: Optional[Dict[str, Any]] = None
    mark_amp_cfg: Optional[Dict[str, Any]] = None
    marks_on_self: int = 0
    cast_resource_per_cast: int = 0
    is_super_mecha: bool = False
    mecha_traits: Dict[str, Any] = field(default_factory=dict)
    death_immunity_used: bool = False
    aoe_execute_used: bool = False
    debuffed_by_mecha: bool = False
    # v2.6 Commander & exclusive item combat hooks
    umbrella_hp_thresh: float = 0.0
    umbrella_shield_pct: float = 0.0
    umbrella_used: bool = False
    has_ruby_cloak: bool = False
    ruby_cloak_heal_pct: float = 0.0
    ruby_cloak_revive_pct: float = 0.0
    ruby_cloak_revived: bool = False
    has_ruby_scythe: bool = False
    ruby_scythe_interval_s: float = 2.0
    ruby_scythe_scale: float = 1.9
    ruby_scythe_revive_atk_pct: float = 0.45
    ruby_scythe_timer: float = 0.0
    ruby_marked_by_team: int = -1
    # v2.6.2 Battle Spell & Commander Emblem hooks
    cc_immune: bool = False
    hp_regen_per_sec: float = 0.0
    low_hp_regen_pct_per_s: float = 0.0
    low_hp_regen_ticks_left: int = 0
    low_hp_regen_used: bool = False
    # v2.7.1 Core Late-Game Item Passives
    item_anti_heal_pct: float = 0.0
    item_anti_heal_ticks: int = 0
    item_armor_shred_pct: float = 0.0
    item_armor_shred_ticks: int = 0
    item_max_hp_burn_pct: float = 0.0
    item_revive_hp_pct: float = 0.0
    item_revived: bool = False
    anti_heal_debuff_pct: float = 0.0
    anti_heal_ticks_left: int = 0
    armor_shred_debuff_pct: float = 0.0
    armor_shred_ticks_left: int = 0
    # v2.7.3 Target-lock focus fire
    locked_target_idx: int = -1
    # v2.8.0 Skill debuffs, adjacent start buffs, new Commander/item hooks & summons
    aspd_debuff_pct: float = 0.0
    aspd_debuff_ticks_left: int = 0
    start_adjacent_buff: Optional[Dict[str, Any]] = None
    has_karina_twinblades: bool = False
    karina_true_dmg_pct: float = 0.0
    has_great_dragon_spear: bool = False
    spear_skill_dmg_pct: float = 0.0
    has_essence_core: bool = False
    has_lunar_longbow: bool = False
    lunar_longbow_volley_pct: float = 0.0
    is_summon: bool = False
    summon_death_aoe_dmg: float = 0.0


def _assign_default_coords(
    board: List[UnitInstance],
    unit_map: Dict[str, UnitDef],
    raw_units_by_id: Dict[str, Dict[str, Any]],
    is_enemy: bool,
    cols: int,
) -> List[Tuple[UnitInstance, int, int]]:
    """Place units uniquely on a 7x3 half-board using Front/Mid/Back row_position."""
    used: Set[Tuple[int, int]] = set()
    placed: List[Tuple[UnitInstance, int, int]] = []
    # Player half: row 2=Front (closest to center), row 1=Mid, row 0=Back
    # Enemy half:  row 3=Front (closest to center), row 4=Mid, row 5=Back
    row_pref = {"Front Row": 2, "Mid Row": 1, "Back Row": 0}
    center_cols = [3, 2, 4, 1, 5, 0, 6]
    all_half_rows = [3, 4, 5] if is_enemy else [2, 1, 0]

    for inst in board:
        raw_u = raw_units_by_id.get(inst.unit_id, {})
        r_name = raw_u.get("row_position", "Front Row")
        base_r = row_pref.get(r_name, 2)
        target_r = (5 - base_r) if is_enemy else base_r

        if 0 <= inst.row <= 2 and 0 <= inst.col < cols:
            r = (5 - inst.row) if is_enemy else inst.row
            c = inst.col
            if (r, c) not in used:
                used.add((r, c))
                placed.append((inst, r, c))
                continue

        assigned: Optional[Tuple[int, int]] = None
        row_order = [target_r] + [r for r in all_half_rows if r != target_r]
        for r_try in row_order:
            for c_try in center_cols:
                if c_try < cols and (r_try, c_try) not in used:
                    assigned = (r_try, c_try)
                    break
            if assigned is not None:
                break
        if assigned is None:
            for r_try in all_half_rows:
                for c_try in range(cols):
                    if (r_try, c_try) not in used:
                        assigned = (r_try, c_try)
                        break
                if assigned is not None:
                    break
        if assigned is None:
            assigned = (target_r, len(placed) % cols)
        used.add(assigned)
        placed.append((inst, assigned[0], assigned[1]))

    return placed


def _resolve_active_synergy_configs(
    syn_counts: Dict[str, int],
    config: MCGGConfig,
) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, Dict[str, Any]]]:
    """Return active tier_modifiers and special_mechanics keyed by synergy_id."""
    active_tier_mods: Dict[str, Dict[str, Any]] = {}
    active_special_mechs: Dict[str, Dict[str, Any]] = {}
    if not config.feature_flags.use_synergies:
        return active_tier_mods, active_special_mechs
    syn_map = config.synergy_by_id
    for sid, cnt in syn_counts.items():
        sdef = syn_map.get(sid)
        if sdef is None:
            continue
        reached = [t for t in sdef.thresholds if cnt >= t]
        if not reached:
            continue
        best_tier = max(reached)
        tm = sdef.tier_modifiers.get(str(best_tier))
        if tm:
            active_tier_mods[sid] = tm
        if sdef.special_mechanics:
            active_special_mechs[sid] = sdef.special_mechanics
    return active_tier_mods, active_special_mechs


def _build_actors(
    board: List[UnitInstance],
    team: int,
    config: MCGGConfig,
    match_bonus_synergies: Dict[str, List[str]],
    team_hp_buff: float,
    team_atk_buff: float,
    aspd_bonus: float,
    team_echo_energy: int,
    mechanics_triggered: Set[str],
    team_cmd_cfg: Optional[Dict[str, Any]] = None,
    round_num: int = 1,
    team_emblem_cfg: Optional[Dict[str, Any]] = None,
    team_lifesteal_buff: float = 0.0,
    team_shield_buff: float = 0.0,
    team_hero_card_mods: Optional[Dict[str, Dict[str, float]]] = None,
    team_synergy_card_mods: Optional[Dict[str, Dict[str, float]]] = None,
) -> Tuple[List[CombatActor], Dict[str, Dict[str, Any]]]:
    unit_map = config.unit_by_id
    raw_units_by_id = {str(u["id"]): u for u in config.raw.get("units", [])}
    item_archetypes = {str(it["id"]): it for it in config.raw.get("item_archetypes", [])}
    for ex_it in config.raw.get("exclusive_items", []):
        item_archetypes[str(ex_it["id"])] = ex_it
    stage_idx = 1 if round_num <= 4 else (2 if round_num <= 11 else (3 if round_num <= 18 else (4 if round_num <= 25 else 5)))
    star_mults = {int(k): float(v) for k, v in config.combat.get("star_multipliers", {"1": 1.0}).items()}
    hp_mults = config.combat.get("star_hp_multipliers_by_cost", {})
    atk_mults = config.combat.get("star_atk_multipliers_by_cost", {})
    extra_syns_cmd = None
    if team_cmd_cfg and str(team_cmd_cfg.get("_runtime_odette_synergy", "")):
        extra_syns_cmd = {str(team_cmd_cfg["_runtime_odette_synergy"]): 1}
    syn_counts = compute_active_synergies(board, config, match_bonus_synergies, extra_synergy_counts=extra_syns_cmd)
    syn_map = config.synergy_by_id
    active_tier_mods, active_special_mechs = _resolve_active_synergy_configs(syn_counts, config)
    backline_roles = set(config.raw.get("spatial_combat", {}).get("backline_access_roles", ["swiftblade", "phasewarper"]))
    cols = int(config.board.get("full_board_cols", config.board.get("cols", 7)))

    # Aggregate team-wide synergy auras (strictly all-ally effects only)
    aura_def = 0.0
    aura_shield_pct = 0.0
    aura_lifesteal_pct = 0.0
    aura_atk_pct = 0.0
    aura_phys_atk_pct = 0.0
    aura_mag_atk_pct = 0.0
    aura_mana_per_sec = 0.0
    aura_crit_chance = 0.0
    aura_pen_flat = 0.0
    aura_hp_pct = 0.0

    for sid, tm in active_tier_mods.items():
        aura_def += float(tm.get("team_bonus_def", 0.0))
        aura_shield_pct += float(tm.get("team_shield_pct", 0.0))
        aura_lifesteal_pct += float(tm.get("team_lifesteal_pct", 0.0))
        aura_atk_pct += float(tm.get("team_atk_pct", 0.0)) + float(tm.get("team_hybrid_atk_pct", 0.0))
        aura_phys_atk_pct += float(tm.get("team_phys_atk_pct", 0.0))
        aura_mag_atk_pct += float(tm.get("team_mag_atk_pct", 0.0))
        aura_mana_per_sec += float(tm.get("team_mana_per_sec", 0.0))
        aura_crit_chance += float(tm.get("team_crit_chance", 0.0))
        aura_pen_flat += float(tm.get("team_pen_flat", 0.0))

    # Echo energy combat milestones (config-driven via special_mechanics.echo_milestones)
    echo_scoped_syns: Dict[str, Tuple[float, float]] = {}
    if team_echo_energy > 0:
        for sid, sm in active_special_mechs.items():
            per_pt = float(sm.get("echo_per_point_buff_pct", 0.0))
            scope_only = bool(sm.get("echo_scope_synergy_only", False))
            if per_pt > 0.0:
                if scope_only:
                    cur_hp, cur_atk = echo_scoped_syns.get(sid, (0.0, 0.0))
                    echo_scoped_syns[sid] = (cur_hp + team_echo_energy * per_pt, cur_atk + team_echo_energy * per_pt)
                else:
                    aura_hp_pct += team_echo_energy * per_pt
                    aura_atk_pct += team_echo_energy * per_pt
            milestones = sm.get("echo_milestones", {})
            if isinstance(milestones, dict):
                for m_str, m_cfg in milestones.items():
                    if team_echo_energy >= int(m_str) and isinstance(m_cfg, dict):
                        cw_hp = float(m_cfg.get("chrono_wanderer_hp_pct", 0.0))
                        cw_atk = float(m_cfg.get("chrono_wanderer_atk_pct", 0.0))
                        if cw_hp > 0.0 or cw_atk > 0.0:
                            if scope_only:
                                cur_hp, cur_atk = echo_scoped_syns.get(sid, (0.0, 0.0))
                                echo_scoped_syns[sid] = (cur_hp + cw_hp, cur_atk + cw_atk)
                            else:
                                aura_hp_pct += cw_hp
                                aura_atk_pct += cw_atk
                            mechanics_triggered.add("echo_combat_milestone")

    placed = _assign_default_coords(board, unit_map, raw_units_by_id, team == 1, cols)
    actors: List[CombatActor] = []
    # Deferred team-wide item/Battle Spell auras: (bearer_idx, team_aspd_pct, team_shield_pct)
    item_team_auras: List[Tuple[int, float, float]] = []

    for actor_idx, (inst, r, c) in enumerate(placed):
        udef = unit_map[inst.unit_id]
        raw_u = raw_units_by_id.get(inst.unit_id, {})
        star_stats = raw_u.get("stats_by_star", {}).get(f"{inst.star}_star")

        if star_stats and star_stats.get("hp") and (
            star_stats.get("physical_atk") is not None or star_stats.get("magic_atk") is not None
        ):
            hp = float(star_stats["hp"])
            phys_atk = float(star_stats.get("physical_atk") if star_stats.get("physical_atk") is not None else udef.base_atk)
            mag_atk = float(star_stats.get("magic_atk") if star_stats.get("magic_atk") is not None else phys_atk)
            aspd = float(star_stats.get("atk_speed") or udef.attack_speed)
            mana_cap = float(star_stats.get("mana_cap") or star_stats.get("mana_max") or raw_u.get("mana_max") or 60)
            init_mana = float(
                star_stats.get("initial_mana")
                if star_stats.get("initial_mana") is not None
                else (raw_u.get("initial_mana") or 0)
            )
        else:
            ck = str(udef.cost)
            hm = float(hp_mults.get(ck, {}).get(str(inst.star), star_mults.get(inst.star, 1.0)))
            am = float(atk_mults.get(ck, {}).get(str(inst.star), star_mults.get(inst.star, 1.0)))
            hp = udef.base_hp * hm
            phys_atk = udef.base_atk * am
            mag_atk = phys_atk
            aspd = udef.attack_speed
            mana_cap = float(raw_u.get("mana_max") or 60)
            init_mana = float(raw_u.get("initial_mana") or 0.0)

        row_pos = str(raw_u.get("row_position", "Front Row"))
        def_by_row = config.combat.get("default_def_by_row_position", {})
        base_def = float(
            raw_u.get(
                "base_def",
                def_by_row.get(
                    row_pos,
                    config.combat.get("default_def_by_cost", {}).get(str(udef.cost), 24.0),
                ),
            )
        )

        unit_syns = set(udef.synergies) | set(match_bonus_synergies.get(inst.unit_id, [])) | set(inst.bonus_synergies)
        bonus_syns_set = set(inst.bonus_synergies)

        base_def += aura_def
        early_def_bonus = 0.0
        early_def_sec = 0.0
        lifesteal_pct = aura_lifesteal_pct
        syn_aspd_pct = 0.0
        syn_shield_pct = aura_shield_pct
        hp_pct_bonus = aura_hp_pct
        atk_pct_bonus = aura_atk_pct
        phys_atk_pct_bonus = aura_phys_atk_pct
        mag_atk_pct_bonus = aura_mag_atk_pct
        mana_per_sec = aura_mana_per_sec
        mana_per_atk_bonus = 0.0
        crit_chance = aura_crit_chance
        crit_dmg_mult = 0.0
        pen_flat = aura_pen_flat
        basic_atk_dmg_pct = 0.0
        double_hit_chance = 0.0
        dmg_inc_pct = 0.0
        dmg_red_pct = 0.0
        low_hp_warp_cfg: Optional[Dict[str, Any]] = None
        kill_stack_cfg: Optional[Dict[str, Any]] = None
        mark_amp_cfg: Optional[Dict[str, Any]] = None
        cast_res_per_cast = 0

        if config.feature_flags.use_synergies:
            for sid in unit_syns:
                sdef = syn_map.get(sid)
                if sdef is None:
                    continue
                cnt = syn_counts.get(sid, 0)
                tiers = sum(1 for t in sdef.thresholds if cnt >= t)
                if tiers <= 0:
                    continue

                tm = active_tier_mods.get(sid)
                if tm:
                    u_def = float(tm.get("bonus_def", 0.0))
                    if u_def > 0.0:
                        base_def += u_def
                        ed_mult = float(tm.get("early_def_mult", 1.0))
                        if ed_mult > 1.0:
                            early_def_bonus += u_def * (ed_mult - 1.0)
                            early_def_sec = max(early_def_sec, float(tm.get("early_def_seconds", 0.0)))
                    hp_pct_bonus += float(tm.get("hp_pct", 0.0))
                    atk_pct_bonus += float(tm.get("atk_pct", 0.0)) + float(tm.get("hybrid_atk_pct", 0.0))
                    phys_atk_pct_bonus += float(tm.get("phys_atk_pct", 0.0))
                    mag_atk_pct_bonus += float(tm.get("mag_atk_pct", 0.0))
                    syn_aspd_pct += float(tm.get("bonus_aspd_pct", 0.0))
                    syn_shield_pct += float(tm.get("shield_pct", 0.0))
                    lifesteal_pct += float(tm.get("lifesteal_pct", 0.0))
                    mana_per_sec += float(tm.get("mana_per_sec", 0.0))
                    crit_chance += float(tm.get("crit_chance", 0.0))
                    crit_dmg_mult += float(tm.get("crit_dmg_mult", 0.0))
                    pen_flat += float(tm.get("pen_flat", 0.0))
                    basic_atk_dmg_pct += float(tm.get("basic_atk_dmg_pct", 0.0))
                    double_hit_chance = min(0.95, double_hit_chance + float(tm.get("double_hit_chance", 0.0)))
                    dmg_inc_pct += float(tm.get("dmg_inc_pct", 0.0))
                    mecha_cfg = tm.get("mecha_carry_buff")
                    if isinstance(mecha_cfg, dict):
                        dmg_inc_pct += float(mecha_cfg.get("team_dmg_inc", 0.0))
                    if isinstance(tm.get("low_hp_warp"), dict):
                        low_hp_warp_cfg = dict(tm["low_hp_warp"])
                    if isinstance(tm.get("kill_stack_buff"), dict):
                        kill_stack_cfg = dict(tm["kill_stack_buff"])
                        # Initial battle-start stack
                        syn_shield_pct += float(kill_stack_cfg.get("shield_pct", 0.0))
                        atk_pct_bonus += float(kill_stack_cfg.get("atk_pct", 0.0))
                    if isinstance(tm.get("mark_skill_amp"), dict):
                        mark_amp_cfg = dict(tm["mark_skill_amp"])
                    if isinstance(tm.get("cast_resource_economy"), dict):
                        cast_res_per_cast += int(tm["cast_resource_economy"].get("resource_per_cast", 0))
                else:
                    # Legacy fallback for synergies without tier_modifiers
                    hp += sdef.bonus_hp * tiers
                    phys_atk += sdef.bonus_atk * tiers
                    mag_atk += sdef.bonus_atk * tiers
                    base_def += sdef.bonus_def * tiers
                    syn_aspd_pct += sdef.bonus_aspd_pct * tiers
                    lifesteal_pct += sdef.lifesteal_pct * tiers
                    init_mana += sdef.start_mana * tiers
                    syn_shield_pct += sdef.shield_pct * tiers

                # Scoped Echo Energy bonus (applies only to Echomancer units when echo_scope_synergy_only=true)
                if sid in echo_scoped_syns:
                    e_hp, e_atk = echo_scoped_syns[sid]
                    hp_pct_bonus += e_hp
                    atk_pct_bonus += e_atk

                # Crystal synergy bonus (e.g., Titan Magic Crystal DMG Increase)
                sm = active_special_mechs.get(sid)
                if sm and sid in bonus_syns_set:
                    c_dmg = float(sm.get("crystal_dmg_inc_pct", 0.0))
                    if c_dmg > 0.0:
                        dmg_inc_pct += c_dmg
                        mechanics_triggered.add("crystal_dmg_inc")

        # Apply Alice stat stacks, Ling per-unit duel stacks, & Moskov Shadow Field empowerment (config-driven)
        if inst.alice_stacks > 0:
            hp_pct_bonus += inst.alice_stacks * 0.10
            atk_pct_bonus += inst.alice_stacks * 0.10
            mechanics_triggered.add("cmd_alice_stacks")
        if (
            team_cmd_cfg
            and str(team_cmd_cfg.get("skill_type", "")) == "combat_dueling_ring"
            and inst.ling_duel_stacks > 0
        ):
            atk_pct_bonus += int(inst.ling_duel_stacks) * float(team_cmd_cfg.get("atk_pct_per_win_stack", 0.08))
            mechanics_triggered.add("cmd_ling_duel_ring")
        if inst.shadow_empowered:
            hp_pct_bonus += 0.15
            atk_pct_bonus += 0.15
            mechanics_triggered.add("cmd_moskov_shadow")

        # Apply all item archetypes, exclusive items, Battle Spells (with Stage II upgrade), & Commander Emblems
        mana_cap_eff = max(20.0, mana_cap)
        has_ruby_cloak = False
        ruby_cloak_heal = 0.0
        ruby_cloak_revive = 0.0
        has_ruby_scythe = False
        ruby_scythe_int = 2.0
        ruby_scythe_scale = 1.9
        ruby_scythe_rev_atk = 0.45
        cc_immune = False
        hp_regen_per_sec = 0.0
        low_hp_regen_pct = 0.0
        low_hp_regen_sec = 0.0
        item_anti_heal_pct = 0.0
        item_anti_heal_ticks = 0
        item_armor_shred_pct = 0.0
        item_armor_shred_ticks = 0
        item_max_hp_burn_pct = 0.0
        item_revive_hp_pct = 0.0
        has_karina_twinblades = False
        karina_true_dmg_pct = 0.0
        has_great_dragon_spear = False
        spear_skill_dmg_pct = 0.0
        has_essence_core = False
        has_lunar_longbow = False
        lunar_longbow_volley_pct = 0.0
        enh_left = max(0, int(inst.enhanced_items))
        if config.feature_flags.use_items:
            for item_id in inst.items:
                it = item_archetypes.get(item_id)
                if it:
                    mult = 1.5 if (enh_left > 0 and not it.get("special_tag")) else 1.0
                    if mult > 1.0:
                        enh_left -= 1
                        mechanics_triggered.add("cmd_minotaur_enhance")
                    hp += float(it.get("hp_flat", 0.0)) * mult
                    hp_pct_bonus += float(it.get("hp_pct", 0.0)) * mult
                    atk_pct_bonus += (float(it.get("atk_pct", 0.0)) + float(it.get("hybrid_atk_pct", 0.0))) * mult
                    phys_atk_pct_bonus += float(it.get("phys_atk_pct", 0.0)) * mult
                    mag_atk_pct_bonus += float(it.get("mag_atk_pct", 0.0)) * mult
                    syn_aspd_pct += float(it.get("aspd_pct", 0.0)) * mult
                    base_def += float(it.get("def_flat", 0.0)) * mult
                    syn_shield_pct += float(it.get("shield_pct", 0.0)) * mult
                    init_mana += mana_cap_eff * float(it.get("start_mana_pct", 0.0)) * mult
                    mana_per_atk_bonus += float(it.get("mana_per_atk_bonus", 0.0)) * mult
                    crit_chance += float(it.get("crit_chance", 0.0)) * mult
                    crit_dmg_mult += float(it.get("crit_dmg_mult", 0.0)) * mult
                    lifesteal_pct += float(it.get("lifesteal_pct", 0.0)) * mult
                    dmg_inc_pct += float(it.get("dmg_inc_pct", 0.0)) * mult
                    if float(it.get("anti_heal_pct", 0.0)) > 0.0:
                        item_anti_heal_pct = min(0.75, max(item_anti_heal_pct, float(it["anti_heal_pct"]) * min(1.25, mult)))
                        item_anti_heal_ticks = max(item_anti_heal_ticks, int(it.get("anti_heal_ticks", 6)))
                    if float(it.get("armor_shred_pct", 0.0)) > 0.0:
                        item_armor_shred_pct = min(0.60, max(item_armor_shred_pct, float(it["armor_shred_pct"]) * min(1.25, mult)))
                        item_armor_shred_ticks = max(item_armor_shred_ticks, int(it.get("armor_shred_ticks", 6)))
                    if float(it.get("max_hp_burn_pct", 0.0)) > 0.0:
                        item_max_hp_burn_pct = min(0.12, item_max_hp_burn_pct + float(it["max_hp_burn_pct"]) * min(1.25, mult))
                    if float(it.get("revive_once_hp_pct", 0.0)) > 0.0:
                        item_revive_hp_pct = min(0.60, max(item_revive_hp_pct, float(it["revive_once_hp_pct"]) * min(1.25, mult)))
                    stag = str(it.get("special_tag", ""))
                    if stag == "ruby_cloak":
                        has_ruby_cloak = True
                        ruby_cloak_heal = float(it.get("marked_kill_heal_pct", 0.10))
                        ruby_cloak_revive = float(it.get("revive_hp_pct", 0.30))
                    elif stag == "ruby_scythe":
                        has_ruby_scythe = True
                        ruby_scythe_int = float(it.get("mark_proc_interval_s", 2.0))
                        ruby_scythe_scale = float(it.get("mark_proc_scale", 1.90))
                        ruby_scythe_rev_atk = float(it.get("on_cloak_revive_atk_pct", 0.45))
                    elif stag == "karina_twinblades":
                        has_karina_twinblades = True
                        karina_true_dmg_pct = max(karina_true_dmg_pct, float(it.get("true_dmg_max_hp_pct", 0.045)))
                        mechanics_triggered.add("cmd_karina_twinblades")
                    elif stag == "great_dragon_spear":
                        has_great_dragon_spear = True
                        spear_skill_dmg_pct += float(it.get("skill_dmg_pct", 0.20))
                        z_traits = int((team_cmd_cfg or {}).get("_runtime_zilong_traits", 0))
                        if z_traits > 0:
                            syn_aspd_pct += 0.10 * z_traits
                            dmg_inc_pct += 0.08 * z_traits
                            lifesteal_pct += 0.05 * z_traits
                        mechanics_triggered.add("cmd_zilong_spear")
                    elif stag == "luo_yi_essence_core":
                        has_essence_core = True
                        mana_per_atk_bonus += float(it.get("bonus_mana_per_atk", 4.0))
                        mechanics_triggered.add("cmd_luo_yi_core")
                    elif stag == "lunar_longbow":
                        has_lunar_longbow = True
                        lunar_longbow_volley_pct = max(lunar_longbow_volley_pct, float(it.get("volley_dmg_pct", 0.65)))
                        mechanics_triggered.add("cmd_miya_longbow")
                    elif stag == "battle_spell":
                        mechanics_triggered.add("battle_spell_active")
                        sp_aspd = 0.0
                        if isinstance(it.get("stage_aspd_pct"), dict):
                            sp_aspd = float(it["stage_aspd_pct"].get(str(stage_idx), 0.15))
                            syn_aspd_pct += sp_aspd
                        if isinstance(it.get("stage_dmg_inc_pct"), dict):
                            dmg_inc_pct += float(it["stage_dmg_inc_pct"].get(str(stage_idx), 0.20))
                        if bool(it.get("cc_immune", False)):
                            cc_immune = True
                        if float(it.get("low_hp_regen_pct_per_s", 0.0)) > 0.0:
                            low_hp_regen_pct = max(low_hp_regen_pct, float(it["low_hp_regen_pct_per_s"]))
                            low_hp_regen_sec = max(low_hp_regen_sec, float(it.get("low_hp_regen_seconds", 5.0)))
                        if stage_idx >= int(it.get("enhanced_stage", 2)):
                            atk_pct_bonus += float(it.get("enhanced_atk_pct", 0.0))
                            hp_pct_bonus += float(it.get("enhanced_hp_pct", 0.0))
                            base_def += float(it.get("enhanced_def_flat", 0.0))
                            mechanics_triggered.add("battle_spell_enhanced")
                        t_aspd_mult = float(it.get("team_aspd_aura_mult", 0.0))
                        t_shield_pct = float(it.get("team_shield_pct", 0.0))
                        if (t_aspd_mult > 0.0 and sp_aspd > 0.0) or t_shield_pct > 0.0:
                            item_team_auras.append((actor_idx, sp_aspd * t_aspd_mult, t_shield_pct))

        # Apply optional Commander Emblem passive stats (pre-match selection)
        if team_emblem_cfg:
            dmg_inc_pct += float(team_emblem_cfg.get("dmg_inc_pct", 0.0))
            dmg_red_pct += float(team_emblem_cfg.get("dmg_red_pct", 0.0))
            hp_pct_bonus += float(team_emblem_cfg.get("hp_pct", 0.0))
            hp_regen_per_sec += float(team_emblem_cfg.get("hp_regen_per_sec", 0.0))
            crit_chance += float(team_emblem_cfg.get("crit_chance", 0.0))
            syn_aspd_pct += float(team_emblem_cfg.get("aspd_pct", 0.0))
            lifesteal_pct += float(team_emblem_cfg.get("lifesteal_pct", 0.0))
            mechanics_triggered.add(f"emblem_{team_emblem_cfg.get('id', 'custom')}")

        # Apply optional hero-specific Go Go Card modifiers (v2.7.7)
        if team_hero_card_mods and inst.unit_id in team_hero_card_mods:
            hm = team_hero_card_mods[inst.unit_id]
            if isinstance(hm, dict):
                hp_pct_bonus += float(hm.get("hp_pct", 0.0)) + (
                    float(hm.get("hp_pct_3star", 0.0)) if inst.star >= 3 else 0.0
                )
                atk_pct_bonus += (
                    float(hm.get("atk_pct", 0.0))
                    + (float(hm.get("atk_pct_2star", 0.0)) if inst.star >= 2 else 0.0)
                    + (float(hm.get("atk_pct_3star", 0.0)) if inst.star >= 3 else 0.0)
                )
                syn_shield_pct += float(hm.get("shield_pct", 0.0)) + (
                    float(hm.get("shield_pct_3star", 0.0)) if inst.star >= 3 else 0.0
                )
                mechanics_triggered.add(f"card_hero_mod_{inst.unit_id}")

        # Apply optional synergy-scoped Go Go Card modifiers (v2.7.8)
        if team_synergy_card_mods:
            for sid in unit_syns:
                sm = team_synergy_card_mods.get(sid)
                if isinstance(sm, dict):
                    hp_pct_bonus += float(sm.get("hp_pct", 0.0))
                    atk_pct_bonus += float(sm.get("atk_pct", 0.0))
                    syn_aspd_pct += float(sm.get("aspd_pct", 0.0))
                    syn_shield_pct += float(sm.get("shield_pct", 0.0))
                    lifesteal_pct += float(sm.get("lifesteal_pct", 0.0))
                    mechanics_triggered.add(f"card_syn_mod_{sid}")

        hp *= max(0.25, 1.0 + team_hp_buff + hp_pct_bonus)
        physical_atk = phys_atk * max(0.25, 1.0 + team_atk_buff + atk_pct_bonus + phys_atk_pct_bonus)
        magic_atk = mag_atk * max(0.25, 1.0 + team_atk_buff + atk_pct_bonus + mag_atk_pct_bonus)
        atk = max(physical_atk, magic_atk)
        aspd *= max(0.25, 1.0 + aspd_bonus + syn_aspd_pct)
        lifesteal_pct += team_lifesteal_buff
        syn_shield_pct += team_shield_buff
        init_shield = hp * syn_shield_pct if syn_shield_pct > 0.0 else 0.0

        has_backline = any(s in backline_roles for s in unit_syns)
        skill_eff = dict(raw_u.get("skill_effect", {"kind": "single_burst", "scale": 1.65}))
        adj_buff = raw_u.get("start_adjacent_buff")
        actors.append(
            CombatActor(
                team=team,
                unit_id=inst.unit_id,
                star=inst.star,
                row=r,
                col=c,
                hp=hp,
                max_hp=hp,
                atk=atk,
                physical_atk=physical_atk,
                magic_atk=magic_atk,
                aspd=min(5.0, max(0.2, aspd)),
                arange=max(1, udef.attack_range),
                defense=max(0.0, base_def),
                mana=min(mana_cap_eff, max(0.0, init_mana)),
                mana_cap=mana_cap_eff,
                backline_access=has_backline,
                skill_effect=skill_eff,
                synergies=unit_syns,
                bonus_synergies=bonus_syns_set,
                lifesteal_pct=min(0.8, max(0.0, lifesteal_pct)),
                shield_hp=init_shield,
                crit_chance=min(1.0, max(0.0, crit_chance)),
                crit_dmg_mult=max(0.0, crit_dmg_mult),
                pen_flat=max(0.0, pen_flat),
                basic_atk_dmg_pct=max(0.0, basic_atk_dmg_pct),
                double_hit_chance=min(0.95, max(0.0, double_hit_chance)),
                mana_per_sec=max(0.0, mana_per_sec),
                mana_per_atk_bonus=max(0.0, mana_per_atk_bonus),
                dmg_inc_pct=max(0.0, dmg_inc_pct),
                dmg_red_pct=min(0.85, max(0.0, dmg_red_pct)),
                early_def_bonus=max(0.0, early_def_bonus),
                early_def_seconds=max(0.0, early_def_sec),
                low_hp_warp_cfg=low_hp_warp_cfg,
                kill_stack_cfg=kill_stack_cfg,
                mark_amp_cfg=mark_amp_cfg,
                cast_resource_per_cast=cast_res_per_cast,
                has_ruby_cloak=has_ruby_cloak,
                ruby_cloak_heal_pct=ruby_cloak_heal,
                ruby_cloak_revive_pct=ruby_cloak_revive,
                has_ruby_scythe=has_ruby_scythe,
                ruby_scythe_interval_s=ruby_scythe_int,
                ruby_scythe_scale=ruby_scythe_scale,
                ruby_scythe_revive_atk_pct=ruby_scythe_rev_atk,
                cc_immune=cc_immune,
                hp_regen_per_sec=hp_regen_per_sec,
                low_hp_regen_pct_per_s=low_hp_regen_pct,
                low_hp_regen_ticks_left=int(round(low_hp_regen_sec / 0.5)) if low_hp_regen_sec > 0.0 else 0,
                item_anti_heal_pct=item_anti_heal_pct,
                item_anti_heal_ticks=item_anti_heal_ticks,
                item_armor_shred_pct=item_armor_shred_pct,
                item_armor_shred_ticks=item_armor_shred_ticks,
                item_max_hp_burn_pct=item_max_hp_burn_pct,
                item_revive_hp_pct=item_revive_hp_pct,
                start_adjacent_buff=dict(adj_buff) if isinstance(adj_buff, dict) else None,
                has_karina_twinblades=has_karina_twinblades,
                karina_true_dmg_pct=karina_true_dmg_pct,
                has_great_dragon_spear=has_great_dragon_spear,
                spear_skill_dmg_pct=spear_skill_dmg_pct,
                has_essence_core=has_essence_core,
                has_lunar_longbow=has_lunar_longbow,
                lunar_longbow_volley_pct=lunar_longbow_volley_pct,
            )
        )

    # Apply deferred item/Battle Spell team auras (e.g., Water Inspire ASPD aura, Water Aegis team shield)
    if item_team_auras and actors:
        mechanics_triggered.add("battle_spell_team_aura")
        for bearer_idx, t_aspd_bonus, t_shield_pct in item_team_auras:
            for j, ally in enumerate(actors):
                if j == bearer_idx:
                    continue
                if t_aspd_bonus > 0.0:
                    ally.aspd = min(5.0, max(0.2, ally.aspd * (1.0 + t_aspd_bonus)))
                if t_shield_pct > 0.0:
                    ally.shield_hp += ally.max_hp * t_shield_pct

    # Board-level team synergy mechanics (config-driven)
    for sid, tm in active_tier_mods.items():
        syn_actors = [a for a in actors if sid in a.synergies]
        if not syn_actors:
            continue

        # 1. Mount pair inheritance (e.g., Frostrider)
        mpi = tm.get("mount_pair_inheritance")
        if isinstance(mpi, dict):
            mount_ids = set(str(x) for x in mpi.get("mount_unit_ids", []))
            hp_inh = float(mpi.get("hp_inherit_pct", 0.0))
            atk_inh = float(mpi.get("atk_inherit_pct", 0.0))
            mounts = sorted(
                [a for a in syn_actors if a.unit_id in mount_ids],
                key=lambda a: (a.star, a.max_hp),
                reverse=True,
            )
            riders = sorted(
                [a for a in syn_actors if a.unit_id not in mount_ids],
                key=lambda a: (a.star, a.atk),
                reverse=True,
            )
            if mounts and riders:
                for idx_r, rider in enumerate(riders):
                    mount = mounts[idx_r % len(mounts)]
                    bonus_hp = mount.max_hp * hp_inh
                    bonus_atk = mount.atk * atk_inh
                    rider.max_hp += bonus_hp
                    rider.hp += bonus_hp
                    rider.physical_atk += bonus_atk
                    rider.magic_atk += bonus_atk
                    rider.atk = max(rider.physical_atk, rider.magic_atk)
                mechanics_triggered.add("mount_pair_inheritance")

        # 2. Super Mecha promotion & trait inheritance (e.g., Titan)
        mcb = tm.get("mecha_carry_buff")
        if isinstance(mcb, dict):
            all_mecha = bool(mcb.get("all_mecha", False))
            m_dmg_inc = float(mcb.get("mecha_dmg_inc", 0.0))
            m_dmg_red = float(mcb.get("mecha_dmg_red", 0.0))
            m_hp_pct = float(mcb.get("mecha_hp_pct", 0.0))

            # Aggregate traits from all synergy heroes on the board
            sm = active_special_mechs.get(sid, {})
            traits_table = sm.get("mecha_traits_by_unit_id", {}) if isinstance(sm, dict) else {}
            merged_traits: Dict[str, Any] = {}
            if isinstance(traits_table, dict):
                for a in syn_actors:
                    t_entry = traits_table.get(a.unit_id)
                    if isinstance(t_entry, dict):
                        for tk, tv in t_entry.items():
                            if isinstance(tv, bool):
                                merged_traits[tk] = bool(merged_traits.get(tk, False) or tv)
                            elif isinstance(tv, (int, float)):
                                merged_traits[tk] = max(float(merged_traits.get(tk, 0.0)), float(tv))

            if all_mecha:
                mecha_targets = syn_actors
            else:
                mecha_targets = [max(syn_actors, key=lambda a: (a.star, a.max_hp, a.atk))]
            for mt in mecha_targets:
                mt.is_super_mecha = True
                mt.dmg_inc_pct += m_dmg_inc
                mt.dmg_red_pct = min(0.85, mt.dmg_red_pct + m_dmg_red)
                if m_hp_pct > 0.0:
                    mt.max_hp *= (1.0 + m_hp_pct)
                    mt.hp = mt.max_hp
                mt.mecha_traits.update(merged_traits)
            mechanics_triggered.add("mecha_carry_buff")

        # 3. Fan aura (e.g., Starbelle — include Fan itself when include_fan=true)
        fan_cfg = tm.get("fan_aura")
        if isinstance(fan_cfg, dict) and actors:
            share_pct = float(fan_cfg.get("fan_atk_share_pct", 0.0))
            include_fan = bool(fan_cfg.get("include_fan", False))
            if share_pct > 0.0:
                fan = max(actors, key=lambda a: a.atk)
                bonus_atk = fan.atk * share_pct
                targets = list(syn_actors)
                if include_fan and fan not in targets:
                    targets.append(fan)
                    fan.defense += float(tm.get("bonus_def", 0.0))
                for a in targets:
                    a.physical_atk += bonus_atk
                    a.magic_atk += bonus_atk
                    a.atk = max(a.physical_atk, a.magic_atk)
                mechanics_triggered.add("fan_aura")

    # 4. Tier-11 Alpha +1 Star combat boost (config-driven via special_mechanics.tier_11_alpha_star_bonus)
    for sid, sm in active_special_mechs.items():
        sdef = syn_map.get(sid)
        if sdef and sm.get("tier_11_alpha_star_bonus", 0) and syn_counts.get(sid, 0) >= max(sdef.thresholds):
            alpha_uid = str(sm.get("alpha_unit_id", "alpha"))
            alphas = [a for a in actors if a.unit_id == alpha_uid]
            if alphas:
                top_a = max(alphas, key=lambda a: (a.star, a.max_hp))
                top_a.max_hp *= 1.5
                top_a.hp = top_a.max_hp
                top_a.physical_atk *= 1.5
                top_a.magic_atk *= 1.5
                top_a.atk = max(top_a.physical_atk, top_a.magic_atk)
                mechanics_triggered.add("spectre_tier11_alpha_boost")

    # 5. Commander combat-start builds & summons (config-driven via team_cmd_cfg.skill_type)
    if team_cmd_cfg and actors:
        cmd_st = str(team_cmd_cfg.get("skill_type", ""))
        if cmd_st == "umbrella_low_hp_shield":
            carrier = max(actors, key=lambda a: (a.star, a.atk, -a.defense))
            carrier.umbrella_hp_thresh = float(team_cmd_cfg.get("combat_umbrella_hp_threshold", 0.50))
            carrier.umbrella_shield_pct = float(team_cmd_cfg.get("combat_umbrella_shield_pct", 1.35))
        elif cmd_st == "combat_dueling_ring":
            duelist = max(actors, key=lambda a: (a.star, a.atk))
            duelist.aspd = min(5.0, duelist.aspd * (1.0 + float(team_cmd_cfg.get("duel_aspd_bonus_pct", 1.0))))
            mechanics_triggered.add("cmd_ling_duel_ring")
        elif cmd_st in ("passive_odette_blessing", "passive_faction_emblem_buff"):
            chosen_syn = str(team_cmd_cfg.get("_runtime_odette_synergy", ""))
            syn_c = syn_counts.get(chosen_syn, 0) if chosen_syn else 0
            per_cnt_atk = float(team_cmd_cfg.get("atk_pct_per_count", 0.025))
            per_cnt_hp = float(team_cmd_cfg.get("hp_pct_per_count", 0.025))
            atk_b = float(team_cmd_cfg.get("ally_atk_pct", 0.08)) + per_cnt_atk * syn_c
            hp_b = float(team_cmd_cfg.get("ally_hp_pct", 0.08)) + per_cnt_hp * syn_c
            buffed = False
            for a in actors:
                if not chosen_syn or chosen_syn in a.synergies:
                    a.physical_atk *= (1.0 + atk_b)
                    a.magic_atk *= (1.0 + atk_b)
                    a.atk = max(a.physical_atk, a.magic_atk)
                    a.max_hp *= (1.0 + hp_b)
                    a.hp = a.max_hp
                    buffed = True
            if buffed:
                mechanics_triggered.add("cmd_odette_blessing")
        elif cmd_st in ("passive_einherjar_synergy", "passive_role_synergy_buff"):
            ein_aspd = float(team_cmd_cfg.get("einherjar_aspd_pct", 0.16))
            ein_sh = float(team_cmd_cfg.get("einherjar_shield_pct", 0.12))
            for a in actors:
                a.aspd = min(5.0, a.aspd * (1.0 + ein_aspd))
                a.shield_hp += a.max_hp * ein_sh
            mechanics_triggered.add("cmd_freya_einherjar")
        elif cmd_st == "passive_alarm_chest":
            chest_hp = float(team_cmd_cfg.get("_runtime_diggie_chest_hp", 950.0 + stage_idx * 450.0))
            chest_aoe = float(team_cmd_cfg.get("chest_death_aoe_dmg", 260.0 + stage_idx * 120.0))
            used_pos = {(a.row, a.col) for a in actors}
            front_r = 3 if team == 1 else 2
            spawn_pos = next(((front_r, cc) for cc in (3, 2, 4, 1, 5, 0, 6) if (front_r, cc) not in used_pos), None)
            if spawn_pos is not None:
                actors.append(
                    CombatActor(
                        team=team,
                        unit_id="diggie_alarm_chest",
                        star=1,
                        row=spawn_pos[0],
                        col=spawn_pos[1],
                        hp=chest_hp,
                        max_hp=chest_hp,
                        atk=80.0,
                        physical_atk=80.0,
                        magic_atk=80.0,
                        aspd=0.5,
                        arange=1,
                        defense=35.0,
                        mana=0.0,
                        mana_cap=100.0,
                        backline_access=False,
                        skill_effect={"kind": "shield", "scale": 0.0, "shield_pct": 0.15},
                        is_summon=True,
                        summon_death_aoe_dmg=chest_aoe,
                    )
                )
                mechanics_triggered.add("cmd_diggie_chest")
        elif cmd_st == "active_sacred_beast_altar":
            beast_hp = float(team_cmd_cfg.get("_runtime_lukas_beast_hp", 1100.0 + stage_idx * 550.0))
            beast_atk = float(team_cmd_cfg.get("_runtime_lukas_beast_atk", 130.0 + stage_idx * 65.0))
            used_pos = {(a.row, a.col) for a in actors}
            front_r = 3 if team == 1 else 2
            spawn_pos = next(((front_r, cc) for cc in (3, 2, 4, 1, 5, 0, 6) if (front_r, cc) not in used_pos), None)
            if spawn_pos is not None:
                actors.append(
                    CombatActor(
                        team=team,
                        unit_id="lukas_sacred_beast",
                        star=1,
                        row=spawn_pos[0],
                        col=spawn_pos[1],
                        hp=beast_hp,
                        max_hp=beast_hp,
                        atk=beast_atk,
                        physical_atk=beast_atk,
                        magic_atk=beast_atk,
                        aspd=0.9,
                        arange=1,
                        defense=40.0,
                        mana=0.0,
                        mana_cap=80.0,
                        backline_access=False,
                        skill_effect={"kind": "aoe_dmg", "scale": 1.6, "max_targets": 3, "damage_type": "physical", "scaling_stat": "physical_atk"},
                        is_summon=True,
                    )
                )
                mechanics_triggered.add("cmd_lukas_beast")

    return actors, active_tier_mods


def _round_base_damage(round_num: int, config: MCGGConfig) -> int:
    table = config.combat.get("round_base_dmg_table", {})
    if round_num <= 4:
        return int(table.get("I-2_to_I-4", 3))
    if round_num <= 8:
        return int(table.get("II-1_to_II-4", 5))
    if round_num <= 11:
        return int(table.get("II-5_to_II-6", 6))
    if round_num <= 14:
        return int(table.get("III-1_to_III-3", 7))
    if round_num <= 18:
        return int(table.get("III-4_to_III-6", 11))
    if round_num <= 21:
        return int(table.get("IV-1_to_IV-3", 13))
    if round_num <= 25:
        return int(table.get("IV-4_to_IV-6", 14))
    return int(table.get("V-1_to_V-5", 15))


def _has_collision(actors: List[CombatActor]) -> bool:
    seen: Set[Tuple[int, int]] = set()
    for a in actors:
        if a.hp > 0:
            pos = (a.row, a.col)
            if pos in seen:
                return True
            seen.add(pos)
    return False


def _pick_unoccupied_backline_tile(
    act: CombatActor,
    occupied: Set[Tuple[int, int]],
    total_rows: int,
    cols: int,
) -> Optional[Tuple[int, int]]:
    """Find closest unoccupied back-row tile on the enemy half."""
    row_candidates = [total_rows - 1, total_rows - 2, total_rows - 3] if act.team == 0 else [0, 1, 2]
    col_order = sorted(range(cols), key=lambda c: (abs(c - act.col), c))
    for r in row_candidates:
        if 0 <= r < total_rows:
            for c in col_order:
                if (r, c) not in occupied:
                    return (r, c)
    return None


def _pick_safest_own_backline_tile(
    act: CombatActor,
    enemies: List[CombatActor],
    occupied: Set[Tuple[int, int]],
    total_rows: int,
    cols: int,
) -> Optional[Tuple[int, int]]:
    """Find safest unoccupied tile on the actor's own back rows (for low-HP warp)."""
    own_rows = [0, 1, 2] if act.team == 0 else [total_rows - 1, total_rows - 2, total_rows - 3]
    best_tile: Optional[Tuple[int, int]] = None
    best_score = -1.0
    for r in own_rows:
        if not (0 <= r < total_rows):
            continue
        for c in range(cols):
            if (r, c) in occupied:
                continue
            if enemies:
                min_dist = min(abs(e.row - r) + abs(e.col - c) for e in enemies)
            else:
                min_dist = 10
            # Prefer farthest back row slightly as tie-breaker
            back_pref = (2 - r) * 0.1 if act.team == 0 else (r - (total_rows - 3)) * 0.1
            score = float(min_dist) + back_pref
            if score > best_score:
                best_score = score
                best_tile = (r, c)
    return best_tile


def _pick_step_tile(
    act: CombatActor,
    target: CombatActor,
    occupied: Set[Tuple[int, int]],
    total_rows: int,
    cols: int,
) -> Optional[Tuple[int, int]]:
    """Pick an adjacent unoccupied tile closest to target, allowing lateral/diagonal sidestepping around blockers."""
    cur_cheb = max(abs(target.row - act.row), abs(target.col - act.col))
    cur_manh = abs(target.row - act.row) + abs(target.col - act.col)
    cur_key = (cur_cheb, cur_manh)

    strictly_closer: List[Tuple[Tuple[int, int], Tuple[int, int]]] = []
    sidestep_cands: List[Tuple[Tuple[int, int, int], Tuple[int, int]]] = []

    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            if dr == 0 and dc == 0:
                continue
            nr = act.row + dr
            nc = act.col + dc
            if 0 <= nr < total_rows and 0 <= nc < cols and (nr, nc) not in occupied:
                cand_cheb = max(abs(target.row - nr), abs(target.col - nc))
                cand_manh = abs(target.row - nr) + abs(target.col - nc)
                cand_key = (cand_cheb, cand_manh)
                if cand_key < cur_key:
                    strictly_closer.append((cand_key, (nr, nc)))
                elif cand_cheb <= cur_cheb:
                    revisit_pen = 1 if (act.last_pos is not None and (nr, nc) == act.last_pos) else 0
                    sidestep_cands.append(((revisit_pen, cand_cheb, cand_manh), (nr, nc)))

    if strictly_closer:
        strictly_closer.sort(key=lambda item: item[0])
        return strictly_closer[0][1]
    if sidestep_cands:
        sidestep_cands.sort(key=lambda item: item[0])
        return sidestep_cands[0][1]
    return None


def _apply_start_of_combat_mechanics(
    team_actors: List[CombatActor],
    enemy_actors: List[CombatActor],
    team_tier_mods: Dict[str, Dict[str, Any]],
    mechanics_triggered: Set[str],
) -> None:
    """Apply config-driven start-of-combat triggers (column gusts, Super Mecha nearby stun)."""
    for sid, tm in team_tier_mods.items():
        gust = tm.get("column_gust_on_start")
        if isinstance(gust, dict):
            gust_cols = {a.col for a in team_actors if sid in a.synergies}
            if gust_cols:
                aspd_pct = float(gust.get("aspd_pct", 0.0))
                stun_ticks = int(gust.get("enemy_stun_ticks", 0))
                for a in team_actors:
                    if a.col in gust_cols and aspd_pct > 0.0:
                        a.aspd = min(5.0, a.aspd * (1.0 + aspd_pct))
                for e in enemy_actors:
                    if e.col in gust_cols and stun_ticks > 0:
                        e.stun_ticks_left = max(e.stun_ticks_left, stun_ticks)
                mechanics_triggered.add("column_gust_on_start")

        # Ultra-Synergy 10-Starbelle 3-beam start-of-combat sweep (config-driven)
        beam = tm.get("tier10_beam_sweep")
        if isinstance(beam, dict) and enemy_actors:
            atk_red = float(beam.get("enemy_atk_red_pct", 0.45))
            true_pct = float(beam.get("true_dmg_max_hp_pct", 0.60))
            for e in enemy_actors:
                mult_red = max(0.15, 1.0 - atk_red)
                e.physical_atk *= mult_red
                e.magic_atk *= mult_red
                e.atk = max(e.physical_atk, e.magic_atk)
                e.hp -= e.max_hp * true_pct
            mechanics_triggered.add("ultra_starbelle_beams")

    for act in team_actors:
        nearby_stun = int(act.mecha_traits.get("nearby_stun_ticks", 0))
        if nearby_stun > 0:
            hit_any = False
            for e in enemy_actors:
                if max(abs(e.row - act.row), abs(e.col - act.col)) <= 2:
                    e.stun_ticks_left = max(e.stun_ticks_left, nearby_stun)
                    hit_any = True
            if hit_any:
                mechanics_triggered.add("mecha_nearby_stun")

        # Unit start-of-combat adjacent ally buffs (e.g., Grock, Jaw, Vale, Miya)
        adj_cfg = act.start_adjacent_buff
        if isinstance(adj_cfg, dict):
            pattern = str(adj_cfg.get("pattern", "adjacent")).lower()
            sh_pct = float(adj_cfg.get("shield_pct", 0.0))
            sh_flat = float(adj_cfg.get("shield_flat", 0.0))
            atk_p = float(adj_cfg.get("atk_pct", 0.0))
            aspd_p = float(adj_cfg.get("aspd_pct", 0.0))
            def_f = float(adj_cfg.get("def_flat", 0.0))
            mana_b = float(adj_cfg.get("mana_bonus", adj_cfg.get("mana_flat", 0.0)))
            include_self = bool(adj_cfg.get("include_self", False))
            buffed_any = False
            for ally in team_actors:
                if ally is act and not include_self:
                    continue
                if ally is not act:
                    if pattern == "same_row":
                        if ally.row != act.row or abs(ally.col - act.col) != 1:
                            continue
                    else:
                        if max(abs(ally.row - act.row), abs(ally.col - act.col)) > 1:
                            continue
                if sh_pct > 0.0:
                    ally.shield_hp += ally.max_hp * sh_pct
                if sh_flat > 0.0:
                    ally.shield_hp += sh_flat
                if atk_p > 0.0:
                    ally.physical_atk *= (1.0 + atk_p)
                    ally.magic_atk *= (1.0 + atk_p)
                    ally.atk = max(ally.physical_atk, ally.magic_atk)
                if aspd_p > 0.0:
                    ally.aspd = min(5.0, ally.aspd * (1.0 + aspd_p))
                if def_f > 0.0:
                    ally.defense += def_f
                if mana_b > 0.0:
                    ally.mana = min(ally.mana_cap, ally.mana + mana_b)
                buffed_any = True
            if buffed_any:
                mechanics_triggered.add("start_adjacent_buff")


def resolve_spatial_combat_detailed(
    player_board: List[UnitInstance],
    opponent_board: List[UnitInstance],
    round_num: int,
    config: MCGGConfig,
    rng: random.Random,
    match_bonus_synergies: Dict[str, List[str]],
    player_hp_buff: float = 0.0,
    player_atk_buff: float = 0.0,
    player_aspd_buff: float = 0.0,
    opponent_hp_buff: float = 0.0,
    opponent_atk_buff: float = 0.0,
    opponent_aspd_buff: float = 0.0,
    player_echo_energy: int = 0,
    opponent_echo_energy: int = 0,
    player_cmd_cfg: Optional[Dict[str, Any]] = None,
    opponent_cmd_cfg: Optional[Dict[str, Any]] = None,
    player_emblem_cfg: Optional[Dict[str, Any]] = None,
    opponent_emblem_cfg: Optional[Dict[str, Any]] = None,
    player_lifesteal_buff: float = 0.0,
    player_shield_buff: float = 0.0,
    opponent_lifesteal_buff: float = 0.0,
    opponent_shield_buff: float = 0.0,
    player_hero_card_mods: Optional[Dict[str, Dict[str, float]]] = None,
    opponent_hero_card_mods: Optional[Dict[str, Dict[str, float]]] = None,
    player_synergy_card_mods: Optional[Dict[str, Dict[str, float]]] = None,
    opponent_synergy_card_mods: Optional[Dict[str, Dict[str, float]]] = None,
) -> Dict[str, Any]:
    """Simulate collision-free 7x6 grid combat and return full outcome details."""
    base_dmg = _round_base_damage(round_num, config)
    if not player_board and not opponent_board:
        return {
            "player_won": True,
            "player_damage": 0,
            "opponent_damage": base_dmg,
            "collision_detected": False,
            "player_survivors": 0,
            "opponent_survivors": 0,
            "player_cast_resource": 0,
            "opponent_cast_resource": 0,
            "player_commander_dmg": 0.0,
            "opponent_commander_dmg": 0.0,
            "player_enemy_kills": 0,
            "opponent_enemy_kills": 0,
            "mechanics_triggered": [],
        "combat_backend": "python",
            "combat_backend": "python",
        }
    if not player_board:
        return {
            "player_won": False,
            "player_damage": base_dmg + sum(u.star for u in opponent_board),
            "opponent_damage": 0,
            "collision_detected": False,
            "player_survivors": 0,
            "opponent_survivors": len(opponent_board),
            "player_cast_resource": 0,
            "opponent_cast_resource": 0,
            "player_commander_dmg": 0.0,
            "opponent_commander_dmg": 0.0,
            "player_enemy_kills": 0,
            "opponent_enemy_kills": 0,
            "mechanics_triggered": [],
        "combat_backend": "python",
            "combat_backend": "python",
        }
    if not opponent_board:
        return {
            "player_won": True,
            "player_damage": 0,
            "opponent_damage": base_dmg + sum(u.star for u in player_board),
            "collision_detected": False,
            "player_survivors": len(player_board),
            "opponent_survivors": 0,
            "player_cast_resource": 0,
            "opponent_cast_resource": 0,
            "player_commander_dmg": 0.0,
            "opponent_commander_dmg": 0.0,
            "player_enemy_kills": 0,
            "opponent_enemy_kills": 0,
            "mechanics_triggered": [],
        "combat_backend": "python",
            "combat_backend": "python",
        }

    sc_cfg = config.raw.get("spatial_combat", {})
    max_ticks = int(sc_cfg.get("max_ticks", 60))
    dt = float(sc_cfg.get("tick_seconds", 0.5))
    max_attacks_per_tick = max(1, int(sc_cfg.get("max_attacks_per_tick", 6)))
    mana_per_atk = float(sc_cfg.get("mana_per_attack", 10.0))
    mana_per_hit_taken = float(sc_cfg.get("mana_per_hit_taken", 2.0))
    skill_mult = float(sc_cfg.get("skill_damage_multiplier", 1.65))
    def_const = float(config.combat.get("defense_constant", 120.0))
    total_rows = int(config.board.get("full_board_rows", 6))
    cols = int(config.board.get("full_board_cols", config.board.get("cols", 7)))

    mechanics_triggered: Set[str] = set()
    p_actors, p_tier_mods = _build_actors(
        player_board, 0, config, match_bonus_synergies,
        player_hp_buff, player_atk_buff, player_aspd_buff,
        player_echo_energy, mechanics_triggered,
        team_cmd_cfg=player_cmd_cfg,
        round_num=round_num,
        team_emblem_cfg=player_emblem_cfg,
        team_lifesteal_buff=player_lifesteal_buff,
        team_shield_buff=player_shield_buff,
        team_hero_card_mods=player_hero_card_mods,
        team_synergy_card_mods=player_synergy_card_mods,
    )
    e_actors, e_tier_mods = _build_actors(
        opponent_board, 1, config, match_bonus_synergies,
        opponent_hp_buff, opponent_atk_buff, opponent_aspd_buff,
        opponent_echo_energy, mechanics_triggered,
        team_cmd_cfg=opponent_cmd_cfg,
        round_num=round_num,
        team_emblem_cfg=opponent_emblem_cfg,
        team_lifesteal_buff=opponent_lifesteal_buff,
        team_shield_buff=opponent_shield_buff,
        team_hero_card_mods=opponent_hero_card_mods,
        team_synergy_card_mods=opponent_synergy_card_mods,
    )
    all_actors = p_actors + e_actors
    actor_idx_map = {id(a): idx for idx, a in enumerate(all_actors)}

    occupied: Set[Tuple[int, int]] = {(a.row, a.col) for a in all_actors if a.hp > 0}
    collision_detected = _has_collision(all_actors)

    # Backline-access units leap to an unoccupied opposite back-row tile at start of combat
    for act in all_actors:
        if act.backline_access:
            occupied.discard((act.row, act.col))
            dest = _pick_unoccupied_backline_tile(act, occupied, total_rows, cols)
            if dest is not None:
                act.row, act.col = dest
            occupied.add((act.row, act.col))

    # Start-of-combat triggers (column gusts & Super Mecha nearby stun)
    _apply_start_of_combat_mechanics(p_actors, e_actors, p_tier_mods, mechanics_triggered)
    _apply_start_of_combat_mechanics(e_actors, p_actors, e_tier_mods, mechanics_triggered)

    if _has_collision(all_actors):
        collision_detected = True

    team_cast_resource = [0, 0]
    team_cmd_dmg = [0.0, 0.0]
    team_enemy_kills = [0, 0]
    cmd_cfgs = [player_cmd_cfg or {}, opponent_cmd_cfg or {}]
    layla_timers = [0.0, 0.0]
    angela_timers = [0.0, 0.0]
    miya_attack_counters = [0, 0]
    rain_timers = [0.0, 0.0]
    team_rain_cfgs = [
        next((tm["tier10_elemental_rain"] for tm in p_tier_mods.values() if isinstance(tm.get("tier10_elemental_rain"), dict)), None),
        next((tm["tier10_elemental_rain"] for tm in e_tier_mods.values() if isinstance(tm.get("tier10_elemental_rain"), dict)), None),
    ]
    wanwan_triggered = [False, False]
    stage_idx = 1 if round_num <= 4 else (2 if round_num <= 11 else (3 if round_num <= 18 else (4 if round_num <= 25 else 5)))

    # Johnson start-of-combat charge stun & damage (config-driven via active_johnny_recruit)
    for t_idx in (0, 1):
        t_cmd = cmd_cfgs[t_idx]
        if str(t_cmd.get("skill_type", "")) == "active_johnny_recruit" and bool(t_cmd.get("_runtime_johnny_recruited", False)):
            opp_front = [a for a in (e_actors if t_idx == 0 else p_actors) if a.hp > 0]
            if opp_front:
                opp_front.sort(key=lambda e: e.row if t_idx == 0 else -e.row)
                for target_j in opp_front[:2]:
                    target_j.stun_ticks_left = max(target_j.stun_ticks_left, int(t_cmd.get("charge_stun_ticks", 3)))
                    target_j.hp -= float(t_cmd.get("charge_base_dmg", 250.0)) * (1.0 + 0.25 * stage_idx)
                    if target_j.hp <= 0:
                        occupied.discard((target_j.row, target_j.col))
                        team_enemy_kills[t_idx] += 1
                mechanics_triggered.add("cmd_johnson_charge")

    requested_backend = str(sc_cfg.get("backend", "auto")).strip().lower()
    has_team_periodic_hooks = (
        any(rc is not None for rc in team_rain_cfgs)
        or any(
            str((cfg_t or {}).get("skill_type", ""))
            in (
                "combat_hologram_laser",
                "combat_love_protection",
                "passive_mana_shield_pulse",
                "combat_tiger_pounce",
                "combat_lunar_longbow",
                "passive_archer_volley",
            )
            for cfg_t in cmd_cfgs
        )
    )
    if requested_backend in ("numba", "auto", "soa_python") and not has_team_periodic_hooks:
        from src.combat_sim_fast import resolve_spatial_combat_backend, run_spatial_combat_soa

        eff_backend = (
            "python"
            if requested_backend == "soa_python"
            else resolve_spatial_combat_backend(requested_backend, warn_fallback=True)
        )
        if eff_backend == "numba" or requested_backend == "soa_python":
            soa_res = run_spatial_combat_soa(
                actors=all_actors,
                max_ticks=max_ticks,
                dt=dt,
                max_attacks_per_tick=max_attacks_per_tick,
                mana_per_atk=mana_per_atk,
                mana_per_hit_taken=mana_per_hit_taken,
                skill_mult=skill_mult,
                def_const=def_const,
                total_rows=total_rows,
                cols=cols,
                base_dmg=base_dmg,
                rng=rng,
                backend=eff_backend,
                collision_detected=collision_detected,
            )
            soa_res["player_enemy_kills"] = int(soa_res["player_enemy_kills"]) + int(team_enemy_kills[0])
            soa_res["opponent_enemy_kills"] = int(soa_res["opponent_enemy_kills"]) + int(team_enemy_kills[1])
            mechanics_triggered.update(soa_res.get("mechanics_triggered", []))
            soa_res["mechanics_triggered"] = sorted(mechanics_triggered)
            return soa_res

    in_overtime: bool = False

    def _heal_actor(actor: CombatActor, raw_heal: float) -> None:
        if actor.hp <= 0 or raw_heal <= 0.0:
            return
        eff_heal = raw_heal * (0.50 if in_overtime else 1.0)
        if actor.anti_heal_ticks_left > 0 and actor.anti_heal_debuff_pct > 0.0:
            eff_heal *= max(0.0, 1.0 - actor.anti_heal_debuff_pct)
            mechanics_triggered.add("item_anti_heal")
        actor.hp = min(actor.max_hp, actor.hp + eff_heal)

    def _apply_commander_damage(team_idx: int, defender: CombatActor, raw_dmg: float, elapsed_s: float) -> float:
        if defender.hp <= 0 or defender.invuln_ticks_left > 0:
            return 0.0
        eff_def = defender.defense
        if defender.early_def_bonus > 0.0 and elapsed_s <= defender.early_def_seconds:
            eff_def += defender.early_def_bonus
        if defender.armor_shred_ticks_left > 0 and defender.armor_shred_debuff_pct > 0.0:
            eff_def = max(0.0, eff_def * (1.0 - defender.armor_shred_debuff_pct))
            mechanics_triggered.add("item_armor_shred")
        dmg = raw_dmg * max(0.15, 1.0 - defender.dmg_red_pct) * (def_const / (def_const + eff_def))
        dealt = dmg
        if defender.shield_hp > 0:
            absorbed = min(defender.shield_hp, dmg)
            defender.shield_hp -= absorbed
            dmg -= absorbed
        defender.hp -= dmg
        team_cmd_dmg[team_idx] += dealt
        if (
            defender.umbrella_shield_pct > 0.0
            and not defender.umbrella_used
            and (defender.hp / max(1.0, defender.max_hp)) <= defender.umbrella_hp_thresh
        ):
            defender.umbrella_used = True
            saved_lethal = defender.hp <= 0.0
            if saved_lethal:
                defender.hp = 1.0
            defender.shield_hp += defender.max_hp * defender.umbrella_shield_pct
            mechanics_triggered.add("cmd_kagura_umbrella")
            if saved_lethal:
                return dealt
        if defender.hp <= 0:
            if defender.has_ruby_cloak and not defender.ruby_cloak_revived:
                defender.ruby_cloak_revived = True
                defender.hp = max(1.0, defender.max_hp * defender.ruby_cloak_revive_pct)
                mechanics_triggered.add("cmd_ruby_revive")
                allies = p_actors if defender.team == 0 else e_actors
                for ally in allies:
                    if ally.hp > 0 and ally.has_ruby_scythe:
                        mult_r = 1.0 + ally.ruby_scythe_revive_atk_pct
                        ally.physical_atk *= mult_r
                        ally.magic_atk *= mult_r
                        ally.atk = max(ally.physical_atk, ally.magic_atk)
                return dealt
            if defender.item_revive_hp_pct > 0.0 and not defender.item_revived:
                defender.item_revived = True
                defender.hp = max(1.0, defender.max_hp * defender.item_revive_hp_pct)
                defender.invuln_ticks_left = max(defender.invuln_ticks_left, 2)
                mechanics_triggered.add("item_revive_once")
                return dealt
            occupied.discard((defender.row, defender.col))
            team_enemy_kills[team_idx] += 1
        return dealt

    def _apply_damage(
        attacker: CombatActor,
        defender: CombatActor,
        raw_dmg: float,
        elapsed_s: float,
        allow_followup: bool = True,
        damage_type: str = "physical",
    ) -> None:
        if defender.hp <= 0:
            return
        if defender.invuln_ticks_left > 0:
            return

        # Apply attacker's on-hit core item debuffs (anti-heal & armor shred)
        if attacker.item_anti_heal_pct > 0.0:
            defender.anti_heal_debuff_pct = max(defender.anti_heal_debuff_pct, attacker.item_anti_heal_pct)
            defender.anti_heal_ticks_left = max(defender.anti_heal_ticks_left, attacker.item_anti_heal_ticks)
            mechanics_triggered.add("item_anti_heal")
        if attacker.item_armor_shred_pct > 0.0:
            defender.armor_shred_debuff_pct = max(defender.armor_shred_debuff_pct, attacker.item_armor_shred_pct)
            defender.armor_shred_ticks_left = max(defender.armor_shred_ticks_left, attacker.item_armor_shred_ticks)
            mechanics_triggered.add("item_armor_shred")

        eff_def = defender.defense
        if defender.early_def_bonus > 0.0 and elapsed_s <= defender.early_def_seconds:
            eff_def += defender.early_def_bonus
            mechanics_triggered.add("early_def_mult")
        if defender.armor_shred_ticks_left > 0 and defender.armor_shred_debuff_pct > 0.0:
            eff_def = max(0.0, eff_def * (1.0 - defender.armor_shred_debuff_pct))
            mechanics_triggered.add("item_armor_shred")
        if attacker.pen_flat > 0.0:
            eff_def = max(0.0, eff_def - attacker.pen_flat)
            mechanics_triggered.add("pen_flat")

        total_raw = raw_dmg
        if attacker.item_max_hp_burn_pct > 0.0:
            total_raw += defender.max_hp * attacker.item_max_hp_burn_pct
            mechanics_triggered.add("item_max_hp_burn")

        scaled_raw = total_raw * (1.0 + attacker.dmg_inc_pct)
        if damage_type == "true":
            dmg = scaled_raw
        else:
            dmg = scaled_raw * max(0.15, 1.0 - defender.dmg_red_pct) * (def_const / (def_const + eff_def))
        dealt = dmg
        if defender.shield_hp > 0:
            absorbed = min(defender.shield_hp, dmg)
            defender.shield_hp -= absorbed
            dmg -= absorbed
        defender.hp -= dmg
        defender.mana = min(defender.mana_cap, defender.mana + mana_per_hit_taken)

        if attacker.lifesteal_pct > 0.0 and dealt > 0.0:
            _heal_actor(attacker, dealt * attacker.lifesteal_pct)

        # Kagura Shield Umbrella: trigger at <= 50% HP (including lethal-burst save clamping HP to 1.0)
        if (
            defender.umbrella_shield_pct > 0.0
            and not defender.umbrella_used
            and (defender.hp / max(1.0, defender.max_hp)) <= defender.umbrella_hp_thresh
        ):
            defender.umbrella_used = True
            saved_lethal = defender.hp <= 0.0
            if saved_lethal:
                defender.hp = 1.0
            defender.shield_hp += defender.max_hp * defender.umbrella_shield_pct
            mechanics_triggered.add("cmd_kagura_umbrella")
            if saved_lethal:
                return

        # Super Mecha Helcurt trait: reduce attacker ATK when taking DMG
        atk_debuff = float(defender.mecha_traits.get("attacker_atk_debuff_pct", 0.0))
        if atk_debuff > 0.0 and not attacker.debuffed_by_mecha and dealt > 0.0:
            mult_deb = max(0.25, 1.0 - atk_debuff)
            attacker.physical_atk *= mult_deb
            attacker.magic_atk *= mult_deb
            attacker.atk = max(attacker.physical_atk, attacker.magic_atk)
            attacker.debuffed_by_mecha = True
            mechanics_triggered.add("mecha_atk_debuff")

        # Super Mecha Argus trait: Death Immunity once
        if defender.hp <= 0 and defender.mecha_traits.get("death_immunity_once") and not defender.death_immunity_used:
            defender.death_immunity_used = True
            defender.hp = max(1.0, defender.max_hp * 0.05)
            defender.invuln_ticks_left = max(1, int(defender.mecha_traits.get("death_immunity_ticks", 3)))
            mechanics_triggered.add("mecha_death_immunity")
            return

        # Ruby Red Hood's Cloak: revive once at 30% HP & empower Scythe carrier (+55% ATK)
        if defender.hp <= 0 and defender.has_ruby_cloak and not defender.ruby_cloak_revived:
            defender.ruby_cloak_revived = True
            defender.hp = max(1.0, defender.max_hp * defender.ruby_cloak_revive_pct)
            mechanics_triggered.add("cmd_ruby_revive")
            allies = p_actors if defender.team == 0 else e_actors
            for ally in allies:
                if ally.hp > 0 and ally.has_ruby_scythe:
                    mult_r = 1.0 + ally.ruby_scythe_revive_atk_pct
                    ally.physical_atk *= mult_r
                    ally.magic_atk *= mult_r
                    ally.atk = max(ally.physical_atk, ally.magic_atk)
            return

        # Core Item Passive (Guardian Armor / Immortality): revive once per combat with 2 ticks invulnerability
        if defender.hp <= 0 and defender.item_revive_hp_pct > 0.0 and not defender.item_revived:
            defender.item_revived = True
            defender.hp = max(1.0, defender.max_hp * defender.item_revive_hp_pct)
            defender.invuln_ticks_left = max(defender.invuln_ticks_left, 2)
            mechanics_triggered.add("item_revive_once")
            return

        # Wanwan Tiger Pounce: first time enemy drops < 30% HP, strike lowest-HP enemy
        atk_cmd = cmd_cfgs[attacker.team]
        if (
            defender.hp > 0
            and str(atk_cmd.get("skill_type", "")) == "combat_tiger_pounce"
            and not wanwan_triggered[attacker.team]
            and (defender.hp / max(1.0, defender.max_hp)) <= float(atk_cmd.get("pounce_hp_threshold", 0.30))
        ):
            wanwan_triggered[attacker.team] = True
            mechanics_triggered.add("cmd_wanwan_pounce")
            dmg_by_st = atk_cmd.get("pounce_dmg_by_stage", {})
            per_hit = float(dmg_by_st.get(str(stage_idx), 310.0))
            n_hits = int(atk_cmd.get("pounce_hits", 4))
            opp_pool = [a for a in (e_actors if attacker.team == 0 else p_actors) if a.hp > 0]
            for _ in range(n_hits):
                opp_alive = [a for a in opp_pool if a.hp > 0]
                if not opp_alive:
                    break
                lowest = min(opp_alive, key=lambda a: a.hp)
                _apply_commander_damage(attacker.team, lowest, per_hit, elapsed_s)

        # Low-HP warp & heal (e.g., Phasewarper)
        if defender.hp > 0 and defender.low_hp_warp_cfg and not defender.warped_once:
            hp_thresh = float(defender.low_hp_warp_cfg.get("hp_threshold", 0.30))
            if (defender.hp / max(1.0, defender.max_hp)) <= hp_thresh:
                defender.warped_once = True
                def_enemies = [a for a in (e_actors if defender.team == 0 else p_actors) if a.hp > 0]
                occupied.discard((defender.row, defender.col))
                safe_tile = _pick_safest_own_backline_tile(defender, def_enemies, occupied, total_rows, cols)
                if safe_tile is not None:
                    defender.row, defender.col = safe_tile
                occupied.add((defender.row, defender.col))
                heal_pct = float(defender.low_hp_warp_cfg.get("heal_pct", 0.30))
                _heal_actor(defender, defender.max_hp * heal_pct)
                defender.dmg_inc_pct += float(defender.low_hp_warp_cfg.get("dmg_inc_pct", 0.0))
                mechanics_triggered.add("low_hp_warp")

        # Super Mecha Pharsa trait: crow follow-up ATK when dealing DMG
        if allow_followup and defender.hp > 0:
            followup_pct = float(attacker.mecha_traits.get("followup_dmg_pct", 0.0))
            if followup_pct > 0.0:
                mechanics_triggered.add("mecha_followup")
                _apply_damage(attacker, defender, raw_dmg * followup_pct, elapsed_s, allow_followup=False)

        # Super Mecha Balmond trait: AoE DMG + execute once per battle
        if allow_followup and defender.hp > 0 and attacker.mecha_traits.get("aoe_execute_once") and not attacker.aoe_execute_used:
            exec_thresh = float(attacker.mecha_traits.get("execute_hp_threshold", 0.20))
            if (defender.hp / max(1.0, defender.max_hp)) <= exec_thresh:
                attacker.aoe_execute_used = True
                mechanics_triggered.add("mecha_aoe_execute")
                exec_scale = float(attacker.mecha_traits.get("aoe_execute_scale", 1.20))
                if defender.invuln_ticks_left <= 0:
                    defender.hp = 0.0
                atk_enemies = [a for a in (e_actors if attacker.team == 0 else p_actors) if a.hp > 0 and a is not defender]
                for near_e in atk_enemies:
                    if max(abs(near_e.row - defender.row), abs(near_e.col - defender.col)) <= 2:
                        _apply_damage(attacker, near_e, attacker.atk * exec_scale, elapsed_s, allow_followup=False)

        if defender.hp <= 0:
            occupied.discard((defender.row, defender.col))
            team_enemy_kills[attacker.team] += 1
            # Summon death AoE (e.g., Diggie Alarm Chest)
            if defender.summon_death_aoe_dmg > 0.0:
                opp_near = [a for a in (e_actors if defender.team == 0 else p_actors) if a.hp > 0]
                for near_e in opp_near:
                    if max(abs(near_e.row - defender.row), abs(near_e.col - defender.col)) <= 2:
                        _apply_commander_damage(defender.team, near_e, defender.summon_death_aoe_dmg, elapsed_s)
            # Ruby Cloak: heal cloak carrier 10% HP when marked enemy dies
            if defender.ruby_marked_by_team == attacker.team:
                allies = p_actors if attacker.team == 0 else e_actors
                for ally in allies:
                    if ally.hp > 0 and ally.has_ruby_cloak:
                        _heal_actor(ally, ally.max_hp * ally.ruby_cloak_heal_pct)
            # Kill-stack buff (e.g., Dragonslayer)
            if attacker.kill_stack_cfg and attacker.hp > 0:
                ks_shield = float(attacker.kill_stack_cfg.get("shield_pct", 0.0))
                ks_atk = float(attacker.kill_stack_cfg.get("atk_pct", 0.0))
                attacker.shield_hp += attacker.max_hp * ks_shield
                mult_ks = 1.0 + ks_atk
                attacker.physical_atk *= mult_ks
                attacker.magic_atk *= mult_ks
                attacker.atk = max(attacker.physical_atk, attacker.magic_atk)
                mechanics_triggered.add("kill_stack_buff")

    def _roll_basic_dmg(attacker: CombatActor) -> float:
        basic_stat = attacker.magic_atk if str(attacker.skill_effect.get("basic_atk_scaling", "")).lower() == "magic_atk" else attacker.physical_atk
        dmg = basic_stat * (1.0 + attacker.basic_atk_dmg_pct)
        if attacker.crit_chance > 0.0 and rng.random() < attacker.crit_chance:
            dmg *= (1.5 + attacker.crit_dmg_mult)
            mechanics_triggered.add("crit")
        return dmg

    for tick in range(max_ticks):
        elapsed_s = tick * dt
        p_alive = [a for a in p_actors if a.hp > 0]
        e_alive = [a for a in e_actors if a.hp > 0]
        if not p_alive or not e_alive:
            break

        in_overtime = elapsed_s >= 20.0
        if in_overtime:
            mechanics_triggered.add("battle_acceleration")
            for act_ot in all_actors:
                if act_ot.hp > 0:
                    act_ot.aspd = min(5.0, act_ot.aspd * (1.0 + 0.12 * dt))
                    act_ot.dmg_inc_pct += 0.15 * dt

        # Ultra-Synergy 10-FAIRY TAIL periodic ice/fire rain (config-driven)
        for t_idx in (0, 1):
            r_cfg = team_rain_cfgs[t_idx]
            if r_cfg is not None:
                opp_list = e_alive if t_idx == 0 else p_alive
                if opp_list:
                    rain_timers[t_idx] -= dt
                    if rain_timers[t_idx] <= 0.0:
                        rain_timers[t_idx] += float(r_cfg.get("interval_s", 2.0))
                        f_ticks = int(r_cfg.get("freeze_ticks", 2))
                        td_pct = float(r_cfg.get("true_dmg_max_hp_pct", 0.15))
                        for e in opp_list:
                            if e.hp > 0:
                                e.stun_ticks_left = max(e.stun_ticks_left, f_ticks)
                                e.hp -= e.max_hp * td_pct
                                if e.hp <= 0:
                                    occupied.discard((e.row, e.col))
                                    team_enemy_kills[t_idx] += 1
                        mechanics_triggered.add("ultra_fairy_rain")

        # Layla Hologram Laser & Angela 3s Mana/Shield Pulse periodic ticks (config-driven)
        for t_idx in (0, 1):
            t_cmd = cmd_cfgs[t_idx]
            t_st = str(t_cmd.get("skill_type", ""))
            if t_st == "combat_hologram_laser":
                opp_list = e_alive if t_idx == 0 else p_alive
                if opp_list:
                    layla_timers[t_idx] -= dt
                    if layla_timers[t_idx] <= 0.0:
                        base_int = float(t_cmd.get("laser_base_interval_s", 2.0))
                        aspd_r = float(t_cmd.get("laser_aspd_per_round", 0.03))
                        layla_timers[t_idx] += base_int / (1.0 + aspd_r * round_num)
                        laser_dmg = float(t_cmd.get("laser_base_dmg", 400.0))
                        # Penetrates up to 2 frontline enemies
                        laser_targets = sorted(opp_list, key=lambda e: e.row if t_idx == 0 else -e.row)[:2]
                        for lt in laser_targets:
                            if lt.hp > 0:
                                _apply_commander_damage(t_idx, lt, laser_dmg, elapsed_s)
                        mechanics_triggered.add("cmd_layla_laser")
            elif t_st in ("combat_love_protection", "passive_mana_shield_pulse"):
                ally_list = p_alive if t_idx == 0 else e_alive
                if ally_list:
                    angela_timers[t_idx] -= dt
                    if angela_timers[t_idx] <= 0.0:
                        angela_timers[t_idx] += float(t_cmd.get("pulse_interval_s", 3.0))
                        m_res = float(t_cmd.get("mana_restore", 25.0))
                        sh_p = float(t_cmd.get("shield_pct", 0.14))
                        carry_a = max(ally_list, key=lambda a: (a.star, a.atk))
                        low_a = min(ally_list, key=lambda a: a.hp / max(1.0, a.max_hp))
                        for t_ally in ({id(carry_a): carry_a, id(low_a): low_a}).values():
                            t_ally.mana = min(t_ally.mana_cap, t_ally.mana + m_res)
                            t_ally.shield_hp += t_ally.max_hp * sh_p
                        mechanics_triggered.add("cmd_angela_pulse")

        # Keep `all_actors` indices stable for `locked_target_idx` while shuffling turn order each tick
        turn_order = list(all_actors)
        rng.shuffle(turn_order)
        for act in turn_order:
            if act.hp <= 0:
                continue
            if act.anti_heal_ticks_left > 0:
                act.anti_heal_ticks_left -= 1
                if act.anti_heal_ticks_left == 0:
                    act.anti_heal_debuff_pct = 0.0
            if act.armor_shred_ticks_left > 0:
                act.armor_shred_ticks_left -= 1
                if act.armor_shred_ticks_left == 0:
                    act.armor_shred_debuff_pct = 0.0
            if act.aspd_debuff_ticks_left > 0:
                act.aspd_debuff_ticks_left -= 1
                if act.aspd_debuff_ticks_left == 0:
                    act.aspd_debuff_pct = 0.0
            if act.hp_regen_per_sec > 0.0:
                _heal_actor(act, act.hp_regen_per_sec * dt)
            if act.low_hp_regen_pct_per_s > 0.0 and act.low_hp_regen_ticks_left > 0:
                if act.low_hp_regen_used or (act.hp / max(1.0, act.max_hp)) <= 0.50:
                    act.low_hp_regen_used = True
                    _heal_actor(act, act.max_hp * act.low_hp_regen_pct_per_s * dt)
                    act.low_hp_regen_ticks_left -= 1
            if act.invuln_ticks_left > 0:
                act.invuln_ticks_left -= 1
            if act.mana_per_sec > 0.0:
                act.mana = min(act.mana_cap, act.mana + act.mana_per_sec * dt)
                mechanics_triggered.add("mana_per_sec")
            # Ruby Scythe periodic proc on marked target
            if act.has_ruby_scythe:
                act.ruby_scythe_timer -= dt
                if act.ruby_scythe_timer <= 0.0:
                    act.ruby_scythe_timer += act.ruby_scythe_interval_s
                    opp_sc = [a for a in (e_actors if act.team == 0 else p_actors) if a.hp > 0]
                    marked = [a for a in opp_sc if a.ruby_marked_by_team == act.team]
                    sc_tgt = marked[0] if marked else (opp_sc[0] if opp_sc else None)
                    if sc_tgt is not None:
                        _apply_damage(act, sc_tgt, act.atk * act.ruby_scythe_scale, elapsed_s, allow_followup=False)
                        mechanics_triggered.add("cmd_ruby_scythe")
            if act.stun_ticks_left > 0:
                if act.cc_immune:
                    act.stun_ticks_left = 0
                else:
                    act.stun_ticks_left -= 1
                    continue
            enemies = [a for a in (e_actors if act.team == 0 else p_actors) if a.hp > 0]
            if not enemies:
                break

            target: Optional[CombatActor] = None
            if 0 <= act.locked_target_idx < len(all_actors):
                prev_t = all_actors[act.locked_target_idx]
                if (
                    prev_t.team != act.team
                    and prev_t.hp > 0
                    and prev_t.invuln_ticks_left <= 0
                    and max(abs(prev_t.row - act.row), abs(prev_t.col - act.col)) <= act.arange
                ):
                    target = prev_t
            if target is None:
                target = min(enemies, key=lambda e: (abs(e.row - act.row) + abs(e.col - act.col), e.hp))
                act.locked_target_idx = actor_idx_map.get(id(target), -1)
            dist = max(abs(target.row - act.row), abs(target.col - act.col))

            if dist > act.arange:
                next_tile = _pick_step_tile(act, target, occupied, total_rows, cols)
                if next_tile is not None:
                    act.last_pos = (act.row, act.col)
                    occupied.discard((act.row, act.col))
                    act.row, act.col = next_tile
                    occupied.add(next_tile)
                continue

            # v2.8.0 Continuous sub-tick attack accumulator (zero ASPD loss on high-ASPD / Overtime units)
            eff_aspd = max(0.2, act.aspd * (1.0 - act.aspd_debuff_pct))
            act.attack_accum += eff_aspd * dt
            attacks_done = 0
            while act.attack_accum >= 1.0 and attacks_done < max_attacks_per_tick:
                if act.hp <= 0 or act.stun_ticks_left > 0:
                    break
                if target.hp <= 0 or max(abs(target.row - act.row), abs(target.col - act.col)) > act.arange:
                    enemies = [a for a in (e_actors if act.team == 0 else p_actors) if a.hp > 0]
                    in_rng = [e for e in enemies if max(abs(e.row - act.row), abs(e.col - act.col)) <= act.arange]
                    if not in_rng:
                        break
                    target = min(in_rng, key=lambda e: (abs(e.row - act.row) + abs(e.col - act.col), e.hp))
                    act.locked_target_idx = actor_idx_map.get(id(target), -1)
                act.attack_accum -= 1.0
                attacks_done += 1
                act.attacks_made += 1
                act.mana += mana_per_atk + act.mana_per_atk_bonus
                if act.mana >= act.mana_cap:
                    act.mana = 0.0
                    if act.cast_resource_per_cast > 0:
                        team_cast_resource[act.team] += act.cast_resource_per_cast
                        mechanics_triggered.add("cast_resource_economy")
                    eff = act.skill_effect
                    ekind = str(eff.get("kind", "single_burst"))
                    scale_by_star = eff.get("scale_by_star")
                    if isinstance(scale_by_star, dict) and str(act.star) in scale_by_star:
                        escale = float(scale_by_star[str(act.star)])
                    else:
                        escale = float(eff.get("scale", skill_mult))
                    if act.has_great_dragon_spear and act.spear_skill_dmg_pct > 0.0:
                        escale *= (1.0 + act.spear_skill_dmg_pct)

                    scaling_stat = str(eff.get("scaling_stat", "physical_atk")).strip().lower()
                    if scaling_stat == "magic_atk":
                        skill_base_atk = act.magic_atk
                    elif scaling_stat == "hybrid_atk":
                        skill_base_atk = max(act.physical_atk, act.magic_atk)
                    else:
                        skill_base_atk = act.physical_atk
                    skill_dmg_type = str(eff.get("damage_type", "physical")).strip().lower()

                    # Mark skill amplification (e.g., Fairy Tail)
                    if act.mark_amp_cfg and target.marks_on_self > 0:
                        max_m = max(1, int(act.mark_amp_cfg.get("max_marks", 2)))
                        amp_pct = float(act.mark_amp_cfg.get("dmg_inc_pct", 0.2))
                        escale *= (1.0 + (min(target.marks_on_self, max_m) / max_m) * amp_pct)
                        mechanics_triggered.add("mark_skill_amp")

                    # Super Mecha Bruno trait: additional Energy Ball DMG on skill cast
                    bonus_skill = float(act.mecha_traits.get("bonus_skill_dmg_pct", 0.0))
                    if bonus_skill > 0.0:
                        escale *= (1.0 + bonus_skill)
                        mechanics_triggered.add("mecha_bonus_skill_dmg")

                    # Optional secondary skill buffs/debuffs (masha, natsu, ling, juvia, lita, uranus)
                    if float(eff.get("self_aspd_boost", 0.0)) > 0.0:
                        act.aspd = min(5.0, act.aspd * (1.0 + float(eff["self_aspd_boost"])))
                    if float(eff.get("self_lifesteal_boost", 0.0)) > 0.0:
                        act.lifesteal_pct = min(0.85, act.lifesteal_pct + float(eff["self_lifesteal_boost"]))
                    if int(eff.get("invuln_ticks", 0)) > 0:
                        act.invuln_ticks_left = max(act.invuln_ticks_left, int(eff["invuln_ticks"]))
                    if float(eff.get("debuff_aspd_pct", 0.0)) > 0.0:
                        target.aspd_debuff_pct = min(0.65, max(target.aspd_debuff_pct, float(eff["debuff_aspd_pct"])))
                        d_ticks = int(eff.get("debuff_aspd_ticks", eff.get("debuff_ticks", 6)))
                        target.aspd_debuff_ticks_left = max(target.aspd_debuff_ticks_left, d_ticks)
                        mechanics_triggered.add("skill_debuff_aspd")

                    # Shield grant (either kind == 'shield' OR hybrid cc_burst + shield like Lita)
                    has_shield_spec = (
                        ekind == "shield"
                        or "shield_pct" in eff
                        or "shield_pct_by_star" in eff
                        or "shield_flat" in eff
                        or "shield_flat_by_star" in eff
                    )
                    if has_shield_spec:
                        sh_flat_by_star = eff.get("shield_flat_by_star")
                        if isinstance(sh_flat_by_star, dict) and str(act.star) in sh_flat_by_star:
                            act.shield_hp += float(sh_flat_by_star[str(act.star)])
                        elif "shield_flat" in eff:
                            act.shield_hp += float(eff["shield_flat"])
                        shield_by_star = eff.get("shield_pct_by_star")
                        if isinstance(shield_by_star, dict) and str(act.star) in shield_by_star:
                            sh_pct = float(shield_by_star[str(act.star)])
                        elif "shield_pct" in eff or ekind == "shield":
                            sh_pct = float(eff.get("shield_pct", 0.22))
                        else:
                            sh_pct = 0.0
                        if sh_pct > 0.0:
                            shield_basis = str(eff.get("shield_basis", "max_hp")).strip().lower()
                            if shield_basis in ("atk", "physical_atk"):
                                basis_val = act.physical_atk
                            elif shield_basis == "magic_atk":
                                basis_val = act.magic_atk
                            else:
                                basis_val = act.max_hp
                            act.shield_hp += basis_val * sh_pct

                    if ekind == "heal":
                        _heal_actor(act, act.max_hp * float(eff.get("heal_pct", 0.18)))
                    elif ekind == "atk_buff":
                        act.aspd = min(5.0, act.aspd * (1.0 + float(eff.get("aspd_boost", 0.25))))
                    elif ekind == "cc_burst":
                        target.stun_ticks_left = max(target.stun_ticks_left, int(eff.get("stun_ticks", 2)))

                    if escale <= 0.0:
                        continue

                    exec_lost_pct = float(eff.get("execute_lost_hp_pct", 0.0))
                    if ekind == "aoe_dmg":
                        aoe_ratio = float(eff.get("aoe_ratio", 0.75))
                        aoe_targets = sorted(
                            enemies, key=lambda e: abs(e.row - act.row) + abs(e.col - act.col)
                        )[: int(eff.get("max_targets", 3))]
                        for et in aoe_targets:
                            if et.hp > 0:
                                raw_s = skill_base_atk * escale * aoe_ratio
                                if exec_lost_pct > 0.0:
                                    raw_s += max(0.0, et.max_hp - et.hp) * exec_lost_pct
                                _apply_damage(act, et, raw_s, elapsed_s, damage_type=skill_dmg_type)
                        continue

                    raw_single = skill_base_atk * escale
                    if exec_lost_pct > 0.0:
                        raw_single += max(0.0, target.max_hp - target.hp) * exec_lost_pct
                    _apply_damage(act, target, raw_single, elapsed_s, damage_type=skill_dmg_type)
                else:
                    # Basic attack + mark stacking + Ruby cloak mark + optional double-hit + exclusive procs
                    if act.has_ruby_cloak:
                        for opp_e in enemies:
                            if opp_e.ruby_marked_by_team == act.team:
                                opp_e.ruby_marked_by_team = -1
                        target.ruby_marked_by_team = act.team
                    if act.mark_amp_cfg:
                        max_m = max(1, int(act.mark_amp_cfg.get("max_marks", 2)))
                        target.marks_on_self = min(max_m, target.marks_on_self + 1)
                    _apply_damage(act, target, _roll_basic_dmg(act), elapsed_s, damage_type="physical")
                    if act.has_karina_twinblades and target.hp > 0 and act.karina_true_dmg_pct > 0.0:
                        _apply_damage(act, target, target.max_hp * act.karina_true_dmg_pct, elapsed_s, allow_followup=False, damage_type="true")
                    if act.double_hit_chance > 0.0 and target.hp > 0 and rng.random() < act.double_hit_chance:
                        mechanics_triggered.add("double_hit")
                        _apply_damage(act, target, _roll_basic_dmg(act), elapsed_s, damage_type="physical")
                    # Miya Lunar Longbow & Miya Commander 6-attack volley
                    if act.has_lunar_longbow and act.attacks_made % 6 == 0:
                        opp_v = [a for a in (e_actors if act.team == 0 else p_actors) if a.hp > 0]
                        for vt in opp_v[:3]:
                            _apply_damage(act, vt, act.physical_atk * act.lunar_longbow_volley_pct, elapsed_s, allow_followup=False, damage_type="physical")
                    t_cmd_act = cmd_cfgs[act.team]
                    if str(t_cmd_act.get("skill_type", "")) in ("combat_lunar_longbow", "passive_archer_volley"):
                        miya_attack_counters[act.team] += 1
                        volley_n = max(1, int(t_cmd_act.get("volley_every_n_attacks", 6)))
                        if miya_attack_counters[act.team] % volley_n == 0:
                            opp_v = [a for a in (e_actors if act.team == 0 else p_actors) if a.hp > 0]
                            v_pct = float(t_cmd_act.get("volley_dmg_pct", 0.55))
                            for vt in opp_v[:2]:
                                _apply_commander_damage(act.team, vt, act.physical_atk * v_pct, elapsed_s)
                            mechanics_triggered.add("cmd_miya_volley")

        if _has_collision(all_actors):
            collision_detected = True

    p_alive = [a for a in p_actors if a.hp > 0]
    e_alive = [a for a in e_actors if a.hp > 0]
    p_total_attacks = sum(a.attacks_made for a in p_actors)
    e_total_attacks = sum(a.attacks_made for a in e_actors)
    player_won = len(p_alive) > len(e_alive) or (
        len(p_alive) == len(e_alive) and sum(a.hp for a in p_alive) >= sum(a.hp for a in e_alive)
    )
    if player_won:
        opp_dmg = base_dmg + sum(a.star for a in p_alive if not a.is_summon)
        return {
            "player_won": True,
            "player_damage": 0,
            "opponent_damage": opp_dmg,
            "collision_detected": collision_detected,
            "player_survivors": len(p_alive),
            "opponent_survivors": len(e_alive),
            "player_cast_resource": team_cast_resource[0],
            "opponent_cast_resource": team_cast_resource[1],
            "player_commander_dmg": round(team_cmd_dmg[0], 1),
            "opponent_commander_dmg": round(team_cmd_dmg[1], 1),
            "player_enemy_kills": team_enemy_kills[0],
            "opponent_enemy_kills": team_enemy_kills[1],
            "player_total_attacks": p_total_attacks,
            "opponent_total_attacks": e_total_attacks,
            "ticks_elapsed": tick + 1 if max_ticks > 0 else 0,
            "mechanics_triggered": sorted(mechanics_triggered),
        "combat_backend": "python",
            "combat_backend": "python",
        }

    player_dmg = base_dmg + sum(a.star for a in e_alive if not a.is_summon)
    return {
        "player_won": False,
        "player_damage": player_dmg,
        "opponent_damage": 0,
        "collision_detected": collision_detected,
        "player_survivors": len(p_alive),
        "opponent_survivors": len(e_alive),
        "player_cast_resource": team_cast_resource[0],
        "opponent_cast_resource": team_cast_resource[1],
        "player_commander_dmg": round(team_cmd_dmg[0], 1),
        "opponent_commander_dmg": round(team_cmd_dmg[1], 1),
        "player_enemy_kills": team_enemy_kills[0],
        "opponent_enemy_kills": team_enemy_kills[1],
        "player_total_attacks": p_total_attacks,
        "opponent_total_attacks": e_total_attacks,
        "ticks_elapsed": tick + 1 if max_ticks > 0 else 0,
        "mechanics_triggered": sorted(mechanics_triggered),
        "combat_backend": "python",
    }


def resolve_spatial_combat(
    player_board: List[UnitInstance],
    opponent_board: List[UnitInstance],
    round_num: int,
    config: MCGGConfig,
    rng: random.Random,
    match_bonus_synergies: Dict[str, List[str]],
    player_hp_buff: float = 0.0,
    player_atk_buff: float = 0.0,
    player_aspd_buff: float = 0.0,
    opponent_hp_buff: float = 0.0,
    opponent_atk_buff: float = 0.0,
    opponent_aspd_buff: float = 0.0,
) -> Tuple[bool, int]:
    """Backward-compatible wrapper returning (player_won, damage_taken_by_player)."""
    res = resolve_spatial_combat_detailed(
        player_board=player_board,
        opponent_board=opponent_board,
        round_num=round_num,
        config=config,
        rng=rng,
        match_bonus_synergies=match_bonus_synergies,
        player_hp_buff=player_hp_buff,
        player_atk_buff=player_atk_buff,
        player_aspd_buff=player_aspd_buff,
        opponent_hp_buff=opponent_hp_buff,
        opponent_atk_buff=opponent_atk_buff,
        opponent_aspd_buff=opponent_aspd_buff,
    )
    return bool(res["player_won"]), int(res["player_damage"])
