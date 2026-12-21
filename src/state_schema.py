"""State, observation, and action schema for MCGG simulation and RL (v2.1)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from src.config_loader import MCGGConfig, UnitDef


@dataclass
class UnitInstance:
    unit_id: str
    star: int = 1
    row: int = -1
    col: int = -1
    items: List[str] = field(default_factory=list)
    bonus_synergies: List[str] = field(default_factory=list)
    enhanced_items: int = 0
    alice_stacks: int = 0
    ling_duel_stacks: int = 0
    cloned_copies: int = 0
    shadow_empowered: bool = False
    blessed_synergy: Optional[str] = None


@dataclass
class GameState:
    round_num: int
    hp: int
    gold: int
    level: int
    xp: int
    shop: List[Optional[str]]  # unit_id or None (purchased)
    bench: List[Optional[UnitInstance]]
    board: List[UnitInstance]
    pool_remaining: Dict[str, int]
    active_synergies: Dict[str, int] = field(default_factory=dict)
    match_bonus_synergies: Dict[str, List[str]] = field(default_factory=dict)
    shop_free_slots: List[bool] = field(default_factory=list)
    free_shop_buys_left: int = 0
    item_bag: List[str] = field(default_factory=list)
    crystal_bag: int = 0
    active_cards: List[str] = field(default_factory=list)
    hero_card_modifiers: Dict[str, Dict[str, float]] = field(default_factory=dict)
    synergy_card_modifiers: Dict[str, Dict[str, float]] = field(default_factory=dict)
    card_phase_active: bool = False
    card_offers: List[str] = field(default_factory=list)
    card_rerolls_left: int = 0
    current_card_rarity: str = "blue"
    extra_card_picks_pending: int = 0
    bonus_capacity: int = 0
    team_atk_bonus_pct: float = 0.0
    team_hp_bonus_pct: float = 0.0
    team_aspd_bonus_pct: float = 0.0
    team_lifesteal_bonus_pct: float = 0.0
    team_shield_bonus_pct: float = 0.0
    free_rerolls_left: int = 0
    free_rerolls_per_round: int = 0
    reroll_cost_discount: int = 0
    max_interest_bonus: int = 0
    gold_per_round_bonus: int = 0
    temp_gold_per_round: int = 0
    temp_gold_rounds_left: int = 0
    commander_id: str = ""
    emblem_id: str = ""
    minted_clone_copies: int = 0
    commander_shield: int = 0
    commander_skill_charges: int = 0
    commander_skill_ready: bool = False
    commander_special_progress: float = 0.0
    commander_state: Dict[str, Any] = field(default_factory=dict)
    alive_bots_count: int = 7
    max_synergy_tiers_achieved: int = 0
    echo_energy: int = 0
    echo_milestones_claimed: List[int] = field(default_factory=list)
    spirit_sand: int = 0
    spectre_tiers_claimed: List[int] = field(default_factory=list)
    dawnbringer_tiers_claimed: List[int] = field(default_factory=list)
    next_opponent_id: str = ""
    lobby_assassin_threat_ratio: float = 0.0
    next_opp_assassin_count: int = -1
    next_opp_avg_star: float = -1.0
    next_opp_board_size: int = -1
    wins: int = 0
    losses: int = 0
    win_streak: int = 0
    loss_streak: int = 0
    star_2_upgrades: int = 0
    star_3_upgrades: int = 0
    placement: int = 0
    formation_id: int = 0  # 0 = STANDARD_PROTECT, 1 = ANTI_ASSASSIN
    prep_actions_this_round: int = 0
    formation_changed_this_round: bool = False
    done: bool = False


def _get_cached_meta(config: MCGGConfig) -> Dict[str, Any]:
    obs_ver = str(config.raw.get("obs_schema_version", "3.0.0"))
    meta = getattr(config, "_schema_meta_cache", None)
    if meta is not None and meta.get("obs_schema_version") == obs_ver:
        return meta

    shop_slots = int(config.economy["shop_slots"])
    bench_size = int(config.board["bench_size"])
    max_board_slots = int(config.economy["max_level"]) + 4
    item_bag_size = int(config.board.get("item_bag_size", 6)) if config.feature_flags.use_items else 0
    crystal_actions = 1 if config.feature_flags.use_items else 0
    card_actions = 3 if config.feature_flags.use_cards else 0  # PICK_0, PICK_1, REROLL_CARD

    reroll_idx = 1 + shop_slots
    xp_idx = reroll_idx + 1
    deploy_offset = xp_idx + 1
    sell_offset = deploy_offset + bench_size
    recall_board_offset = sell_offset + bench_size
    sell_board_offset = recall_board_offset + max_board_slots
    formation_offset = sell_board_offset + max_board_slots
    formation_actions = 2  # FORMATION_STANDARD_PROTECT, FORMATION_ANTI_ASSASSIN
    equip_offset = formation_offset + formation_actions
    crystal_idx = equip_offset + item_bag_size
    card_offset = crystal_idx + crystal_actions
    cmd_skill_actions = 1 if config.feature_flags.use_commanders else 0
    cmd_skill_idx = card_offset + card_actions
    total_actions = cmd_skill_idx + cmd_skill_actions

    layout = {
        "shop_slots": shop_slots,
        "bench_size": bench_size,
        "max_board_slots": max_board_slots,
        "item_bag_size": item_bag_size,
        "reroll_idx": reroll_idx,
        "xp_idx": xp_idx,
        "deploy_offset": deploy_offset,
        "sell_offset": sell_offset,
        "recall_board_offset": recall_board_offset,
        "sell_board_offset": sell_board_offset,
        "formation_offset": formation_offset,
        "formation_actions": formation_actions,
        "equip_offset": equip_offset,
        "crystal_idx": crystal_idx if crystal_actions else -1,
        "card_offset": card_offset if card_actions else -1,
        "cmd_skill_idx": cmd_skill_idx if cmd_skill_actions else -1,
        "total": total_actions,
    }

    card_keys = list(config.raw.get("card_effect_archetypes", {}).keys()) or ["economy", "combat_buff"]
    card_to_obs_archetype: Dict[str, str] = {
        str(c["id"]): str(c.get("obs_archetype_id", ""))
        for c in config.raw.get("card_catalog", [])
        if isinstance(c, dict) and c.get("id") and c.get("obs_archetype_id")
    }
    for lid, ldef in (config.raw.get("card_legacy_aliases") or {}).items():
        if isinstance(ldef, dict) and ldef.get("obs_archetype_id"):
            card_to_obs_archetype.setdefault(str(lid), str(ldef["obs_archetype_id"]))
    item_keys = [str(it["id"]) for it in config.raw.get("item_archetypes", [])]
    exclusive_to_obs_archetype: Dict[str, str] = {
        str(ex["id"]): str(ex.get("obs_archetype_id", ""))
        for ex in config.raw.get("exclusive_items", [])
        if isinstance(ex, dict) and ex.get("id") and ex.get("obs_archetype_id")
    }

    num_units = len(config.units)
    base_dim = 7
    shop_slot_dim = 5 + num_units
    bench_slot_dim = 5 + num_units
    board_slot_dim = 7 + num_units

    shop_offset = base_dim
    bench_offset = shop_offset + shop_slots * shop_slot_dim
    board_offset = bench_offset + bench_size * bench_slot_dim
    tail_offset = board_offset + max_board_slots * board_slot_dim

    num_synergies = len(config.synergies) if config.feature_flags.use_synergies else 0
    extra_items = (3 + item_bag_size * (1 + len(item_keys))) if config.feature_flags.use_items else 0
    extra_cards = (4 + 2 * len(card_keys)) if config.feature_flags.use_cards else 0
    all_cmd_ids = [str(c["id"]) for c in config.raw.get("commander_archetypes", [])]
    if obs_ver != "3.0.0":
        raise ValueError(f"Unsupported obs_schema_version={obs_ver!r}; only canonical '3.0.0' (obs_n=1759, 37 commanders) is supported.")
    obs_cmd_ids = all_cmd_ids
    extra_cmd = (len(obs_cmd_ids) + 4) if config.feature_flags.use_commanders else 0
    extra_lobby = 5 if config.feature_flags.use_lobby_bots else 0
    card_v3_dim = (2 * 12) if config.feature_flags.use_cards else 0
    emblem_ids = [str(e["id"]) for e in config.raw.get("emblem_archetypes", [])]
    emblem_dim = len(emblem_ids) if config.feature_flags.use_emblems else 0
    lobby_offset = tail_offset + num_synergies + extra_items + extra_cards + extra_cmd
    tail_dim = num_synergies + extra_items + extra_cards + extra_cmd + extra_lobby + card_v3_dim + emblem_dim
    obs_total = tail_offset + tail_dim

    obs_layout = {
        "base_dim": base_dim,
        "shop_offset": shop_offset,
        "shop_slots": shop_slots,
        "shop_slot_dim": shop_slot_dim,
        "bench_offset": bench_offset,
        "bench_size": bench_size,
        "bench_slot_dim": bench_slot_dim,
        "board_offset": board_offset,
        "max_board_slots": max_board_slots,
        "board_slot_dim": board_slot_dim,
        "tail_offset": tail_offset,
        "tail_dim": tail_dim,
        "lobby_offset": lobby_offset,
        "lobby_dim": extra_lobby,
        "card_v3_dim": card_v3_dim,
        "emblem_dim": emblem_dim,
        "total": obs_total,
    }

    card_catalog_by_id = {
        str(c["id"]): c
        for c in config.raw.get("card_catalog", [])
        if isinstance(c, dict) and c.get("id")
    }
    thresholds = config.economy.get("level_xp_thresholds", {})
    max_xp_val = float(max([int(v) for v in thresholds.values()] or [235]))

    meta = {
        "obs_schema_version": obs_ver,
        "layout": layout,
        "obs_layout": obs_layout,
        "obs_cmd_ids": obs_cmd_ids,
        "emblem_ids": emblem_ids,
        "card_catalog_by_id": card_catalog_by_id,
        "max_xp": max(1.0, max_xp_val),
        "unit_index": {u.id: idx for idx, u in enumerate(config.units)},
        "raw_units_by_id": {str(u["id"]): u for u in config.raw.get("units", [])},
        "commander_map": {str(c["id"]): c for c in config.raw.get("commander_archetypes", [])},
        "card_keys": card_keys,
        "card_idx": {ck: i for i, ck in enumerate(card_keys)},
        "card_to_obs_archetype": card_to_obs_archetype,
        "item_keys": item_keys,
        "item_idx": {ik: i for i, ik in enumerate(item_keys)},
        "exclusive_to_obs_archetype": exclusive_to_obs_archetype,
        "row_pref": {"Front Row": 2, "Mid Row": 1, "Back Row": 0},
    }
    setattr(config, "_schema_meta_cache", meta)
    return meta


def can_use_commander_skill(state: GameState, config: MCGGConfig) -> bool:
    """Return True if the unified USE_COMMANDER_SKILL action is currently legal."""
    if not config.feature_flags.use_commanders or not state.commander_id:
        return False
    cmd_def = _get_cached_meta(config)["commander_map"].get(state.commander_id)
    if not cmd_def or not bool(cmd_def.get("is_active", False)):
        return False
    if state.commander_skill_charges <= 0:
        return False
    if state.round_num < int(cmd_def.get("unlock_round", 1)):
        return False

    stype = str(cmd_def.get("skill_type", ""))
    has_bench = any(b is None for b in state.bench)
    allow_overflow = bool(config.economy.get("allow_pool_overflow_on_clone", True))
    if stype == "mirror_shard_economy":
        return bool(state.board) and any(
            (state.pool_remaining.get(u.unit_id, 0) > 0 or allow_overflow)
            and (has_bench or can_buy_and_merge(state, u.unit_id, config))
            for u in state.board
        )
    if stype == "alice_stat_stacking":
        max_st = int(cmd_def.get("max_stacks", 12))
        return bool(state.board) and any(
            u.alice_stacks < max_st and state.pool_remaining.get(u.unit_id, 0) > 0 for u in state.board
        )
    if stype == "active_devour_upgrade":
        return any(b is not None and b.star == 1 for b in state.bench) or (
            len(state.board) >= 2 and any(u.star == 1 for u in state.board)
        )
    if stype == "active_loot_hook":
        loot = state.commander_state.get("franco_loot", [])
        return bool(loot)
    if stype == "active_role_sigil":
        return any(len(u.bonus_synergies) == 0 for u in state.board)
    if stype == "active_blessing_grant":
        return any(u.blessed_synergy is None for u in state.board)
    if stype == "active_enhance_equipment":
        return any(len(u.items) > u.enhanced_items for u in state.board)
    if stype == "active_five_cost_shop":
        return any(
            u.shop_rollable and u.cost == int(cmd_def.get("shop_cost_tier", 5)) and state.pool_remaining.get(u.id, 0) > 0
            for u in config.units
        )
    if stype == "active_synergy_shop":
        return bool(state.board)
    if stype == "boxing_glove_clones":
        gloves = state.commander_state.get("paquito_gloves", [])
        if not gloves:
            return False
        unit_map = config.unit_by_id
        all_u = list(state.board) + [b for b in state.bench if b is not None]
        return any(
            unit_map[u.unit_id].cost in gloves
            and (state.pool_remaining.get(u.unit_id, 0) > 0 or allow_overflow)
            and (has_bench or can_buy_and_merge(state, u.unit_id, config))
            for u in all_u
            if u.unit_id in unit_map
        )
    if stype == "active_abyss_pair_upgrade":
        used_uids = set(state.commander_state.get("brody_used_uids", []))
        cnt_1s: Dict[str, int] = {}
        for u in list(state.board) + [b for b in state.bench if b is not None]:
            if u.star == 1 and u.unit_id not in used_uids:
                cnt_1s[u.unit_id] = cnt_1s.get(u.unit_id, 0) + 1
        return any(
            cnt >= 2 and (state.pool_remaining.get(uid, 0) > 0 or allow_overflow)
            for uid, cnt in cnt_1s.items()
        )
    if stype == "active_johnny_recruit":
        return (not bool(state.commander_state.get("johnny_recruited", False))) and has_bench
    if stype == "active_treasure_trove":
        pts = int(state.commander_state.get("kalea_points", 0))
        acts = int(state.commander_state.get("kalea_activations", 0))
        max_act = int(cmd_def.get("max_activations", 3))
        return pts > 0 and acts < max_act
    if stype == "active_sacred_beast_altar":
        return any(b is not None and b.star == 1 for b in state.bench) or (
            len(state.board) >= 2 and any(u.star == 1 for u in state.board)
        )
    if stype == "active_tharz_witch_shop":
        if not bool(state.commander_state.get("lylia_active", False)):
            return bool(state.board)
        coins = int(state.commander_state.get("lylia_coins", 0))
        cost_tbl = cmd_def.get("coin_cost_by_gold", {"1": 2, "2": 4, "3": 6, "4": 10, "5": 15, "7": 15})
        unit_map = config.unit_by_id
        return any(
            u.unit_id in unit_map
            and state.pool_remaining.get(u.unit_id, 0) > 0
            and coins >= int(cost_tbl.get(str(unit_map[u.unit_id].cost), 15))
            and (has_bench or can_buy_and_merge(state, u.unit_id, config))
            for u in state.board
        )
    if stype == "exclusive_great_dragon_spear":
        max_tr = int(cmd_def.get("max_traits", 3))
        cur_tr = int(state.commander_state.get("zilong_traits", 0))
        t_cost = int(cmd_def.get("trait_gold_cost", cmd_def.get("trait_upgrade_cost", 4)))
        return cur_tr < max_tr and state.gold >= t_cost
    return True


def select_optimal_item_target(
    item_id: str,
    eligible_units: List[UnitInstance],
    config: MCGGConfig,
    item_archetypes: Optional[Dict[str, Dict[str, Any]]] = None,
) -> UnitInstance:
    """Shared config-driven carry-stacking item target selector (used by both MCGGSimEnv and LobbyManager).

    Prioritizes unit value (star & cost) and defensive/offensive role alignment FIRST, then rewards
    stacking up to `max_items_per_unit` (3) items on the primary carry or tank rather than spreading
    items thinly across low-cost 1★ filler units.
    """
    if item_archetypes is None:
        item_archetypes = {str(it["id"]): it for it in config.raw.get("item_archetypes", [])}
        for ex_it in config.raw.get("exclusive_items", []):
            item_archetypes[str(ex_it["id"])] = ex_it

    it_def = item_archetypes.get(item_id, {})
    t_cfg = config.raw.get("item_targeting", {})
    w_star = float(t_cfg.get("w_star", 18.0))
    w_cost = float(t_cfg.get("w_cost", 8.0))
    w_role = float(t_cfg.get("w_role_match", 10.0))
    w_syn = float(t_cfg.get("w_syn_match", 4.0))
    w_stack_carry = float(t_cfg.get("w_stack_carry", 6.5))
    w_stack_tank = float(t_cfg.get("w_stack_tank", 5.5))
    tank_syns = set(str(s) for s in t_cfg.get("tank_synergies", ["defender", "dauntless", "titan", "bruiser"]))

    pref_syns = set(str(s) for s in it_def.get("preferred_synergies", []))
    pref_role = str(it_def.get("preferred_role", "")).lower()
    is_defensive = (
        (float(it_def.get("def_flat", 0.0)) > 0.0 or float(it_def.get("hp_flat", 0.0)) > 0.0 or float(it_def.get("shield_pct", 0.0)) > 0.0)
        and float(it_def.get("atk_pct", 0.0)) <= 0.0
        and float(it_def.get("phys_atk_pct", 0.0)) <= 0.0
        and float(it_def.get("mag_atk_pct", 0.0)) <= 0.0
        and float(it_def.get("hybrid_atk_pct", 0.0)) <= 0.0
        and float(it_def.get("aspd_pct", 0.0)) <= 0.0
        and float(it_def.get("crit_chance", 0.0)) <= 0.0
        and float(it_def.get("mana_per_atk_bonus", 0.0)) <= 0.0
    )
    unit_map = config.unit_by_id
    max_items = int(config.board.get("max_items_per_unit", 3))

    def _score(u: UnitInstance) -> tuple[float, int, int, int]:
        udef = unit_map[u.unit_id]
        unit_syns = set(udef.synergies) | set(u.bonus_synergies)
        is_tank = (udef.role == "melee") and (bool(unit_syns & tank_syns) or pref_role == "melee")
        special_tag = str(it_def.get("special_tag", ""))
        if special_tag == "ruby_cloak":
            role_match = 1.0 if (udef.role == "melee" or bool(unit_syns & tank_syns)) else 0.0
            stack_w = w_stack_tank
        elif special_tag in ("ruby_scythe", "karina_twinblades", "great_dragon_spear", "luo_yi_essence_core", "lunar_longbow"):
            role_match = 1.0 if ((pref_role and udef.role == pref_role) or not is_tank) else 0.0
            stack_w = w_stack_carry
        elif is_defensive:
            role_match = 1.0 if (udef.role == "melee" or bool(unit_syns & tank_syns)) else 0.0
            stack_w = w_stack_tank
        else:
            role_match = 1.0 if ((pref_role and udef.role == pref_role) or (not is_tank)) else 0.0
            stack_w = w_stack_carry
        syn_match = 1.0 if (pref_syns and bool(unit_syns & pref_syns)) else 0.0
        stack_bonus = (len(u.items) * stack_w) if len(u.items) < max_items else 0.0
        duel_bonus = int(getattr(u, "ling_duel_stacks", 0)) * 3.0
        total = (
            (u.star * w_star)
            + (udef.cost * w_cost)
            + (role_match * w_role)
            + (syn_match * w_syn)
            + stack_bonus
            + duel_bonus
        )
        return (total, u.star, udef.cost, len(u.items))

    return max(eligible_units, key=_score)


def release_unit_to_pool(
    inst: UnitInstance,
    entity: Any,
    pool_remaining: Dict[str, int],
    config: MCGGConfig,
) -> int:
    """Release a unit's non-cloned copies back to `pool_remaining` and decrement `minted_clone_copies`.

    Returns `total_copies = (mc ** (star - 1)) + alice_stacks` (for gold refund calculations), while
    strictly maintaining `sum(pool_remaining) + held - minted_clone_copies == 914` and
    `0 <= pool_remaining[uid] <= pool_sizes_by_cost[cost]`.
    """
    mc = get_merge_count_for_unit(inst.unit_id, config)
    total_copies = (mc ** (inst.star - 1)) + int(inst.alice_stacks)
    cloned = min(total_copies, max(0, int(getattr(inst, "cloned_copies", 0))))
    pool_return = total_copies - cloned
    udef = config.unit_by_id.get(inst.unit_id)
    max_pool = int(config.pool_sizes_by_cost.get(udef.cost, 999)) if udef is not None else 999
    cur = int(pool_remaining.get(inst.unit_id, 0))
    actual_ret = min(pool_return, max(0, max_pool - cur))
    pool_remaining[inst.unit_id] = cur + actual_ret
    if hasattr(entity, "minted_clone_copies") and cloned > 0:
        entity.minted_clone_copies = max(0, int(entity.minted_clone_copies) - cloned)
    return total_copies


def get_merge_count_for_unit(uid: str, config: MCGGConfig) -> int:
    """Return how many copies of a hero are required to merge to the next star level."""
    udef = config.unit_by_id.get(uid)
    cost = udef.cost if udef is not None else 1
    by_cost = config.combat.get("merge_count_by_cost", {})
    if str(cost) in by_cost:
        return int(by_cost[str(cost)])
    return int(config.combat.get("merge_count", 3))


def can_buy_and_merge(state: GameState, uid: str, config: MCGGConfig) -> bool:
    """Return True if buying one 1-star copy of `uid` triggers an immediate merge."""
    mc = get_merge_count_for_unit(uid, config)
    owned_1star = sum(1 for u in state.board if u.unit_id == uid and u.star == 1) + sum(
        1 for u in state.bench if u is not None and u.unit_id == uid and u.star == 1
    )
    return owned_1star >= (mc - 1)


def get_card_archetype_keys(config: MCGGConfig) -> List[str]:
    """Return ordered list of Go Go Card archetype keys from config."""
    return list(_get_cached_meta(config)["card_keys"])


def get_item_archetype_keys(config: MCGGConfig) -> List[str]:
    """Return ordered list of item archetype IDs from config."""
    return list(_get_cached_meta(config)["item_keys"])


def get_action_layout(config: MCGGConfig) -> Dict[str, int]:
    """Return action offsets and total size derived dynamically from config."""
    return dict(_get_cached_meta(config)["layout"])


def get_observation_layout(config: MCGGConfig) -> Dict[str, int]:
    """Return structured observation slice offsets and dimensions (used by SlotSharedMCGGExtractor)."""
    return dict(_get_cached_meta(config)["obs_layout"])


get_obs_layout = get_observation_layout


def get_action_space_size(config: MCGGConfig) -> int:
    """Compute discrete action space size from config dimensions."""
    return get_action_layout(config)["total"]


def get_observation_size(config: MCGGConfig) -> int:
    """Compute flat observation vector length from config dimensions."""
    return get_observation_layout(config)["total"]


def sync_config_obs_schema_for_dim(config: MCGGConfig, target_obs_dim: Optional[int]) -> bool:
    """Validate that a checkpoint/ONNX input dim matches canonical v3.0.0 (obs_n == 1759); fail fast otherwise."""
    if target_obs_dim is None:
        return False
    config.raw["obs_schema_version"] = "3.0.0"
    expected_dim = get_observation_size(config)
    if int(target_obs_dim) != expected_dim:
        raise ValueError(
            f"Unsupported model obs_dim={int(target_obs_dim)}. "
            f"Legacy v2.6.3 (1712) has been removed; canonical v3.0.0 requires obs_n={expected_dim}."
        )
    return True


def resolve_obs_schema_for_onnx(
    onnx_path: Optional[Any],
    config: MCGGConfig,
    onnx_session: Optional[Any] = None,
    obs_dim_override: Optional[int] = None,
) -> tuple[str, Optional[int]]:
    """Inspect an ONNX model's input dim (must match canonical `v3.0.0` `obs_n == 1759`; fails fast on `1712`).

    Returns `(resolved_obs_schema_version, detected_input_dim)`.
    """
    in_dim: Optional[int] = int(obs_dim_override) if obs_dim_override is not None else None
    if in_dim is None:
        sess = onnx_session
        if sess is None and onnx_path is not None:
            from pathlib import Path

            p = Path(onnx_path)
            if p.exists():
                try:
                    import onnxruntime as ort  # type: ignore

                    so = ort.SessionOptions()
                    so.intra_op_num_threads = 1
                    so.inter_op_num_threads = 1
                    sess = ort.InferenceSession(str(p), sess_options=so, providers=["CPUExecutionProvider"])
                except Exception:
                    sess = None
        if sess is not None:
            try:
                in_shape = sess.get_inputs()[0].shape
                if isinstance(in_shape, (list, tuple)) and len(in_shape) >= 2 and isinstance(in_shape[-1], int):
                    in_dim = int(in_shape[-1])
            except Exception:
                in_dim = None
    if in_dim is not None:
        sync_config_obs_schema_for_dim(config, in_dim)
    return "3.0.0", in_dim


def get_commander_extra_synergies(commander_state: Optional[Dict[str, Any]]) -> Optional[Dict[str, int]]:
    """Return bonus synergy counts granted by Commander passives (e.g., Odette chosen faction +1)."""
    if not commander_state:
        return None
    od_syn = commander_state.get("odette_synergy")
    if isinstance(od_syn, str) and od_syn:
        return {od_syn: 1}
    return None


def compute_active_synergies(
    board: List[UnitInstance],
    config: MCGGConfig,
    match_bonus_synergies: Optional[Dict[str, List[str]]] = None,
    extra_synergy_counts: Optional[Dict[str, int]] = None,
) -> Dict[str, int]:
    """Count unique unit types per synergy on the board (plus crystal, match & commander bonuses)."""
    if not config.feature_flags.use_synergies:
        return {}
    unit_map = config.unit_by_id
    counts: Dict[str, int] = {s.id: 0 for s in config.synergies}
    seen_pairs: set[tuple[str, str]] = set()

    for inst in board:
        udef = unit_map.get(inst.unit_id)
        if udef is None:
            continue
        syns = list(udef.synergies)
        if match_bonus_synergies and inst.unit_id in match_bonus_synergies:
            for extra in match_bonus_synergies[inst.unit_id]:
                if extra not in syns:
                    syns.append(extra)
        for extra in inst.bonus_synergies:
            if extra not in syns:
                syns.append(extra)
        for syn in syns:
            if syn in counts and (inst.unit_id, syn) not in seen_pairs:
                seen_pairs.add((inst.unit_id, syn))
                counts[syn] += 1
        if inst.blessed_synergy and inst.blessed_synergy in counts:
            counts[inst.blessed_synergy] += 1
    if extra_synergy_counts:
        for sid, delta in extra_synergy_counts.items():
            if sid in counts:
                counts[sid] += int(delta)
    return counts


def _clamp01(val: float) -> float:
    return 0.0 if val < 0.0 else (1.0 if val > 1.0 else val)


def apply_team_formation(board: List[UnitInstance], formation_id: int, config: MCGGConfig) -> None:
    """Assign collision-free (row, col) on 7x3 half-board for STANDARD_PROTECT (0) or ANTI_ASSASSIN (1)."""
    if not board:
        return
    cols = int(config.board.get("cols", 7))
    unit_map = config.unit_by_id
    raw_units_by_id = _get_cached_meta(config)["raw_units_by_id"]
    tank_syns = {"defender", "dauntless", "bruiser", "titan"}

    carries: List[UnitInstance] = []
    mids: List[UnitInstance] = []
    tanks: List[UnitInstance] = []

    for inst in board:
        udef = unit_map.get(inst.unit_id)
        raw_u = raw_units_by_id.get(inst.unit_id, {})
        row_pos = raw_u.get("row_position", "Front Row")
        if (udef is not None and udef.attack_range >= 3) or row_pos == "Back Row":
            carries.append(inst)
        elif (udef is not None and udef.attack_range == 2) or (
            row_pos == "Mid Row" and (udef is None or not any(s in tank_syns for s in udef.synergies))
        ):
            mids.append(inst)
        else:
            tanks.append(inst)

    # Sort each group so highest-star / highest-cost units claim priority tiles
    def _prio(u: UnitInstance) -> tuple[int, int]:
        udef = unit_map.get(u.unit_id)
        return (u.star, udef.cost if udef is not None else 1)

    carries.sort(key=_prio, reverse=True)
    mids.sort(key=_prio, reverse=True)
    tanks.sort(key=_prio, reverse=True)

    used: set[tuple[int, int]] = set()
    all_tiles = [(r, c) for r in (2, 1, 0) for c in range(cols)]

    def _place(u: UnitInstance, pref_tiles: List[tuple[int, int]]) -> None:
        for r, c in pref_tiles:
            if 0 <= r <= 2 and 0 <= c < cols and (r, c) not in used:
                u.row, u.col = r, c
                used.add((r, c))
                return
        for r, c in all_tiles:
            if (r, c) not in used:
                u.row, u.col = r, c
                used.add((r, c))
                return
        u.row, u.col = 2, 0

    if formation_id == 1:
        # ANTI_ASSASSIN: place lowest-value bait at opposite back corner (0, 6),
        # clump carries in protected left corner [(0,0),(0,1),(1,0),(0,2)], wrap with tanks/mids
        bait: Optional[UnitInstance] = None
        if len(board) >= 2:
            bait = min(
                board,
                key=lambda u: (u.star, unit_map[u.unit_id].cost if u.unit_id in unit_map else 1),
            )
            carries = [u for u in carries if u is not bait]
            mids = [u for u in mids if u is not bait]
            tanks = [u for u in tanks if u is not bait]
            _place(bait, [(0, cols - 1), (0, max(0, cols - 2))])

        carry_tiles = [(0, 0), (0, 1), (1, 0), (0, 2), (1, 1), (0, 3)]
        wrap_tiles = [
            (1, 1), (0, 2), (1, 2), (2, 0), (2, 1), (2, 2), (2, 3), (1, 3),
            (0, 3), (2, 4), (1, 4), (2, 5), (2, 6), (0, 4), (0, 5),
        ]
        for u in carries:
            _place(u, carry_tiles)
        for u in tanks:
            _place(u, wrap_tiles)
        for u in mids:
            _place(u, wrap_tiles)
    else:
        # STANDARD_PROTECT: frontline tanks across row=2, mid-range on row=1, carries in back corners row=0
        tank_tiles = [(2, c) for c in (3, 2, 4, 1, 5, 0, 6)] + [(1, c) for c in (3, 2, 4, 1, 5, 0, 6)]
        mid_tiles = [(1, c) for c in (3, 2, 4, 1, 5, 0, 6)] + [(2, c) for c in (0, 6, 1, 5)]
        carry_tiles = [(0, c) for c in (0, 6, 1, 5, 2, 4, 3)] + [(1, c) for c in (0, 6, 1, 5, 2, 4, 3)]
        for u in tanks:
            _place(u, tank_tiles)
        for u in mids:
            _place(u, mid_tiles)
        for u in carries:
            _place(u, carry_tiles)


def _encode_card_offer_features(
    cdef: Dict[str, Any],
    default_rarity: str,
    state: GameState,
    config: MCGGConfig,
) -> List[float]:
    """Declarative 12-dim Go Go Card offer encoder covering all active card_catalog effect keys."""
    rar = str(cdef.get("rarity", default_rarity)).lower()
    cfeat = [0.0] * 12
    cfeat[0] = 1.0 if rar == "blue" else 0.0
    cfeat[1] = 1.0 if rar == "purple" else 0.0
    cfeat[2] = 1.0 if rar == "orange" else 0.0

    # cfeat[3]: expected gold value (instant + random mean + recurring + temp + max interest)
    rand_choices = cdef.get("random_gold_choices") or []
    rand_mean = (sum(float(x) for x in rand_choices) / len(rand_choices)) if rand_choices else 0.0
    temp_gold = float(cdef.get("temp_gold_per_round", 0.0)) * float(cdef.get("temp_gold_rounds", 0.0))
    gold_ev = (
        float(cdef.get("gold_gain", 0.0))
        + rand_mean
        + 4.0 * float(cdef.get("gold_per_round_bonus", 0.0))
        + temp_gold
        + 2.0 * float(cdef.get("max_interest_bonus", 0.0))
    )
    cfeat[3] = _clamp01(gold_ev / 30.0)

    # cfeat[4..6]: XP, capacity, free items
    cfeat[4] = _clamp01(float(cdef.get("exp_gain", 0.0)) / 40.0)
    cfeat[5] = _clamp01(float(cdef.get("extra_capacity", 0.0)) / 2.0)
    cfeat[6] = _clamp01(float(cdef.get("free_items", 0.0)) / 3.0)

    # cfeat[7]: free_crystals + grant_specific_crystal_synergy
    crystal_val = float(cdef.get("free_crystals", 0.0)) + (1.0 if cdef.get("grant_specific_crystal_synergy") else 0.0)
    cfeat[7] = _clamp01(crystal_val / 2.0)

    # cfeat[8]: free_heroes_count + grant_specific_unit_id (weighted by star) + mirror_clone_count
    spec_uid = cdef.get("grant_specific_unit_id")
    spec_star = float(cdef.get("grant_specific_unit_star", 1.0)) if spec_uid else 0.0
    hero_val = (
        float(cdef.get("free_heroes_count", 0.0))
        + spec_star
        + 1.5 * float(cdef.get("mirror_clone_count", 0.0))
    )
    cfeat[8] = _clamp01(hero_val / 3.0)

    # cfeat[9]: reroll economy
    cfeat[9] = _clamp01(
        (
            float(cdef.get("instant_free_rerolls", 0.0))
            + 3.0 * float(cdef.get("free_rerolls_per_round", 0.0))
            + 4.0 * float(cdef.get("reroll_cost_discount", 0.0))
        ) / 16.0
    )

    # cfeat[10]: team combat buffs + synergy_modifier/hero_modifier bonuses + shield + heal
    combat_sum = (
        float(cdef.get("team_atk_bonus_pct", 0.0))
        + float(cdef.get("team_hp_bonus_pct", 0.0))
        + float(cdef.get("team_aspd_bonus_pct", 0.0))
        + float(cdef.get("team_lifesteal_bonus_pct", 0.0))
        + float(cdef.get("team_shield_bonus_pct", 0.0))
    )
    syn_mod = cdef.get("synergy_modifier")
    if isinstance(syn_mod, dict):
        combat_sum += sum(float(v) for k, v in syn_mod.items() if isinstance(v, (int, float)) and k != "min_count")
    hero_mod = cdef.get("hero_modifier")
    if isinstance(hero_mod, dict):
        combat_sum += sum(float(v) for k, v in hero_mod.items() if isinstance(v, (int, float)))
    combat_sum += float(cdef.get("commander_shield_gain", 0.0)) / 40.0
    combat_sum += float(cdef.get("commander_heal", 0.0)) / 25.0
    cfeat[10] = _clamp01(combat_sum / 0.50)

    # cfeat[11]: dynamic board-fit alignment [0.0, 1.0] against current board/bench
    fit_scores: List[float] = []
    board_vals = list(state.board.values()) if isinstance(state.board, dict) else list(state.board)
    all_units = board_vals + list(state.bench)
    owned_uids = {u.unit_id for u in all_units if u is not None}
    unit_map = {u.id: u for u in config.units}
    syn_counts: Dict[str, int] = {}
    for u in all_units:
        if u is None:
            continue
        udef = unit_map.get(u.unit_id)
        if udef is not None:
            for sid in udef.synergies:
                syn_counts[sid] = syn_counts.get(sid, 0) + 1

    target_syns = []
    if cdef.get("grant_specific_crystal_synergy"):
        target_syns.append(str(cdef["grant_specific_crystal_synergy"]))
    if isinstance(syn_mod, dict) and syn_mod.get("synergy_id"):
        target_syns.append(str(syn_mod["synergy_id"]))
    for tsid in target_syns:
        fit_scores.append(_clamp01(syn_counts.get(tsid, 0) / 4.0))

    target_uids = []
    if spec_uid:
        target_uids.append(str(spec_uid))
    if isinstance(hero_mod, dict) and hero_mod.get("unit_id"):
        target_uids.append(str(hero_mod["unit_id"]))
    for tuid in target_uids:
        if tuid in owned_uids:
            fit_scores.append(1.0)
        else:
            udef = unit_map.get(tuid)
            if udef is not None and any(syn_counts.get(s, 0) > 0 for s in udef.synergies):
                fit_scores.append(0.5)
            else:
                fit_scores.append(0.0)

    cfeat[11] = max(fit_scores) if fit_scores else 0.0
    return cfeat


def encode_observation(state: GameState, config: MCGGConfig) -> List[float]:
    """Encode GameState into a normalized [0.0, 1.0] float vector with full hero, item-bag & card observability."""
    meta = _get_cached_meta(config)
    layout = meta["layout"]
    max_rounds = max(1, int(config.board["max_rounds"]))
    max_hp = max(1, int(config.board["max_hp"]))
    max_level = max(1, int(config.economy["max_level"]))
    max_board_slots = layout["max_board_slots"]
    shop_slots = layout["shop_slots"]
    bench_size = layout["bench_size"]
    unit_map = config.unit_by_id
    unit_index = meta["unit_index"]
    num_units = len(config.units)
    raw_units_by_id = meta["raw_units_by_id"]
    row_pref = meta["row_pref"]

    # Precompute owned 1-star-equivalent copies per unit across board + bench
    copies_owned_map: Dict[str, int] = {}
    for inst in state.board:
        mc = get_merge_count_for_unit(inst.unit_id, config)
        copies_owned_map[inst.unit_id] = copies_owned_map.get(inst.unit_id, 0) + (mc ** (inst.star - 1))
    for inst in state.bench:
        if inst is not None:
            mc = get_merge_count_for_unit(inst.unit_id, config)
            copies_owned_map[inst.unit_id] = copies_owned_map.get(inst.unit_id, 0) + (mc ** (inst.star - 1))

    board_cap = state.level + state.bonus_capacity
    max_xp = float(meta.get("max_xp", 235.0))
    obs: List[float] = [
        _clamp01(state.round_num / max_rounds),
        _clamp01(state.hp / max_hp),
        _clamp01(state.gold / 100.0),
        _clamp01(state.level / max_level),
        _clamp01(state.xp / max_xp),
        _clamp01(len(state.board) / max(1, max_board_slots)),
        _clamp01(board_cap / max(1, max_board_slots)),
    ]

    # Shop slots: [occupied, cost/7.0, copies_owned_norm, copies_needed_for_next_star_norm, pool_remaining_norm, one_hot]
    for i in range(shop_slots):
        uid = state.shop[i] if i < len(state.shop) else None
        slot_vec = [0.0] * (5 + num_units)
        if uid is not None and uid in unit_index:
            udef = unit_map[uid]
            mc = get_merge_count_for_unit(uid, config)
            max_copies_3star = float(mc * mc)
            owned = copies_owned_map.get(uid, 0)
            if owned < mc:
                needed = mc - owned
            elif owned < mc * mc:
                needed = (mc * mc) - owned
            else:
                needed = 0
            max_pool = max(1, int(config.pool_sizes_by_cost.get(udef.cost, 10)))
            slot_vec[0] = 1.0
            slot_vec[1] = _clamp01(udef.cost / 7.0)
            slot_vec[2] = _clamp01(owned / max_copies_3star)
            slot_vec[3] = _clamp01(needed / max_copies_3star)
            slot_vec[4] = _clamp01(state.pool_remaining.get(uid, 0) / float(max_pool))
            slot_vec[5 + unit_index[uid]] = 1.0
        obs.extend(slot_vec)

    # Bench slots: [occupied, star/3.0, cost/7.0, copies_owned_norm, pool_remaining_norm, one_hot]
    for j in range(bench_size):
        inst = state.bench[j] if j < len(state.bench) else None
        slot_vec = [0.0] * (5 + num_units)
        if inst is not None and inst.unit_id in unit_index:
            uid = inst.unit_id
            udef = unit_map[uid]
            mc = get_merge_count_for_unit(uid, config)
            max_pool = max(1, int(config.pool_sizes_by_cost.get(udef.cost, 10)))
            slot_vec[0] = 1.0
            slot_vec[1] = _clamp01(inst.star / 3.0)
            slot_vec[2] = _clamp01(udef.cost / 7.0)
            slot_vec[3] = _clamp01(copies_owned_map.get(uid, 0) / float(mc * mc))
            slot_vec[4] = _clamp01(state.pool_remaining.get(uid, 0) / float(max_pool))
            slot_vec[5 + unit_index[uid]] = 1.0
        obs.extend(slot_vec)

    # Board slots (max_board_slots=14): [occupied, star/3.0, cost/7.0, copies_owned_norm, pool_remaining_norm, row/2.0, col/6.0, one_hot]
    for k in range(max_board_slots):
        slot_vec = [0.0] * (7 + num_units)
        if k < len(state.board):
            inst = state.board[k]
            uid = inst.unit_id
            if uid in unit_index:
                udef = unit_map[uid]
                mc = get_merge_count_for_unit(uid, config)
                max_pool = max(1, int(config.pool_sizes_by_cost.get(udef.cost, 10)))
                raw_u = raw_units_by_id.get(uid, {})
                default_r = row_pref.get(raw_u.get("row_position", "Front Row"), 2)
                row_val = inst.row if 0 <= inst.row <= 2 else default_r
                col_val = inst.col if 0 <= inst.col <= 6 else 3
                slot_vec[0] = 1.0
                slot_vec[1] = _clamp01(inst.star / 3.0)
                slot_vec[2] = _clamp01(udef.cost / 7.0)
                slot_vec[3] = _clamp01(copies_owned_map.get(uid, 0) / float(mc * mc))
                slot_vec[4] = _clamp01(state.pool_remaining.get(uid, 0) / float(max_pool))
                slot_vec[5] = _clamp01(row_val / 2.0)
                slot_vec[6] = _clamp01(col_val / 6.0)
                slot_vec[7 + unit_index[uid]] = 1.0
        obs.extend(slot_vec)

    if config.feature_flags.use_synergies:
        syn_counts = compute_active_synergies(
            state.board,
            config,
            state.match_bonus_synergies,
            extra_synergy_counts=get_commander_extra_synergies(state.commander_state),
        )
        for syn in config.synergies:
            obs.append(_clamp01(syn_counts.get(syn.id, 0) / 6.0))

    if config.feature_flags.use_items:
        item_bag_cap = max(1, int(config.board.get("item_bag_size", 6)))
        crystal_cap = max(1, int(config.board.get("crystal_bag_size", 3)))
        equipped_total = sum(len(u.items) for u in state.board)
        obs.extend([
            _clamp01(len(state.item_bag) / item_bag_cap),
            _clamp01(state.crystal_bag / crystal_cap),
            _clamp01(equipped_total / max(1, max_board_slots * 3)),
        ])
        # Per-slot item bag archetype one-hot encoding: [occupied, archetype_one_hot...]
        # Exclusive items & Battle Spells map via config-driven `obs_archetype_id` (keeps obs_n unchanged).
        item_keys = meta["item_keys"]
        item_idx = meta["item_idx"]
        ex_map = meta.get("exclusive_to_obs_archetype", {})
        num_item_types = len(item_keys)
        for slot_i in range(layout["item_bag_size"]):
            it_vec = [0.0] * (1 + num_item_types)
            if slot_i < len(state.item_bag):
                it_id = state.item_bag[slot_i]
                mapped_id = it_id if it_id in item_idx else ex_map.get(it_id, "")
                it_vec[0] = 1.0
                if mapped_id in item_idx:
                    it_vec[1 + item_idx[mapped_id]] = 1.0
            obs.extend(it_vec)

    if config.feature_flags.use_cards:
        card_keys = meta["card_keys"]
        card_idx = meta["card_idx"]
        card_map = meta.get("card_to_obs_archetype", {})
        obs.extend([
            1.0 if state.card_phase_active else 0.0,
            _clamp01(state.card_rerolls_left / 2.0),
            _clamp01(state.team_atk_bonus_pct),
            _clamp01(state.team_hp_bonus_pct),
        ])
        for offer_pos in range(2):
            offer_vec = [0.0] * len(card_keys)
            if state.card_phase_active and offer_pos < len(state.card_offers):
                c_key = state.card_offers[offer_pos]
                mapped_c = c_key if c_key in card_idx else card_map.get(c_key, "")
                if mapped_c in card_idx:
                    offer_vec[card_idx[mapped_c]] = 1.0
            obs.extend(offer_vec)

    if config.feature_flags.use_commanders:
        obs_cmd_ids = meta["obs_cmd_ids"]
        cmd_vec = [1.0 if cid == state.commander_id else 0.0 for cid in obs_cmd_ids]
        obs.extend(cmd_vec)
        obs.extend([
            1.0 if can_use_commander_skill(state, config) else 0.0,
            _clamp01(state.commander_skill_charges / 3.0),
            _clamp01(state.free_shop_buys_left / 2.0),
            _clamp01(state.commander_special_progress),
        ])

    if config.feature_flags.use_lobby_bots:
        num_bots = max(1, int(config.raw.get("lobby_bots", {}).get("num_bots", 7)))
        alive_norm = _clamp01(state.alive_bots_count / num_bots)
        threat_ratio = _clamp01(state.lobby_assassin_threat_ratio)
        opp_assn_norm = (
            _clamp01(state.next_opp_assassin_count / 4.0)
            if state.next_opp_assassin_count >= 0
            else threat_ratio
        )
        opp_star_norm = (
            _clamp01(state.next_opp_avg_star / 3.0)
            if state.next_opp_avg_star >= 0.0
            else 0.5
        )
        opp_size_norm = (
            _clamp01(state.next_opp_board_size / max(1, max_board_slots))
            if state.next_opp_board_size >= 0
            else 0.5
        )
        obs.extend([alive_norm, threat_ratio, opp_assn_norm, opp_star_norm, opp_size_norm])

    # v3.0.0 optional enriched tail: 2x12 Go Go Card offer feature block + 7-dim Emblem one-hot (zero future leakage)
    if meta["obs_schema_version"] == "3.0.0":
        if config.feature_flags.use_cards:
            cat_map = meta["card_catalog_by_id"]
            for offer_pos in range(2):
                if state.card_phase_active and offer_pos < len(state.card_offers):
                    cid = state.card_offers[offer_pos]
                    cdef = cat_map.get(cid, {})
                    cfeat = _encode_card_offer_features(cdef, state.current_card_rarity, state, config)
                else:
                    cfeat = [0.0] * 12
                obs.extend(cfeat)
        if config.feature_flags.use_emblems:
            emblem_ids = meta["emblem_ids"]
            obs.extend([1.0 if eid == state.emblem_id else 0.0 for eid in emblem_ids])

    return obs


def legal_action_mask(state: GameState, config: MCGGConfig) -> List[int]:
    """Return binary mask (1=legal, 0=illegal) for all discrete actions."""
    layout = get_action_layout(config)
    mask = [0] * layout["total"]
    if state.done:
        return mask

    # During Go Go Card selection phase, only card pick/reroll actions are legal
    if config.feature_flags.use_cards and state.card_phase_active and layout["card_offset"] >= 0:
        c_off = layout["card_offset"]
        if len(state.card_offers) >= 1:
            mask[c_off] = 1
        if len(state.card_offers) >= 2:
            mask[c_off + 1] = 1
        if state.card_rerolls_left > 0:
            mask[c_off + 2] = 1
        if not any(mask):
            # Defensive fallback for corrupted CV card frames so MaskablePPO/ONNX never receives an all-zero mask
            mask[0] = 1
        return mask

    shop_slots = layout["shop_slots"]
    bench_size = layout["bench_size"]
    max_board_slots = layout["max_board_slots"]
    base_reroll_cost = int(config.economy["reroll_cost"])
    if state.free_rerolls_left > 0:
        eff_reroll_cost = 0
    else:
        eff_reroll_cost = max(1, base_reroll_cost - max(0, int(state.reroll_cost_discount)))
    xp_cost = int(config.economy["xp_buy_cost"])
    max_level = int(config.economy["max_level"])
    unit_map: Dict[str, UnitDef] = config.unit_by_id

    # 0: END_PREP is always legal while match is active
    mask[0] = 1

    # Enforce per-round prep action cap to prevent infinite zero-cost action loops
    max_prep = int(config.economy.get("max_prep_actions_per_round", 22))
    if state.prep_actions_this_round >= max_prep:
        return mask

    has_bench_space = any(b is None for b in state.bench)
    alice_fav = str(state.commander_state.get("alice_fav_uid", ""))
    for i in range(shop_slots):
        uid = state.shop[i] if i < len(state.shop) else None
        if uid is not None and uid in unit_map:
            is_free = (state.free_shop_buys_left > 0) or (
                i < len(state.shop_free_slots) and bool(state.shop_free_slots[i])
            )
            eff_cost = 0 if is_free else unit_map[uid].cost
            alice_stackable = bool(
                alice_fav and uid == alice_fav and any(u.unit_id == uid and u.star >= 2 for u in state.board)
            )
            if state.gold >= eff_cost and (has_bench_space or can_buy_and_merge(state, uid, config) or alice_stackable):
                mask[1 + i] = 1

    if state.gold >= eff_reroll_cost:
        mask[layout["reroll_idx"]] = 1

    if state.level < max_level and state.gold >= xp_cost:
        mask[layout["xp_idx"]] = 1

    can_deploy = len(state.board) < min(max_board_slots, state.level + state.bonus_capacity)
    for j in range(bench_size):
        if j < len(state.bench) and state.bench[j] is not None:
            if can_deploy:
                mask[layout["deploy_offset"] + j] = 1
            mask[layout["sell_offset"] + j] = 1

    # Board recall & direct board sell actions
    for k in range(min(len(state.board), max_board_slots)):
        if has_bench_space:
            mask[layout["recall_board_offset"] + k] = 1
        mask[layout["sell_board_offset"] + k] = 1

    # Compact 2-action team formations (at most one switch per round to prevent oscillation loops)
    if len(state.board) >= 2 and not state.formation_changed_this_round:
        f_off = layout["formation_offset"]
        if state.formation_id != 0:
            mask[f_off] = 1
        if state.formation_id != 1:
            mask[f_off + 1] = 1

    if config.feature_flags.use_items:
        max_items_per_unit = int(config.board.get("max_items_per_unit", 3))
        has_item_slot = any(len(u.items) < max_items_per_unit for u in state.board)
        if has_item_slot:
            for k in range(min(len(state.item_bag), layout["item_bag_size"])):
                mask[layout["equip_offset"] + k] = 1

        if layout["crystal_idx"] >= 0 and state.crystal_bag > 0 and len(state.board) > 0:
            if any(len(u.bonus_synergies) == 0 for u in state.board):
                mask[layout["crystal_idx"]] = 1

    if layout["cmd_skill_idx"] >= 0 and can_use_commander_skill(state, config):
        mask[layout["cmd_skill_idx"]] = 1

    return mask


def encode_card_offer_features(
    cdef: Dict[str, Any],
    state: GameState,
    syn_counts: Optional[Dict[str, int]] = None,
    copies_owned_map: Optional[Dict[str, int]] = None,
    config: Optional[MCGGConfig] = None,
    default_rarity: Optional[str] = None,
) -> List[float]:
    """Config-driven 12-dim Go Go Card offer encoder (`card_obs_encoding`)."""
    assert config is not None, "config is required for encode_card_offer_features"
    w = config.raw.get("card_obs_encoding", {})
    gold_norm = float(w.get("gold_norm", 35.0))
    w_gpr = float(w.get("gold_per_round_weight", 4.0))
    w_int = float(w.get("max_interest_weight", 3.0))
    exp_norm = float(w.get("exp_norm", 40.0))
    cap_norm = float(w.get("cap_norm", 2.0))
    item_norm = float(w.get("item_norm", 3.0))
    crystal_norm = float(w.get("crystal_norm", 2.0))
    hero_norm = float(w.get("hero_norm", 4.0))
    mirror_w = float(w.get("mirror_weight", 1.5))
    reroll_norm = float(w.get("reroll_norm", 16.0))
    combat_norm = float(w.get("combat_norm", 0.50))
    shield_div = float(w.get("shield_div", 100.0))
    heal_div = float(w.get("heal_div", 40.0))
    syn_mod_w = float(w.get("synergy_mod_weight", 0.7))
    hero_mod_w = float(w.get("hero_mod_weight", 0.5))

    rar = str(cdef.get("rarity", default_rarity or state.current_card_rarity)).lower()
    cfeat = [0.0] * 12
    cfeat[0] = 1.0 if rar == "blue" else 0.0
    cfeat[1] = 1.0 if rar == "purple" else 0.0
    cfeat[2] = 1.0 if rar == "orange" else 0.0

    rand_choices = cdef.get("random_gold_choices") or []
    rand_mean = (sum(float(x) for x in rand_choices) / len(rand_choices)) if rand_choices else 0.0
    temp_gold = float(cdef.get("temp_gold_per_round", 0.0)) * float(cdef.get("temp_gold_rounds", 0.0))
    gold_eq = (
        float(cdef.get("gold_gain", 0.0))
        + rand_mean
        + w_gpr * float(cdef.get("gold_per_round_bonus", 0.0))
        + temp_gold
        + w_int * float(cdef.get("max_interest_bonus", 0.0))
    )
    cfeat[3] = _clamp01(gold_eq / max(1e-6, gold_norm))
    cfeat[4] = _clamp01(float(cdef.get("exp_gain", 0.0)) / max(1e-6, exp_norm))
    cfeat[5] = _clamp01(float(cdef.get("extra_capacity", 0.0)) / max(1e-6, cap_norm))
    cfeat[6] = _clamp01(float(cdef.get("free_items", 0.0)) / max(1e-6, item_norm))

    crystal_val = float(cdef.get("free_crystals", 0.0)) + (1.0 if cdef.get("grant_specific_crystal_synergy") else 0.0)
    cfeat[7] = _clamp01(crystal_val / max(1e-6, crystal_norm))

    spec_uid = cdef.get("grant_specific_unit_id")
    star_bonus = max(0.0, float(cdef.get("grant_specific_unit_star", 1.0)) - 1.0)
    spec_val = (1.0 + 0.5 * star_bonus) if spec_uid else 0.0
    hero_val = float(cdef.get("free_heroes_count", 0.0)) + spec_val + mirror_w * float(cdef.get("mirror_clone_count", 0.0))
    cfeat[8] = _clamp01(hero_val / max(1e-6, hero_norm))

    cfeat[9] = _clamp01(
        (
            float(cdef.get("instant_free_rerolls", 0.0))
            + 3.0 * float(cdef.get("free_rerolls_per_round", 0.0))
            + 4.0 * float(cdef.get("reroll_cost_discount", 0.0))
        )
        / max(1e-6, reroll_norm)
    )

    combat_sum = (
        float(cdef.get("team_atk_bonus_pct", 0.0))
        + float(cdef.get("team_hp_bonus_pct", 0.0))
        + float(cdef.get("team_aspd_bonus_pct", 0.0))
        + float(cdef.get("team_lifesteal_bonus_pct", 0.0))
        + float(cdef.get("team_shield_bonus_pct", 0.0))
    )
    syn_mod = cdef.get("synergy_modifier")
    if isinstance(syn_mod, dict):
        combat_sum += syn_mod_w * sum(float(v) for k, v in syn_mod.items() if isinstance(v, (int, float)) and k != "min_count")
    hero_mod = cdef.get("hero_modifier")
    if isinstance(hero_mod, dict):
        combat_sum += hero_mod_w * sum(float(v) for v in hero_mod.values() if isinstance(v, (int, float)))
    combat_sum += float(cdef.get("commander_shield_gain", 0.0)) / max(1e-6, shield_div)
    combat_sum += float(cdef.get("commander_heal", 0.0)) / max(1e-6, heal_div)
    cfeat[10] = _clamp01(combat_sum / max(1e-6, combat_norm))

    # Dynamic board-fit alignment cfeat[11]
    if syn_counts is None or copies_owned_map is None:
        board_vals = list(state.board.values()) if isinstance(state.board, dict) else list(state.board)
        all_units = board_vals + list(state.bench)
        unit_map = {u.id: u for u in config.units}
        syn_counts = {}
        copies_owned_map = {}
        for u in all_units:
            if u is None:
                continue
            copies_owned_map[u.unit_id] = copies_owned_map.get(u.unit_id, 0) + 1
            udef = unit_map.get(u.unit_id)
            if udef is not None:
                for sid in udef.synergies:
                    syn_counts[sid] = syn_counts.get(sid, 0) + 1

    syn_thresholds = {s.id: list(s.thresholds) for s in config.synergies}
    unit_map = {u.id: u for u in config.units}
    fit_scores: List[float] = []

    target_syns: List[str] = []
    if cdef.get("grant_specific_crystal_synergy"):
        target_syns.append(str(cdef["grant_specific_crystal_synergy"]))
    if isinstance(syn_mod, dict) and syn_mod.get("synergy_id"):
        target_syns.append(str(syn_mod["synergy_id"]))
    for tsid in target_syns:
        cnt = int(syn_counts.get(tsid, 0))
        if (cnt + 1) in syn_thresholds.get(tsid, []):
            fit_scores.append(1.0)
        elif cnt >= 2:
            fit_scores.append(0.75)
        elif cnt == 1:
            fit_scores.append(0.45)
        else:
            fit_scores.append(0.15)

    target_uids: List[str] = []
    if spec_uid:
        target_uids.append(str(spec_uid))
    if isinstance(hero_mod, dict) and hero_mod.get("unit_id"):
        target_uids.append(str(hero_mod["unit_id"]))
    for tuid in target_uids:
        if copies_owned_map.get(tuid, 0) > 0:
            fit_scores.append(1.0)
        else:
            udef = unit_map.get(tuid)
            if udef is not None and any(syn_counts.get(s, 0) > 0 for s in udef.synergies):
                fit_scores.append(0.8)
            else:
                fit_scores.append(0.25)

    cfeat[11] = max(fit_scores) if fit_scores else 0.0
    return cfeat


def encode_observation_np(
    state: GameState,
    config: MCGGConfig,
    out: "Optional[Any]" = None,
) -> "Any":
    """Pre-allocated NumPy float32 observation encoder (0.0 drift vs `encode_observation`)."""
    import numpy as np

    obs_list = encode_observation(state, config)
    n = len(obs_list)
    if out is None or out.shape != (n,) or out.dtype != np.float32:
        buf = np.empty(n, dtype=np.float32)
    else:
        buf = out
    buf[:] = obs_list
    return buf
