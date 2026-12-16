"""Config-driven 20-Commander lifecycle & active-skill engine shared by MCGGSimEnv and LobbyManager.

Zero hardcoded commander IDs or balance constants: every passive hook, combat trigger,
and active skill dispatches purely on `cmd_def["skill_type"]` and parameters in
`configs/mcgg_config.json`, while preserving exact shared-pool copy conservation.
"""

from __future__ import annotations

import random
from typing import Any, Callable, Dict, List, Optional, Tuple

from src.config_loader import MCGGConfig
from src.state_schema import (
    UnitInstance,
    can_buy_and_merge,
    compute_active_synergies,
    get_merge_count_for_unit,
    release_unit_to_pool,
)


def stage_for_round(round_num: int) -> int:
    """Map round index 1..32 to MCGG Stage 1..5."""
    if round_num <= 4:
        return 1
    if round_num <= 11:
        return 2
    if round_num <= 18:
        return 3
    if round_num <= 25:
        return 4
    return 5


def init_commander_runtime(
    cmd_def: Dict[str, Any],
    entity: Any,
    config: MCGGConfig,
    grant_random_items_fn: Callable[[int], None],
) -> None:
    """Initialize commander charges, starting items, exclusive items, and state dict."""
    entity.commander_shield = 0
    entity.free_shop_buys_left = 0
    entity.commander_state = {}
    entity.commander_special_progress = 0.0
    if not cmd_def:
        entity.commander_skill_charges = 0
        return

    entity.commander_skill_charges = int(cmd_def.get("initial_charges", 0))
    start_items = int(cmd_def.get("starting_free_items", 0))
    if start_items > 0:
        grant_random_items_fn(start_items)

    bag_cap = int(config.board.get("item_bag_size", 6))
    for ex_id in cmd_def.get("starting_exclusive_items", []):
        if len(entity.item_bag) < bag_cap:
            entity.item_bag.append(str(ex_id))
    update_commander_progress(cmd_def, entity)


def update_commander_progress(cmd_def: Dict[str, Any], entity: Any) -> None:
    """Update normalized [0.0, 1.0] commander_special_progress for observation encoding."""
    if not cmd_def:
        entity.commander_special_progress = 0.0
        return
    stype = str(cmd_def.get("skill_type", ""))
    cs = entity.commander_state
    val = 0.0
    if stype == "mirror_shard_economy":
        denom = max(1, int(cmd_def.get("shards_per_mirror", 7)))
        val = float(cs.get("aamon_shards", 0)) / denom
    elif stype == "shadow_ritual":
        denom = max(1, len(cmd_def.get("ritual_costs", [1, 2, 3, 4])))
        val = float(cs.get("moskov_step", 0)) / denom
    elif stype == "active_loot_hook":
        denom = max(1, int(cmd_def.get("max_loot_slots", 3)))
        val = float(len(cs.get("franco_loot", []))) / denom
    elif stype == "death_defy_and_dmg_gold":
        denom = max(1, int(cmd_def.get("max_dmg_gold_triggers", 3)))
        val = float(cs.get("nana_triggers", 0)) / denom
    elif stype == "combat_hologram_laser":
        denom = max(1.0, float(cmd_def.get("hero_reward_dmg_threshold", 6500.0)))
        val = float(cs.get("layla_dmg", 0.0)) / denom
    elif stype == "alice_stat_stacking":
        max_st = max(1, int(cmd_def.get("max_stacks", 12)))
        top_st = max((u.alice_stacks for u in entity.board), default=0)
        val = float(top_st) / max_st
    elif stype == "combat_dueling_ring":
        max_st = max(1, int(cmd_def.get("max_win_stacks", 11)))
        top_duel = max((int(u.ling_duel_stacks) for u in entity.board), default=int(cs.get("ling_duel_wins", 0)))
        val = float(top_duel) / max_st
    entity.commander_special_progress = max(0.0, min(1.0, val))


def on_commander_level_up(cmd_def: Dict[str, Any], entity: Any, new_level: int) -> None:
    """Grant level-up triggered commander skill charges (e.g., Vale Lv.4..10)."""
    if not cmd_def:
        return
    if str(cmd_def.get("skill_type", "")) == "active_synergy_shop":
        charge_lvls = set(int(x) for x in cmd_def.get("charge_on_levels", []))
        claimed = entity.commander_state.setdefault("vale_levels_claimed", [])
        if new_level in charge_lvls and new_level not in claimed:
            claimed.append(new_level)
            entity.commander_skill_charges += 1


def _give_unit_from_pool(
    uid: str,
    entity: Any,
    pool_remaining: Dict[str, int],
    config: MCGGConfig,
    merge_fn: Callable[[Optional[UnitInstance]], float],
    allow_clone_overflow: bool = False,
) -> float:
    """Draw 1 copy of `uid` from shared pool (or mint a tracked clone when pool==0 and overflow allowed)."""
    from_pool = pool_remaining.get(uid, 0) > 0
    overflow_ok = bool(allow_clone_overflow and config.economy.get("allow_pool_overflow_on_clone", True))
    if not from_pool and not overflow_ok:
        return 0.0

    has_bench = any(b is None for b in entity.bench)
    can_merge_full = (not has_bench) and hasattr(entity, "board") and can_buy_and_merge(entity, uid, config)
    if not has_bench and not can_merge_full:
        return 0.0

    if from_pool:
        pool_remaining[uid] -= 1
        new_inst = UnitInstance(unit_id=uid, star=1, cloned_copies=0)
    else:
        new_inst = UnitInstance(unit_id=uid, star=1, cloned_copies=1)
        if hasattr(entity, "minted_clone_copies"):
            entity.minted_clone_copies = int(entity.minted_clone_copies) + 1

    if has_bench:
        entity.bench[entity.bench.index(None)] = new_inst
        return float(merge_fn(None))
    return float(merge_fn(new_inst))


def on_commander_round_start(
    cmd_def: Dict[str, Any],
    entity: Any,
    round_num: int,
    shop: List[Optional[str]],
    pool_remaining: Dict[str, int],
    config: MCGGConfig,
    rng: random.Random,
    match_bonus_synergies: Dict[str, List[str]],
    merge_fn: Callable[[Optional[UnitInstance]], float],
) -> float:
    """Execute round-start passive/charge hooks for the entity's commander."""
    entity.free_shop_buys_left = 0
    shop_slots = int(config.economy["shop_slots"])
    if hasattr(entity, "shop_free_slots"):
        entity.shop_free_slots = [False] * shop_slots
    if not cmd_def:
        return 0.0

    extra_reward = 0.0
    stype = str(cmd_def.get("skill_type", ""))
    cs = entity.commander_state
    unit_map = config.unit_by_id

    # Guinevere: 23% chance for 1 free hero in shop after auto-refresh
    if stype == "free_shop_refresh" and hasattr(entity, "shop_free_slots"):
        prob = float(cmd_def.get("free_shop_slot_prob", 0.23))
        non_empty = [i for i, uid in enumerate(shop) if uid is not None]
        if non_empty and rng.random() < prob:
            entity.shop_free_slots[rng.choice(non_empty)] = True

    # Dyrroth: gain 1 devour charge every 3 rounds starting at Round 3 (I-3)
    elif stype == "active_devour_upgrade":
        unlock = int(cmd_def.get("unlock_round", 3))
        interval = max(1, int(cmd_def.get("charge_interval_rounds", 3)))
        if round_num >= unlock and (round_num - unlock) % interval == 0:
            entity.commander_skill_charges = min(2, entity.commander_skill_charges + 1)

    # Alice: gain 1 Abyssal Gaze charge on exact Rounds I-1 (1), II-1 (5), III-1 (12)
    elif stype == "alice_stat_stacking":
        charge_rounds = [int(r) for r in cmd_def.get("charge_rounds", [1, 5, 12])]
        claimed_r = cs.setdefault("alice_charge_rounds_claimed", [])
        if round_num in charge_rounds and round_num not in claimed_r:
            claimed_r.append(round_num)
            entity.commander_skill_charges += 1

    # Gusion: bonus charge at Stage III (Round 12)
    elif stype == "active_role_sigil":
        if round_num == int(cmd_def.get("bonus_charge_round", 12)):
            entity.commander_skill_charges += 1

    # Paquito: Boxing Gloves on I-4 (3G), II-6 (4G), III-6 (5G)
    elif stype == "boxing_glove_clones":
        g_map = cmd_def.get("glove_rounds_to_cost", {})
        if str(round_num) in g_map:
            gloves = cs.setdefault("paquito_gloves", [])
            gloves.append(int(g_map[str(round_num)]))
            entity.commander_skill_charges = len(gloves)

    # Moskov: Shadow Ritual progression (1G -> 2G -> 3G -> 4G -> +5G each, then +15% empower + 2 clones)
    elif stype == "shadow_ritual" and not cs.get("moskov_done", False):
        costs_req = [int(c) for c in cmd_def.get("ritual_costs", [1, 2, 3, 4])]
        step_idx = int(cs.get("moskov_step", 0))
        owned_costs = {
            unit_map[u.unit_id].cost
            for u in list(entity.board) + [b for b in entity.bench if b is not None]
            if u.unit_id in unit_map
        }
        while step_idx < len(costs_req) and costs_req[step_idx] in owned_costs:
            entity.gold += int(cmd_def.get("gold_per_step", 5))
            step_idx += 1
        cs["moskov_step"] = step_idx
        if step_idx >= len(costs_req):
            cs["moskov_done"] = True
            if entity.board:
                carry = max(entity.board, key=lambda u: (u.star, unit_map[u.unit_id].cost))
                carry.shadow_empowered = True
                for _ in range(int(cmd_def.get("clone_copies_on_complete", 2))):
                    extra_reward += _give_unit_from_pool(
                        carry.unit_id, entity, pool_remaining, config, merge_fn, allow_clone_overflow=True
                    )

    # Layla: deliver pending synergy heroes earned from 6500 hologram DMG threshold
    elif stype == "combat_hologram_laser":
        pending = int(cs.get("layla_pending_heroes", 0))
        if pending > 0:
            syn_counts = compute_active_synergies(entity.board, config, match_bonus_synergies)
            top_syn = max(syn_counts.keys(), key=lambda s: syn_counts.get(s, 0), default="")
            for _ in range(pending):
                cands = [
                    u.id for u in config.units
                    if u.shop_rollable and pool_remaining.get(u.id, 0) > 0 and (not top_syn or top_syn in u.synergies)
                ]
                if not cands:
                    cands = [u.id for u in config.units if u.shop_rollable and pool_remaining.get(u.id, 0) > 0]
                if cands:
                    extra_reward += _give_unit_from_pool(rng.choice(cands), entity, pool_remaining, config, merge_fn)
            cs["layla_pending_heroes"] = 0

    update_commander_progress(cmd_def, entity)
    return extra_reward


def on_commander_merge_2star(cmd_def: Dict[str, Any], entity: Any) -> None:
    """Trigger commander hooks when a hero reaches 2-Star (e.g., Aamon Shard -> Mirror Device + 12G)."""
    if not cmd_def:
        return
    if str(cmd_def.get("skill_type", "")) == "mirror_shard_economy":
        cs = entity.commander_state
        max_m = int(cmd_def.get("max_mirrors_created", 2))
        created = int(cs.get("aamon_mirrors_created", 0))
        if created < max_m:
            shards = int(cs.get("aamon_shards", 0)) + 1
            need = max(1, int(cmd_def.get("shards_per_mirror", 7)))
            if shards >= need:
                shards -= need
                cs["aamon_mirrors_created"] = created + 1
                entity.commander_skill_charges += 1
                entity.gold += int(cmd_def.get("gold_on_mirror_create", 12))
            cs["aamon_shards"] = shards
        update_commander_progress(cmd_def, entity)


def apply_commander_hp_damage(
    cmd_def: Dict[str, Any],
    entity: Any,
    raw_dmg: int,
    grant_random_items_fn: Callable[[int], None],
) -> int:
    """Apply damage through commander_shield (Franco) and Nana death-defy / DMG-to-gold hooks."""
    dmg = max(0, int(raw_dmg))
    if dmg <= 0:
        return 0
    if entity.commander_shield > 0:
        absorbed = min(entity.commander_shield, dmg)
        entity.commander_shield -= absorbed
        dmg -= absorbed
    hp_before = int(entity.hp)
    entity.hp = max(0, hp_before - dmg)

    if cmd_def and str(cmd_def.get("skill_type", "")) == "death_defy_and_dmg_gold":
        cs = entity.commander_state
        if entity.hp <= 0 and bool(cmd_def.get("death_defy_once", True)) and not cs.get("nana_revived", False):
            cs["nana_revived"] = True
            entity.hp = 1

        actual_lost = max(0, hp_before - entity.hp)
        if actual_lost > 0:
            step_dmg = max(1, int(cmd_def.get("dmg_step_for_gold", 10)))
            max_trigs = int(cmd_def.get("max_dmg_gold_triggers", 3))
            trigs = int(cs.get("nana_triggers", 0))
            accum = int(cs.get("nana_dmg_taken", 0)) + actual_lost
            while accum >= step_dmg and trigs < max_trigs:
                accum -= step_dmg
                trigs += 1
                entity.gold += int(cmd_def.get("gold_per_dmg_step", 8))
                if trigs == max_trigs:
                    bonus_it = int(cmd_def.get("bonus_items_on_max_triggers", 1))
                    if bonus_it > 0:
                        grant_random_items_fn(bonus_it)
            cs["nana_dmg_taken"] = accum
            cs["nana_triggers"] = trigs
        update_commander_progress(cmd_def, entity)
    return max(0, hp_before - entity.hp)


def on_commander_post_combat(
    cmd_def: Dict[str, Any],
    entity: Any,
    round_num: int,
    opp_board: List[UnitInstance],
    cmd_dmg_dealt: float,
    enemy_kills: int,
    config: MCGGConfig,
    rng: random.Random,
    won: bool = True,
    is_creep_round: bool = False,
) -> None:
    """Apply post-combat commander hooks (Franco loot hook, Layla DMG tracker, Wanwan kill gold, Ling duel win)."""
    if not cmd_def:
        return
    stype = str(cmd_def.get("skill_type", ""))
    cs = entity.commander_state
    unit_map = config.unit_by_id
    allow_on_creep = bool(cmd_def.get("allow_on_creep", stype not in ("combat_dueling_ring", "active_loot_hook", "combat_tiger_pounce")))
    if is_creep_round and not allow_on_creep:
        update_commander_progress(cmd_def, entity)
        return

    if stype == "active_loot_hook" and round_num >= int(cmd_def.get("unlock_round", 3)) and opp_board:
        max_loot = int(cmd_def.get("max_loot_slots", 3))
        loot = cs.setdefault("franco_loot", [])
        if len(loot) < max_loot:
            hooked = rng.choice(opp_board)
            h_cost = unit_map[hooked.unit_id].cost if hooked.unit_id in unit_map else 1
            loot.append(min(5, max(1, h_cost)))
            entity.commander_skill_charges = 1
    elif stype == "combat_hologram_laser" and cmd_dmg_dealt > 0.0:
        thresh = max(100.0, float(cmd_def.get("hero_reward_dmg_threshold", 6500.0)))
        accum = float(cs.get("layla_dmg", 0.0)) + float(cmd_dmg_dealt)
        while accum >= thresh:
            accum -= thresh
            cs["layla_pending_heroes"] = int(cs.get("layla_pending_heroes", 0)) + 1
        cs["layla_dmg"] = accum
    elif stype == "combat_tiger_pounce" and enemy_kills > 0:
        per_k = int(cmd_def.get("gold_per_kill", 1))
        cap_g = int(cmd_def.get("max_kill_gold_per_round", 3))
        entity.gold += min(cap_g, enemy_kills * per_k)
    elif stype == "combat_dueling_ring" and won and not is_creep_round and entity.board:
        max_w = int(cmd_def.get("max_win_stacks", 11))
        duelist = max(
            entity.board,
            key=lambda u: (u.star, unit_map[u.unit_id].cost if u.unit_id in unit_map else 1, u.ling_duel_stacks),
        )
        duelist.ling_duel_stacks = min(max_w, int(duelist.ling_duel_stacks) + 1)
        cs["ling_duel_wins"] = max((int(u.ling_duel_stacks) for u in entity.board), default=0)

    update_commander_progress(cmd_def, entity)


def compute_commander_round_end_bonuses(
    cmd_def: Dict[str, Any],
    entity: Any,
    round_num: int,
) -> Tuple[int, int]:
    """Return (bonus_gold, bonus_xp) at round end (e.g., Lancelot stage gold + unspent gold -> XP)."""
    if not cmd_def:
        return 0, 0
    bonus_gold = int(cmd_def.get("gold_per_round", 0))
    bonus_xp = int(cmd_def.get("extra_exp_per_round", 0))

    if str(cmd_def.get("skill_type", "")) == "no_interest_stage_gold_xp":
        st = stage_for_round(round_num)
        stage_tbl = cmd_def.get("stage_gold_bonus", {})
        bonus_gold += int(stage_tbl.get(str(st), 5))
        if bool(cmd_def.get("convert_all_unspent_gold_to_xp", True)) and entity.gold > 0:
            max_xp = int(cmd_def.get("max_unspent_xp_per_round", 12))
            converted = min(max_xp, int(entity.gold))
            entity.gold -= converted
            bonus_xp += converted
    return bonus_gold, bonus_xp


def execute_commander_active_skill(
    cmd_def: Dict[str, Any],
    entity: Any,
    shop: List[Optional[str]],
    pool_remaining: Dict[str, int],
    config: MCGGConfig,
    rng: random.Random,
    return_shop_fn: Callable[[List[Optional[str]], Dict[str, int]], None],
    apply_xp_fn: Callable[[int], None],
    return_items_fn: Callable[[List[str]], None],
    merge_fn: Callable[[Optional[UnitInstance]], float],
) -> Tuple[List[Optional[str]], float]:
    """Execute unified USE_COMMANDER_SKILL cleanly with exact shared-pool conservation."""
    if not cmd_def or entity.commander_skill_charges <= 0:
        return shop, 0.0

    stype = str(cmd_def.get("skill_type", ""))
    cs = entity.commander_state
    unit_map = config.unit_by_id
    shop_slots = int(config.economy["shop_slots"])
    extra_reward = 0.0

    # 1. Aamon: Mirror Device prioritizes 8/9-copy 3★ finisher or 4G/5G carry over 1-cost filler
    allow_overflow = bool(config.economy.get("allow_pool_overflow_on_clone", True))
    if stype == "mirror_shard_economy":
        has_bench_sp = any(b is None for b in entity.bench)
        cands = [
            u for u in entity.board
            if (pool_remaining.get(u.unit_id, 0) > 0 or allow_overflow)
            and (has_bench_sp or can_buy_and_merge(entity, u.unit_id, config))
        ]
        if cands:
            owned_copies: Dict[str, int] = {}
            for inst in entity.board:
                mc_i = get_merge_count_for_unit(inst.unit_id, config)
                owned_copies[inst.unit_id] = owned_copies.get(inst.unit_id, 0) + (mc_i ** (inst.star - 1))
            for inst in entity.bench:
                if inst is not None:
                    mc_i = get_merge_count_for_unit(inst.unit_id, config)
                    owned_copies[inst.unit_id] = owned_copies.get(inst.unit_id, 0) + (mc_i ** (inst.star - 1))

            def _aamon_key(u: UnitInstance) -> Tuple[int, int, int, int]:
                mc_u = get_merge_count_for_unit(u.unit_id, config)
                completes_3s = 1 if owned_copies.get(u.unit_id, 0) == (mc_u * mc_u - 1) else 0
                is_high_cost = 1 if unit_map[u.unit_id].cost >= 4 else 0
                return (completes_3s, is_high_cost, unit_map[u.unit_id].cost, u.star)

            target = max(cands, key=_aamon_key)
            extra_reward += _give_unit_from_pool(
                target.unit_id, entity, pool_remaining, config, merge_fn, allow_clone_overflow=True
            )
            entity.commander_skill_charges -= 1

    # 2. Alice: Crimson Grace prioritizes highest-cost/highest-star carry (+1 bonus stack if 2★+ and pool allows)
    elif stype == "alice_stat_stacking":
        max_st = int(cmd_def.get("max_stacks", 12))
        cands = [u for u in entity.board if u.alice_stacks < max_st and pool_remaining.get(u.unit_id, 0) > 0]
        if cands:
            target = max(cands, key=lambda u: (unit_map[u.unit_id].cost, u.star, u.alice_stacks))
            cs["alice_fav_uid"] = target.unit_id
            pool_remaining[target.unit_id] -= 1
            target.alice_stacks += 1
            if target.star >= 2 and target.alice_stacks < max_st and pool_remaining.get(target.unit_id, 0) > 0:
                pool_remaining[target.unit_id] -= 1
                target.alice_stacks += 1
            entity.commander_skill_charges -= 1
            cs["alice_cooldown"] = int(cmd_def.get("cooldown_rounds", 4))

    # 3. Dyrroth: Devour lowest-value 1★ hero -> +2 XP + higher-cost hero (2 heroes every 2nd devour)
    elif stype == "active_devour_upgrade":
        victim: Optional[UnitInstance] = None
        bench_1s = [(i, b) for i, b in enumerate(entity.bench) if b is not None and b.star == 1]
        if bench_1s:
            b_idx, victim = min(bench_1s, key=lambda pair: unit_map[pair[1].unit_id].cost)
            entity.bench[b_idx] = None
        else:
            board_1s = [(i, u) for i, u in enumerate(entity.board) if u.star == 1]
            if len(entity.board) >= 2 and board_1s:
                k_idx, victim = min(board_1s, key=lambda pair: unit_map[pair[1].unit_id].cost)
                entity.board.pop(k_idx)
        if victim is not None:
            v_udef = unit_map[victim.unit_id]
            release_unit_to_pool(victim, entity, pool_remaining, config)
            if victim.items:
                return_items_fn(victim.items)
            apply_xp_fn(int(cmd_def.get("xp_per_devour", 2)))
            devours = int(cs.get("dyroth_devours", 0)) + 1
            cs["dyroth_devours"] = devours
            target_cost = min(5, v_udef.cost + 1)
            grant_cnt = 2 if (devours % max(1, int(cmd_def.get("double_grant_every_n", 2))) == 0) else 1
            v_syns = set(v_udef.synergies)
            for _ in range(grant_cnt):
                cands = [
                    u.id for u in config.units
                    if u.shop_rollable
                    and u.cost == target_cost
                    and pool_remaining.get(u.id, 0) > 0
                    and (grant_cnt == 1 or bool(set(u.synergies) & v_syns))
                ]
                if not cands:
                    cands = [
                        u.id for u in config.units
                        if u.shop_rollable and u.cost == target_cost and pool_remaining.get(u.id, 0) > 0
                    ]
                if cands:
                    extra_reward += _give_unit_from_pool(rng.choice(cands), entity, pool_remaining, config, merge_fn)
            entity.commander_skill_charges -= 1

    # 4. Franco: Convert stored Hook Loot into Gold + Commander Shield
    elif stype == "active_loot_hook":
        loot = list(cs.get("franco_loot", []))
        if loot:
            entity.gold += sum(loot) + len(loot) * int(cmd_def.get("bonus_gold_per_loot", 1))
            entity.commander_shield += len(loot) * int(cmd_def.get("shield_per_loot", 1))
            cs["franco_loot"] = []
            entity.commander_skill_charges = 0

    # 5. Gusion: Grant random Role synergy to highest-star board unit + 8G
    elif stype == "active_role_sigil":
        elig = [u for u in entity.board if len(u.bonus_synergies) == 0]
        if elig:
            target = max(elig, key=lambda u: (u.star, unit_map[u.unit_id].cost))
            role_syns = [
                str(s["id"]) for s in config.raw.get("synergies", [])
                if str(s.get("category", "")).lower() == "role" and str(s["id"]) not in unit_map[target.unit_id].synergies
            ]
            if role_syns:
                target.bonus_synergies.append(rng.choice(role_syns))
            entity.gold += int(cmd_def.get("gold_on_use", 8))
            entity.commander_skill_charges -= 1

    # 6. Harley: Midas Touch! Fill shop with 5x 5-Gold heroes + 2 free buys
    elif stype == "active_five_cost_shop":
        cost_tier = int(cmd_def.get("shop_cost_tier", 5))
        owned_3star = {u.unit_id for u in entity.board if u.star >= 3} | {
            u.unit_id for u in entity.bench if u is not None and u.star >= 3
        }
        return_shop_fn(shop, pool_remaining)
        new_shop: List[Optional[str]] = []
        for _ in range(shop_slots):
            cands = [
                u.id
                for u in config.units
                if u.shop_rollable
                and u.cost == cost_tier
                and pool_remaining.get(u.id, 0) > 0
                and u.id not in owned_3star
            ]
            if not cands:
                cands = [
                    u.id
                    for u in config.units
                    if u.shop_rollable and u.cost == cost_tier and pool_remaining.get(u.id, 0) > 0
                ]
            if cands:
                picked = rng.choices(cands, weights=[pool_remaining[u] for u in cands], k=1)[0]
                pool_remaining[picked] -= 1
                new_shop.append(picked)
            else:
                new_shop.append(None)
        shop = new_shop
        entity.free_shop_buys_left += int(cmd_def.get("free_buys_granted", 2))
        entity.commander_skill_charges -= 1

    # 7. Lunox: Grant Blessing (+1 count to unit's Role or Faction) + 2 synergy heroes + 2G
    elif stype == "active_blessing_grant":
        elig = [u for u in entity.board if u.blessed_synergy is None]
        if elig:
            target = max(elig, key=lambda u: (u.star, unit_map[u.unit_id].cost))
            t_syns = list(unit_map[target.unit_id].synergies)
            if t_syns:
                chosen_syn = rng.choice(t_syns)
                target.blessed_synergy = chosen_syn
                for _ in range(int(cmd_def.get("bonus_heroes_count", 2))):
                    cands = [
                        u.id for u in config.units
                        if u.shop_rollable and chosen_syn in u.synergies and pool_remaining.get(u.id, 0) > 0
                    ]
                    if cands:
                        extra_reward += _give_unit_from_pool(rng.choice(cands), entity, pool_remaining, config, merge_fn)
            entity.gold += int(cmd_def.get("gold_on_use", 2))
            entity.commander_skill_charges -= 1

    # 8. Minotaur: Enhance 1 equipped item (+50% stats) + 3G
    elif stype == "active_enhance_equipment":
        elig = [u for u in entity.board if len(u.items) > u.enhanced_items]
        if elig:
            target = max(elig, key=lambda u: (u.star, unit_map[u.unit_id].cost, len(u.items)))
            target.enhanced_items += 1
            entity.gold += int(cmd_def.get("gold_per_enhance", 3))
            entity.commander_skill_charges -= 1

    # 9. Paquito: Equip Boxing Glove to matching-cost hero -> grant 2 copies (supports pool overflow when contested)
    elif stype == "boxing_glove_clones":
        gloves = list(cs.get("paquito_gloves", []))
        all_u = list(entity.board) + [b for b in entity.bench if b is not None]
        has_bench_sp = any(b is None for b in entity.bench)
        used_cost: Optional[int] = None
        target: Optional[UnitInstance] = None
        for g_cost in gloves:
            cands = [
                u for u in all_u
                if u.unit_id in unit_map
                and unit_map[u.unit_id].cost == g_cost
                and (pool_remaining.get(u.unit_id, 0) > 0 or allow_overflow)
                and (has_bench_sp or can_buy_and_merge(entity, u.unit_id, config))
            ]
            if cands:
                used_cost = g_cost
                target = max(cands, key=lambda u: (u.star, u in entity.board))
                break
        if used_cost is not None and target is not None:
            gloves.remove(used_cost)
            cs["paquito_gloves"] = gloves
            for _ in range(int(cmd_def.get("clone_copies_per_glove", 2))):
                extra_reward += _give_unit_from_pool(
                    target.unit_id, entity, pool_remaining, config, merge_fn, allow_clone_overflow=True
                )
            entity.commander_skill_charges = len(gloves)

    # 10. Vale: Updraft synergy-matched shop refresh + 1 free buy
    elif stype == "active_synergy_shop" and entity.board:
        anchor = max(entity.board, key=lambda u: (u.star, unit_map[u.unit_id].cost))
        anchor_syns = set(unit_map[anchor.unit_id].synergies)
        owned_3star = {u.unit_id for u in entity.board if u.star >= 3} | {
            u.unit_id for u in entity.bench if u is not None and u.star >= 3
        }
        return_shop_fn(shop, pool_remaining)
        new_shop = []
        for _ in range(shop_slots):
            cands = [
                u.id
                for u in config.units
                if u.shop_rollable
                and pool_remaining.get(u.id, 0) > 0
                and bool(set(u.synergies) & anchor_syns)
                and u.id not in owned_3star
            ]
            if not cands:
                cands = [
                    u.id
                    for u in config.units
                    if u.shop_rollable
                    and pool_remaining.get(u.id, 0) > 0
                    and bool(set(u.synergies) & anchor_syns)
                ]
            if not cands:
                cands = [
                    u.id
                    for u in config.units
                    if u.shop_rollable and pool_remaining.get(u.id, 0) > 0 and u.id not in owned_3star
                ]
            if not cands:
                cands = [u.id for u in config.units if u.shop_rollable and pool_remaining.get(u.id, 0) > 0]
            if cands:
                picked = rng.choices(cands, weights=[pool_remaining[u] for u in cands], k=1)[0]
                pool_remaining[picked] -= 1
                new_shop.append(picked)
            else:
                new_shop.append(None)
        shop = new_shop
        entity.free_shop_buys_left += int(cmd_def.get("free_buys_granted", 1))
        entity.commander_skill_charges -= 1

    update_commander_progress(cmd_def, entity)
    return shop, extra_reward
