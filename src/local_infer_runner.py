"""Advisory-only local inference runner for MCGG RL pipeline (v2)."""

from __future__ import annotations

import argparse
import logging

logger = logging.getLogger(__name__)
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from src.card_engine import (
    get_effective_max_interest,
    get_effective_reroll_cost,
    resolve_card_obs_archetype,
    score_card_offer,
)
from src.config_loader import MCGGConfig, load_config, resolve_project_root
from src.cv_stub_and_guard import (
    DEFAULT_SAFETY_POLICY,
    assert_advisory_only,
    parse_cv_observation_stub,
)
from src.state_schema import (
    GameState,
    UnitInstance,
    can_buy_and_merge,
    compute_active_synergies,
    encode_observation,
    get_action_layout,
    get_commander_extra_synergies,
    get_merge_count_for_unit,
    legal_action_mask,
    select_optimal_item_target,
)


def describe_action(action: int, state: GameState, config: MCGGConfig) -> str:
    """Translate discrete action index into a human-readable advisory label."""
    layout = get_action_layout(config)
    shop_slots = layout["shop_slots"]

    if action == 0:
        return "END_PREP (start combat round)"
    if 1 <= action <= shop_slots:
        slot = action - 1
        uid = state.shop[slot] if slot < len(state.shop) else None
        name = config.unit_by_id[uid].name if uid and uid in config.unit_by_id else str(uid)
        return f"BUY_SHOP_SLOT_{slot + 1} ({name})"
    if action == layout["reroll_idx"]:
        return "REROLL_SHOP"
    if action == layout["xp_idx"]:
        return "BUY_XP"
    if layout["deploy_offset"] <= action < layout["sell_offset"]:
        b_idx = action - layout["deploy_offset"]
        inst = state.bench[b_idx] if b_idx < len(state.bench) else None
        extra = f" ({config.unit_by_id[inst.unit_id].name} {inst.star}★)" if inst and inst.unit_id in config.unit_by_id else ""
        return f"DEPLOY_BENCH_SLOT_{b_idx + 1}{extra}"
    if layout["sell_offset"] <= action < layout["recall_board_offset"]:
        b_idx = action - layout["sell_offset"]
        inst = state.bench[b_idx] if b_idx < len(state.bench) else None
        extra = f" ({config.unit_by_id[inst.unit_id].name} {inst.star}★)" if inst and inst.unit_id in config.unit_by_id else ""
        return f"SELL_BENCH_SLOT_{b_idx + 1}{extra}"
    if layout["recall_board_offset"] <= action < layout["sell_board_offset"]:
        k = action - layout["recall_board_offset"]
        inst = state.board[k] if k < len(state.board) else None
        extra = f" ({config.unit_by_id[inst.unit_id].name} {inst.star}★)" if inst and inst.unit_id in config.unit_by_id else ""
        return f"RECALL_BOARD_SLOT_{k + 1}{extra}"
    if layout["sell_board_offset"] <= action < layout["formation_offset"]:
        k = action - layout["sell_board_offset"]
        inst = state.board[k] if k < len(state.board) else None
        extra = f" ({config.unit_by_id[inst.unit_id].name} {inst.star}★)" if inst and inst.unit_id in config.unit_by_id else ""
        return f"SELL_BOARD_SLOT_{k + 1}{extra}"
    if layout["formation_offset"] <= action < layout["equip_offset"]:
        f_id = action - layout["formation_offset"]
        return "FORMATION_STANDARD_PROTECT" if f_id == 0 else "FORMATION_ANTI_ASSASSIN"
    if layout["item_bag_size"] > 0 and layout["equip_offset"] <= action < layout["equip_offset"] + layout["item_bag_size"]:
        i_idx = action - layout["equip_offset"]
        return f"EQUIP_ITEM_SLOT_{i_idx + 1}"
    if layout["crystal_idx"] >= 0 and action == layout["crystal_idx"]:
        return "USE_CHOICE_MAGIC_CRYSTAL"
    if layout["card_offset"] >= 0 and layout["card_offset"] <= action < layout["card_offset"] + 3:
        c_act = action - layout["card_offset"]
        if c_act in (0, 1):
            offer_name = state.card_offers[c_act] if c_act < len(state.card_offers) else "unknown"
            return f"PICK_GOGO_CARD_{c_act + 1} ({offer_name})"
        return "REROLL_GOGO_CARDS"
    if layout.get("cmd_skill_idx", -1) >= 0 and action == layout["cmd_skill_idx"]:
        cmd_name = next(
            (str(c.get("name", c.get("id"))) for c in config.raw.get("commander_archetypes", []) if c.get("id") == state.commander_id),
            state.commander_id or "Commander",
        )
        return f"USE_COMMANDER_SKILL ({cmd_name})"
    return f"UNKNOWN_ACTION_{action}"


def _heuristic_fallback_action(state: GameState, mask: List[int], config: MCGGConfig) -> int:
    """Pair/synergy/interest-aware deterministic baseline (`GreedyEconomyMergeBaseline`)."""
    layout = get_action_layout(config)
    unit_map = config.unit_by_id

    # 1. Pick highest-priority Go Go Card archetype
    if layout["card_offset"] >= 0 and state.card_phase_active:
        pref = {
            "exp_or_capacity": 6,
            "combat_buff": 5,
            "equipment": 4,
            "economy": 3,
            "synergy": 2,
            "hero_recruit": 1,
        }
        best_c = None
        best_score = -1
        for k in range(2):
            act = layout["card_offset"] + k
            if mask[act] == 1:
                c_key = resolve_card_obs_archetype(state.card_offers[k], config) if k < len(state.card_offers) else ""
                sc = pref.get(c_key, 0)
                if sc > best_score:
                    best_score = sc
                    best_c = act
        if best_c is not None:
            return best_c

    # 2. Use crystal, equip items, & trigger active Commander Skill when legal
    if layout["crystal_idx"] >= 0 and mask[layout["crystal_idx"]] == 1:
        return layout["crystal_idx"]

    for k in range(layout["item_bag_size"]):
        if mask[layout["equip_offset"] + k] == 1:
            return layout["equip_offset"] + k

    cmd_idx = layout.get("cmd_skill_idx", -1)
    if cmd_idx >= 0 and mask[cmd_idx] == 1:
        if state.commander_id != "franco" or len(state.commander_state.get("franco_loot", [])) >= 2 or state.hp <= 40:
            return cmd_idx

    syn_counts = compute_active_synergies(state.board, config, state.match_bonus_synergies)

    # 3. Deploy strongest bench unit if board has space
    best_deploy: Optional[Tuple[Tuple[int, int, int], int]] = None
    for j in range(layout["bench_size"]):
        act = layout["deploy_offset"] + j
        if mask[act] == 1 and j < len(state.bench) and state.bench[j] is not None:
            inst = state.bench[j]
            udef = unit_map[inst.unit_id]
            syn_overlap = sum(syn_counts.get(s, 0) for s in udef.synergies)
            key = (inst.star, syn_overlap, udef.cost)
            if best_deploy is None or key > best_deploy[0]:
                best_deploy = (key, act)
    if best_deploy is not None:
        return best_deploy[1]

    # Count owned copies of each unit across board + bench
    owned_counts: Dict[str, int] = {}
    for u in state.board:
        owned_counts[u.unit_id] = owned_counts.get(u.unit_id, 0) + 1
    for u in state.bench:
        if u is not None:
            owned_counts[u.unit_id] = owned_counts.get(u.unit_id, 0) + 1

    # 4. Always buy any shop unit that triggers an immediate merge (2★ or 3★)
    for i in range(layout["shop_slots"]):
        act = 1 + i
        if mask[act] == 1:
            uid = state.shop[i]
            if uid is not None and can_buy_and_merge(state, uid, config):
                return act

    # 5. Buy pairs (toward 2★/3★) or high-synergy units while preserving economy interest when healthy
    interest_step = int(config.economy.get("interest_step", 10))
    max_interest = get_effective_max_interest(state, config)
    interest_per = max(1, int(config.economy.get("interest_per_step", 2)))
    max_interest_gold = (max_interest // interest_per) * interest_step
    gold_floor = 0 if (state.hp <= 40 or state.round_num <= 4) else min(max_interest_gold, 20 + state.max_interest_bonus * 5)
    board_cap = state.level + state.bonus_capacity

    best_buy: Optional[Tuple[float, int]] = None
    for i in range(layout["shop_slots"]):
        act = 1 + i
        if mask[act] != 1:
            continue
        uid = state.shop[i]
        if uid is None or uid not in unit_map:
            continue
        udef = unit_map[uid]
        owned = owned_counts.get(uid, 0)
        syn_overlap = sum(syn_counts.get(s, 0) for s in udef.synergies)

        # Buy if building a pair/3-star, filling empty board, or staying above interest floor with synergy
        if owned >= 1:
            score = 20.0 + owned * 5.0 + udef.cost * 1.5
            if best_buy is None or score > best_buy[0]:
                best_buy = (score, act)
        elif len(state.board) < board_cap or (state.gold - udef.cost >= gold_floor and syn_overlap >= 1):
            score = syn_overlap * 3.0 + udef.cost * 1.2
            if best_buy is None or score > best_buy[0]:
                best_buy = (score, act)
    if best_buy is not None:
        return best_buy[1]

    # 6. Buy XP when above interest floor and below target level curve
    xp_cost = int(config.economy["xp_buy_cost"])
    if mask[layout["xp_idx"]] == 1 and state.gold - xp_cost >= gold_floor:
        return layout["xp_idx"]

    return 0


def smart_reroll_merge_action(state: GameState, mask: List[int], config: MCGGConfig) -> int:
    """Interest-disciplined, clutter-clearing, 2★/3★ slow-roll baseline (`SmartRerollMergeBaseline`)."""
    layout = get_action_layout(config)
    unit_map = config.unit_by_id

    # 1. Pick highest-priority Go Go Card archetype
    if layout["card_offset"] >= 0 and state.card_phase_active:
        pref = {
            "economy": 6,
            "exp_or_capacity": 5,
            "combat_buff": 4,
            "equipment": 3,
            "hero_recruit": 2,
            "synergy": 1,
        }
        best_c = None
        best_score = -1
        for k in range(2):
            act = layout["card_offset"] + k
            if mask[act] == 1:
                c_key = resolve_card_obs_archetype(state.card_offers[k], config) if k < len(state.card_offers) else ""
                sc = pref.get(c_key, 0)
                if sc > best_score:
                    best_score = sc
                    best_c = act
        if best_c is not None:
            return best_c

    # 2. Use crystal, equip items, & trigger active Commander Skill when legal
    if layout["crystal_idx"] >= 0 and mask[layout["crystal_idx"]] == 1:
        return layout["crystal_idx"]
    for k in range(layout["item_bag_size"]):
        if mask[layout["equip_offset"] + k] == 1:
            return layout["equip_offset"] + k
    cmd_idx = layout.get("cmd_skill_idx", -1)
    if cmd_idx >= 0 and mask[cmd_idx] == 1:
        if state.commander_id != "franco" or len(state.commander_state.get("franco_loot", [])) >= 2 or state.hp <= 40:
            return cmd_idx

    syn_counts = compute_active_synergies(state.board, config, state.match_bonus_synergies)

    # 3. Deploy strongest bench unit if board has space
    best_deploy: Optional[Tuple[Tuple[int, int, int], int]] = None
    for j in range(layout["bench_size"]):
        act = layout["deploy_offset"] + j
        if mask[act] == 1 and j < len(state.bench) and state.bench[j] is not None:
            inst = state.bench[j]
            udef = unit_map[inst.unit_id]
            syn_overlap = sum(syn_counts.get(s, 0) for s in udef.synergies)
            key = (inst.star, syn_overlap, udef.cost)
            if best_deploy is None or key > best_deploy[0]:
                best_deploy = (key, act)
    if best_deploy is not None:
        return best_deploy[1]

    # Count copies & stars owned across board + bench using config-driven merge counts
    copies_by_uid: Dict[str, int] = {}
    has_3star: set[str] = set()
    has_2star: set[str] = set()
    for u in state.board:
        mc = get_merge_count_for_unit(u.unit_id, config)
        copies_by_uid[u.unit_id] = copies_by_uid.get(u.unit_id, 0) + (mc ** (u.star - 1))
        if u.star >= 3:
            has_3star.add(u.unit_id)
        elif u.star == 2:
            has_2star.add(u.unit_id)
    for u in state.bench:
        if u is not None:
            mc = get_merge_count_for_unit(u.unit_id, config)
            copies_by_uid[u.unit_id] = copies_by_uid.get(u.unit_id, 0) + (mc ** (u.star - 1))
            if u.star >= 3:
                has_3star.add(u.unit_id)
            elif u.star == 2:
                has_2star.add(u.unit_id)

    # 4. Always buy any shop unit that triggers an immediate merge (2★ or 3★)
    for i in range(layout["shop_slots"]):
        act = 1 + i
        if mask[act] == 1:
            uid = state.shop[i]
            if uid is not None and uid not in has_3star and can_buy_and_merge(state, uid, config):
                return act

    # 5. Clear non-pair 1-star bench clutter when bench >= 7 so 3★ hunting never clogs
    occupied_bench = sum(1 for b in state.bench if b is not None)
    if occupied_bench >= 7:
        clutter_cands: List[Tuple[Tuple[int, int], int]] = []
        for j in range(layout["bench_size"]):
            inst = state.bench[j]
            if inst is not None and inst.star == 1 and copies_by_uid.get(inst.unit_id, 0) == 1:
                act = layout["sell_offset"] + j
                if mask[act] == 1:
                    udef = unit_map[inst.unit_id]
                    syn_overlap = sum(syn_counts.get(s, 0) for s in udef.synergies)
                    clutter_cands.append(((syn_overlap, udef.cost), act))
        if clutter_cands:
            clutter_cands.sort(key=lambda item: item[0])
            return clutter_cands[0][1]

    # Interest discipline
    interest_step = int(config.economy.get("interest_step", 10))
    max_interest = get_effective_max_interest(state, config)
    interest_per = max(1, int(config.economy.get("interest_per_step", 2)))
    max_interest_gold = (max_interest // interest_per) * interest_step
    gold_floor = 0 if (state.hp <= 35 or state.round_num <= 3) else min(max_interest_gold, 20 + state.max_interest_bonus * 5)
    board_cap = min(layout["max_board_slots"], state.level + state.bonus_capacity)

    # 6. Buy copies of owned units (prioritizing 2★ units chasing 3★, then pairs)
    best_buy: Optional[Tuple[float, int]] = None
    for i in range(layout["shop_slots"]):
        act = 1 + i
        if mask[act] != 1:
            continue
        uid = state.shop[i]
        if uid is None or uid not in unit_map or uid in has_3star:
            continue
        udef = unit_map[uid]
        owned_copies = copies_by_uid.get(uid, 0)
        syn_overlap = sum(syn_counts.get(s, 0) for s in udef.synergies)

        if owned_copies >= 3:
            # Actively chasing 3★ on a 2★ hero
            score = 60.0 + owned_copies * 8.0 + udef.cost * 1.5
            if best_buy is None or score > best_buy[0]:
                best_buy = (score, act)
        elif owned_copies >= 1 and (state.gold - udef.cost >= gold_floor or state.round_num <= 6 or owned_copies >= 2):
            score = 30.0 + owned_copies * 6.0 + syn_overlap * 2.0
            if best_buy is None or score > best_buy[0]:
                best_buy = (score, act)
        elif len(state.board) < board_cap or (occupied_bench < 5 and state.gold - udef.cost >= gold_floor and syn_overlap >= 1):
            score = syn_overlap * 3.0 + udef.cost * 1.2
            if best_buy is None or score > best_buy[0]:
                best_buy = (score, act)
    if best_buy is not None:
        return best_buy[1]

    # 7. Level up to stable reroll bracket (Lv.6-7), then slow-roll above interest floor for 3★ upgrades
    xp_cost = int(config.economy["xp_buy_cost"])
    reroll_cost = get_effective_reroll_cost(state, config)
    target_roll_level = 6 if state.round_num <= 14 else 7
    if state.level < target_roll_level and mask[layout["xp_idx"]] == 1 and state.gold - xp_cost >= gold_floor:
        return layout["xp_idx"]

    # Slow-roll for 2★/3★ upgrades whenever holding 2★ carries or pairs and above interest floor
    has_chasing_target = bool(has_2star - has_3star) or any(c >= 2 for uid, c in copies_by_uid.items() if uid not in has_3star)
    if mask[layout["reroll_idx"]] == 1 and has_chasing_target and occupied_bench < layout["bench_size"]:
        if reroll_cost == 0 or state.gold - reroll_cost >= gold_floor:
            return layout["reroll_idx"]

    if mask[layout["xp_idx"]] == 1 and state.gold - xp_cost >= gold_floor + 8:
        return layout["xp_idx"]

    return 0


def meta_hybrid_action(state: GameState, mask: List[int], config: MCGGConfig) -> int:
    """Parameterized high-tempo hybrid baseline (`MetaHybridBaseline`, v2.7.0).

    Combines `GreedyEconomy`'s interest & Lv.7->8->9 tempo leveling curve + synergy prioritization
    with `SmartReroll`'s 2★/3★ pair conversion, bench clutter clearing, full-board quality upgrades,
    scouting-reactive formations, free-reroll usage, and low-HP emergency roll-down.
    """
    layout = get_action_layout(config)
    unit_map = config.unit_by_id
    max_prep = int(config.economy.get("max_prep_actions_per_round", 22))
    cmd_def = next(
        (c for c in config.raw.get("commander_archetypes", []) if str(c.get("id", "")) == state.commander_id),
        {},
    )
    cmd_stype = str(cmd_def.get("skill_type", ""))

    # 1. Go Go Card selection (v2.7.9 config-driven card scoring across all catalog attributes)
    if layout["card_offset"] >= 0 and state.card_phase_active:
        best_c: Optional[int] = None
        best_score = -1e9
        for k in range(2):
            act = layout["card_offset"] + k
            if mask[act] == 1:
                sc = score_card_offer(state.card_offers[k], state, config) if k < len(state.card_offers) else 0.0
                if sc > best_score:
                    best_score = sc
                    best_c = act
        reroll_card_act = layout["card_offset"] + 2
        reroll_thresh = 6.5 if state.current_card_rarity == "blue" else 9.0
        if best_score < reroll_thresh and mask[reroll_card_act] == 1:
            return reroll_card_act
        if best_c is not None:
            return best_c

    # 2. Consume Choice Magic Crystal, equip items, and use Commander Skill
    if layout["crystal_idx"] >= 0 and mask[layout["crystal_idx"]] == 1:
        return layout["crystal_idx"]
    for k in range(layout["item_bag_size"]):
        if mask[layout["equip_offset"] + k] == 1:
            return layout["equip_offset"] + k
    cmd_idx = layout.get("cmd_skill_idx", -1)
    if cmd_idx >= 0 and mask[cmd_idx] == 1:
        use_skill_now = True
        if cmd_stype == "active_loot_hook":
            use_skill_now = len(state.commander_state.get("franco_loot", [])) >= 2 or state.hp <= 40
        elif cmd_stype == "mirror_shard_economy":
            has_carry = any(
                (u.unit_id in unit_map and unit_map[u.unit_id].cost >= 4) or u.star >= 2 for u in state.board
            )
            use_skill_now = (len(state.board) >= 4 and has_carry) or state.hp <= 35 or state.round_num >= 14
        elif cmd_stype in ("active_synergy_shop", "active_blessing_grant"):
            use_skill_now = len(state.board) >= 4 or state.hp <= 35
        elif cmd_stype in ("active_abyss_pair_upgrade", "active_johnny_recruit"):
            use_skill_now = True
        elif cmd_stype == "active_treasure_trove":
            k_pts = int(state.commander_state.get("kalea_points", 0))
            use_skill_now = (k_pts >= 5) or (state.hp <= 35 and k_pts >= 2)
        elif cmd_stype == "active_sacred_beast_altar":
            # Feed lone 1★ bench fodder (never sacrifice pairs or active board carries)
            b_counts: Dict[str, int] = {}
            for u_cnt in list(state.board) + [b for b in state.bench if b is not None]:
                b_counts[u_cnt.unit_id] = b_counts.get(u_cnt.unit_id, 0) + 1
            use_skill_now = any(
                b is not None and b.star == 1 and b_counts.get(b.unit_id, 0) == 1
                for b in state.bench
            )
        elif cmd_stype == "active_tharz_witch_shop":
            if not bool(state.commander_state.get("lylia_active", False)):
                use_skill_now = (state.level >= 7 and len(state.board) >= 6) or state.hp <= 38
            else:
                use_skill_now = True
        elif cmd_stype == "exclusive_great_dragon_spear":
            t_cost = int(cmd_def.get("trait_gold_cost", 4))
            use_skill_now = (state.gold >= 20 + t_cost) or (state.hp <= 45 and state.gold >= t_cost)
        if use_skill_now:
            return cmd_idx

    # 3. Scouting-reactive formation toggle (ANTI_ASSASSIN when facing assassin threat)
    if len(state.board) >= 3 and not state.formation_changed_this_round:
        want_anti_assn = (state.next_opp_assassin_count >= 2) or (
            state.next_opp_assassin_count < 0 and state.lobby_assassin_threat_ratio >= 0.5
        )
        desired_form = 1 if want_anti_assn else 0
        f_act = layout["formation_offset"] + desired_form
        if state.formation_id != desired_form and mask[f_act] == 1:
            return f_act

    syn_counts = compute_active_synergies(
        state.board,
        config,
        state.match_bonus_synergies,
        extra_synergy_counts=get_commander_extra_synergies(state.commander_state),
    )
    syn_next_threshold: Dict[str, int] = {}
    for sdef in config.synergies:
        cur_c = syn_counts.get(sdef.id, 0)
        nxt = next((t for t in sdef.thresholds if t > cur_c), None)
        if nxt is not None:
            syn_next_threshold[sdef.id] = nxt - cur_c
    # Identify top-2 core synergies on board so shop buys & swaps build coherent 4/6-tier boards
    top_core_syns = {
        sid for sid, cnt in sorted(syn_counts.items(), key=lambda kv: kv[1], reverse=True)[:2] if cnt >= 2
    }

    def _unit_board_value(uid: str, star: int, item_cnt: int = 0) -> float:
        udef = unit_map[uid]
        syn_val = 0.0
        for s in udef.synergies:
            dist = syn_next_threshold.get(s)
            if dist == 1:
                syn_val += 5.0
            elif s in top_core_syns:
                syn_val += 3.2
            elif syn_counts.get(s, 0) >= 1:
                syn_val += 1.6
        return (star ** 1.85) * (5.5 + udef.cost * 2.6) + syn_val + item_cnt * 3.5

    # 4. Deploy strongest bench unit if board has space
    best_deploy: Optional[Tuple[float, int]] = None
    for j in range(layout["bench_size"]):
        act = layout["deploy_offset"] + j
        if mask[act] == 1 and j < len(state.bench) and state.bench[j] is not None:
            inst = state.bench[j]
            val = _unit_board_value(inst.unit_id, inst.star, len(inst.items))
            if best_deploy is None or val > best_deploy[0]:
                best_deploy = (val, act)
    if best_deploy is not None:
        return best_deploy[1]

    # Count copies & stars across board + bench
    copies_by_uid: Dict[str, int] = {}
    has_3star: set[str] = set()
    has_2star: set[str] = set()
    for u in state.board:
        mc = get_merge_count_for_unit(u.unit_id, config)
        copies_by_uid[u.unit_id] = copies_by_uid.get(u.unit_id, 0) + (mc ** (u.star - 1))
        if u.star >= 3:
            has_3star.add(u.unit_id)
        elif u.star == 2:
            has_2star.add(u.unit_id)
    for u in state.bench:
        if u is not None:
            mc = get_merge_count_for_unit(u.unit_id, config)
            copies_by_uid[u.unit_id] = copies_by_uid.get(u.unit_id, 0) + (mc ** (u.star - 1))
            if u.star >= 3:
                has_3star.add(u.unit_id)
            elif u.star == 2:
                has_2star.add(u.unit_id)

    # 5. Always buy any shop unit that triggers an immediate merge (2★/3★) or Alice favorite stack
    alice_fav_uid = str(state.commander_state.get("alice_fav_uid", "")) if cmd_stype == "alice_stat_stacking" else ""
    for i in range(layout["shop_slots"]):
        act = 1 + i
        if mask[act] == 1:
            uid = state.shop[i]
            if uid is not None and alice_fav_uid and uid == alice_fav_uid:
                return act
            if uid is not None and uid not in has_3star and can_buy_and_merge(state, uid, config):
                return act

    # 6. Upgrade full board by swapping out weakest non-itemized 1★ board unit for a much stronger bench unit
    board_cap = min(layout["max_board_slots"], state.level + state.bonus_capacity)
    if len(state.board) >= board_cap and state.prep_actions_this_round < max_prep - 2:
        best_bench_val = -1.0
        for inst in state.bench:
            if inst is not None:
                v = _unit_board_value(inst.unit_id, inst.star, len(inst.items))
                if v > best_bench_val:
                    best_bench_val = v
        if best_bench_val > 0.0:
            weak_cands: List[Tuple[float, int, int]] = []
            for k, u in enumerate(state.board):
                if u.star == 1 and len(u.items) == 0 and len(u.bonus_synergies) == 0:
                    bv = _unit_board_value(u.unit_id, u.star, 0)
                    if best_bench_val - bv >= 5.5:
                        weak_cands.append((bv, k, copies_by_uid.get(u.unit_id, 1)))
            if weak_cands:
                weak_cands.sort(key=lambda t: t[0])
                _, wk_idx, wk_copies = weak_cands[0]
                recall_act = layout["recall_board_offset"] + wk_idx
                sell_b_act = layout["sell_board_offset"] + wk_idx
                if wk_copies >= 2 and mask[recall_act] == 1:
                    return recall_act
                if mask[sell_b_act] == 1:
                    return sell_b_act

    # 7. Clear low-value lone 1★ bench clutter when bench >= 6 so pairs & merges stay fluid
    occupied_bench = sum(1 for b in state.bench if b is not None)
    if occupied_bench >= 6:
        clutter_cands: List[Tuple[Tuple[int, int, int], int]] = []
        for j in range(layout["bench_size"]):
            inst = state.bench[j]
            if inst is not None and inst.star == 1 and copies_by_uid.get(inst.unit_id, 0) == 1:
                act = layout["sell_offset"] + j
                if mask[act] == 1:
                    udef = unit_map[inst.unit_id]
                    syn_overlap = sum(syn_counts.get(s, 0) for s in udef.synergies)
                    clutter_cands.append(((udef.cost if udef.cost >= 4 else 0, syn_overlap, udef.cost), act))
        if clutter_cands:
            clutter_cands.sort(key=lambda item: item[0])
            return clutter_cands[0][1]

    # Interest & tempo leveling parameters (Lancelot earns zero interest -> spend aggressively down to 0G)
    interest_step = int(config.economy.get("interest_step", 10))
    max_interest = get_effective_max_interest(state, config)
    interest_per = max(1, int(config.economy.get("interest_per_step", 2)))
    max_interest_gold = (max_interest // interest_per) * interest_step
    low_hp = state.hp <= 38
    no_interest_cmd = bool(cmd_def.get("no_interest", False)) or (cmd_stype == "no_interest_stage_gold_xp")
    gold_floor = (
        0
        if (low_hp or state.round_num <= 3 or no_interest_cmd)
        else min(max_interest_gold, 20 + state.max_interest_bonus * 5)
    )
    chase_3star_uids = {
        uid
        for uid, c in copies_by_uid.items()
        if uid not in has_3star and c >= 6 and uid in unit_map and unit_map[uid].cost >= 3
    }
    in_3star_chase_mode = (state.level >= 7) and (state.gold >= 28) and bool(chase_3star_uids)

    # 8. Buy high-value shop units (free slots, pairs, high-tier carries, synergy upgrades)
    best_buy: Optional[Tuple[float, int]] = None
    for i in range(layout["shop_slots"]):
        act = 1 + i
        if mask[act] != 1:
            continue
        uid = state.shop[i]
        if uid is None or uid not in unit_map or uid in has_3star:
            continue
        udef = unit_map[uid]
        is_free = (state.free_shop_buys_left > 0) or (i < len(state.shop_free_slots) and bool(state.shop_free_slots[i]))
        eff_cost = 0 if is_free else udef.cost
        owned_copies = copies_by_uid.get(uid, 0)
        syn_overlap = sum(syn_counts.get(s, 0) for s in udef.synergies)
        core_match = sum(1 for s in udef.synergies if s in top_core_syns)
        hits_threshold = any(syn_next_threshold.get(s) == 1 for s in udef.synergies)

        if is_free:
            score = 80.0 + udef.cost * 3.5 + owned_copies * 5.0 + core_match * 4.0
            if best_buy is None or score > best_buy[0]:
                best_buy = (score, act)
        elif uid in chase_3star_uids and (state.gold - eff_cost >= (0 if no_interest_cmd else 20) or low_hp):
            score = 92.0 + owned_copies * 8.0 + udef.cost * 4.5 + core_match * 3.0
            if best_buy is None or score > best_buy[0]:
                best_buy = (score, act)
        elif owned_copies >= 2 and (state.gold - eff_cost >= gold_floor or low_hp or udef.cost >= 3):
            # Prioritize finishing pairs & 3★ on 2G+ carries without ruining economy on 1G late game
            if owned_copies >= 3 and udef.cost == 1 and state.level >= 7 and owned_copies < 6:
                continue
            score = 46.0 + owned_copies * 7.0 + udef.cost * 3.5 + syn_overlap * 1.5 + core_match * 4.0
            if best_buy is None or score > best_buy[0]:
                best_buy = (score, act)
        elif owned_copies == 1 and (state.gold - eff_cost >= gold_floor or state.round_num <= 5 or low_hp):
            if udef.cost >= 2 or state.round_num <= 7 or core_match > 0:
                score = 26.0 + udef.cost * 3.0 + syn_overlap * 2.0 + core_match * 4.5 + (5.5 if hits_threshold else 0.0)
                if best_buy is None or score > best_buy[0]:
                    best_buy = (score, act)
        elif len(state.board) < board_cap:
            score = 18.0 + udef.cost * 2.5 + syn_overlap * 2.5 + core_match * 4.5 + (7.0 if hits_threshold else 0.0)
            if best_buy is None or score > best_buy[0]:
                best_buy = (score, act)
        elif occupied_bench < 5 and (state.gold - eff_cost >= gold_floor) and (
            hits_threshold or (core_match >= 1 and udef.cost >= 3) or (syn_overlap >= 2) or (udef.cost >= 4 and state.level >= 6)
        ):
            score = 12.0 + udef.cost * 3.0 + syn_overlap * 2.2 + core_match * 4.5 + (7.0 if hits_threshold else 0.0)
            if best_buy is None or score > best_buy[0]:
                best_buy = (score, act)
    if best_buy is not None:
        return best_buy[1]

    # 9. Config-driven tempo leveling & stabilization curve (calibrated for true 235-XP curve)
    xp_cost = int(config.economy["xp_buy_cost"])
    max_level = int(config.economy["max_level"])
    eff_reroll_cost = get_effective_reroll_cost(state, config)
    thresholds = {int(k): int(v) for k, v in config.economy.get("level_xp_thresholds", {}).items()}
    xp_to_next = max(0, thresholds.get(state.level + 1, 9999) - state.xp)
    board_2star_ratio = sum(1 for u in state.board if u.star >= 2) / max(1, len(state.board))

    # Always use free rerolls before ending prep when bench has room
    if (
        eff_reroll_cost == 0
        and mask[layout["reroll_idx"]] == 1
        and occupied_bench < layout["bench_size"]
        and state.prep_actions_this_round < max_prep - 2
    ):
        return layout["reroll_idx"]

    if state.round_num <= 4:
        target_lvl = 4
    elif state.round_num <= 7:
        target_lvl = 5
    elif state.round_num <= 10:
        target_lvl = 6
    elif state.round_num <= 14:
        target_lvl = 7
    elif state.round_num <= 19:
        target_lvl = 8
    else:
        target_lvl = min(max_level, 9)

    has_pairs_or_carries = any(
        (2 <= c < 9) for uid, c in copies_by_uid.items() if uid not in has_3star
    ) or bool(has_2star - has_3star)

    # 9b. 3★ Carry Chase Mode (Lv.7+, >=28G, >=6 copies of a 3G+ carry): slow-roll above 20G before buying XP
    if (
        in_3star_chase_mode
        and mask[layout["reroll_idx"]] == 1
        and occupied_bench < layout["bench_size"]
        and state.prep_actions_this_round < max_prep - 2
        and state.gold - eff_reroll_cost >= (0 if no_interest_cmd else 20)
    ):
        return layout["reroll_idx"]

    # 9c. Stabilize board to 2★ before investing 32-74G into expensive late-game levels when weak/low HP
    need_2star_stabilize = (
        state.level >= 6
        and xp_to_next > xp_cost * 3
        and board_2star_ratio < 0.42
        and (has_pairs_or_carries or state.hp <= 55)
    )
    if (
        need_2star_stabilize
        and mask[layout["reroll_idx"]] == 1
        and occupied_bench < layout["bench_size"]
        and state.prep_actions_this_round < max_prep - 2
        and state.gold - eff_reroll_cost >= gold_floor
    ):
        return layout["reroll_idx"]

    if state.level < target_lvl and mask[layout["xp_idx"]] == 1 and state.gold - xp_cost >= gold_floor:
        return layout["xp_idx"]

    # 10. Emergency low-HP roll-down OR Lv.7+ stabilization roll-down for 2★ carries
    if (
        mask[layout["reroll_idx"]] == 1
        and occupied_bench < layout["bench_size"]
        and state.prep_actions_this_round < max_prep - 2
    ):
        if low_hp and state.level >= 5 and state.gold >= eff_reroll_cost + 2:
            return layout["reroll_idx"]
        if state.level >= 7 and (board_2star_ratio < 0.65 or has_pairs_or_carries) and state.gold - eff_reroll_cost >= gold_floor:
            return layout["reroll_idx"]

    # Excess gold beyond interest floor -> push to Lv.9 / Lv.10 once board is stabilized
    if mask[layout["xp_idx"]] == 1 and state.gold - xp_cost >= gold_floor:
        return layout["xp_idx"]

    return 0


def _masked_softmax_top_k(logits: List[float], mask: List[int], k: int = 3) -> List[Tuple[int, float]]:
    legal_indices = [i for i, m in enumerate(mask) if m == 1]
    if not legal_indices:
        return []
    max_logit = max(float(logits[i]) for i in legal_indices)
    exps = {i: math.exp(max(-50.0, float(logits[i]) - max_logit)) for i in legal_indices}
    denom = sum(exps.values()) or 1.0
    probs = [(i, exps[i] / denom) for i in legal_indices]
    probs.sort(key=lambda pair: pair[1], reverse=True)
    return probs[:k]


def load_commander_synergy_priors(
    project_root: Optional[Path] = None,
    experiment_json: Optional[Path] = None,
    min_tstat: float = 1.50,
    min_delta: float = 0.15,
    min_active: float = 0.40,
) -> Dict[str, List[Dict[str, Any]]]:
    """Load confidence-gated Top-3 commander synergies from `checkpoints/synergy_experiment.json`.

    Reads `phase2_full_matrix` (falling back to `phase2_commander_best_synergies_top3` if absent)
    and strictly filters candidate rows per commander by:
      - `target_active_rate >= min_active`
      - `delta_vs_free >= min_delta`
      - `t_stat_vs_free >= min_tstat`
    Qualifying rows are sorted by `(-t_stat_vs_free, avg_placement)` and capped at Top 3 per commander.
    Commanders with zero qualifying rows are omitted (applying 0.0 synergy prior).
    """
    candidates: List[Path] = []
    if experiment_json is not None:
        candidates.append(Path(experiment_json))
    if project_root is not None:
        candidates.append(Path(project_root) / "checkpoints" / "synergy_experiment.json")
    else:
        candidates.append(resolve_project_root(None) / "checkpoints" / "synergy_experiment.json")

    min_t = float(min_tstat)
    min_d = float(min_delta)
    min_a = float(min_active)

    for p in candidates:
        if p.exists():
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
                rows_by_cmd: Dict[str, List[Dict[str, Any]]] = {}
                full_matrix = data.get("phase2_full_matrix")
                if isinstance(full_matrix, list) and full_matrix:
                    for row in full_matrix:
                        if not isinstance(row, dict):
                            continue
                        cid = str(row.get("commander_id", "")).strip()
                        if not cid:
                            continue
                        rows_by_cmd.setdefault(cid, []).append(row)
                else:
                    top3 = data.get("phase2_commander_best_synergies_top3")
                    if isinstance(top3, dict):
                        for cid, entries in top3.items():
                            if isinstance(entries, list):
                                rows_by_cmd[str(cid)] = [r for r in entries if isinstance(r, dict)]

                filtered: Dict[str, List[Dict[str, Any]]] = {}
                for cid, entries in rows_by_cmd.items():
                    qual = [
                        r
                        for r in entries
                        if float(r.get("target_active_rate", 0.0)) >= min_a
                        and float(r.get("delta_vs_free", 0.0)) >= min_d
                        and float(r.get("t_stat_vs_free", 0.0)) >= min_t
                    ]
                    if qual:
                        qual.sort(
                            key=lambda r: (
                                -float(r.get("t_stat_vs_free", 0.0)),
                                float(r.get("avg_placement", 9.0)),
                            )
                        )
                        filtered[cid] = qual[:3]
                return filtered
            except Exception:
                return {}
    return {}


def _apply_commander_synergy_priors(
    logits: List[float],
    mask: List[int],
    state: GameState,
    config: MCGGConfig,
    commander_synergy_priors: Optional[Dict[str, List[Dict[str, Any]]]],
    synergy_prior_weight: float = 0.0,
) -> List[float]:
    """Add confidence-scaled Top-3 commander-synergy soft priors + buy-sell thrashing guard."""
    adj = [float(x) for x in logits]
    if synergy_prior_weight <= 0.0 or not commander_synergy_priors or not state.commander_id:
        return adj
    top3 = commander_synergy_priors.get(state.commander_id)
    if not top3:
        return adj

    layout = get_action_layout(config)
    unit_map = config.unit_by_id
    syn_counts = compute_active_synergies(state.board, config, state.match_bonus_synergies)
    rank_weights = (1.0, 0.7, 0.4)
    sell_offset = layout["sell_offset"]
    sell_board_offset = layout["sell_board_offset"]
    bench_size = layout["bench_size"]
    max_board_slots = layout["max_board_slots"]

    for r_mult, entry in zip(rank_weights, top3[:3]):
        sid = str(entry.get("target_synergy", ""))
        if not sid:
            continue
        t_stat = float(entry.get("t_stat_vs_free", 0.0))
        conf_scale = min(1.0, max(0.0, t_stat / 2.5))
        prior_bonus = float(synergy_prior_weight) * r_mult * conf_scale
        if prior_bonus <= 0.0:
            continue
        cur_cnt = syn_counts.get(sid, 0)
        eff_w = prior_bonus * (0.5 if cur_cnt >= 6 else 1.0)

        # Shop buy boost (+eff_w)
        for slot in range(layout["shop_slots"]):
            act = 1 + slot
            if act < len(mask) and mask[act] == 1 and slot < len(state.shop):
                uid = state.shop[slot]
                if uid is None or uid not in unit_map:
                    continue
                if sid in unit_map[uid].synergies or sid in state.match_bonus_synergies.get(uid, ()):
                    adj[act] += eff_w

        # Buy-sell thrashing guard (-0.5 * eff_w on selling bench/board units carrying qualifying prior synergy)
        for j in range(bench_size):
            if j >= len(state.bench):
                break
            inst = state.bench[j]
            if inst is None or inst.unit_id not in unit_map:
                continue
            s_act = sell_offset + j
            if s_act < len(mask) and mask[s_act] == 1:
                if (
                    sid in unit_map[inst.unit_id].synergies
                    or sid in state.match_bonus_synergies.get(inst.unit_id, ())
                    or sid in inst.bonus_synergies
                    or inst.blessed_synergy == sid
                ):
                    adj[s_act] -= 0.5 * eff_w

        for k, inst in enumerate(state.board):
            if k >= max_board_slots:
                break
            if inst.unit_id not in unit_map:
                continue
            sb_act = sell_board_offset + k
            if sb_act < len(mask) and mask[sb_act] == 1:
                if (
                    sid in unit_map[inst.unit_id].synergies
                    or sid in state.match_bonus_synergies.get(inst.unit_id, ())
                    or sid in inst.bonus_synergies
                    or inst.blessed_synergy == sid
                ):
                    adj[sb_act] -= 0.5 * eff_w
    return adj


def _clone_unit_instance(u: UnitInstance) -> UnitInstance:
    return UnitInstance(
        unit_id=u.unit_id,
        star=u.star,
        items=list(u.items),
        bonus_synergies=list(u.bonus_synergies),
        row=u.row,
        col=u.col,
        enhanced_items=u.enhanced_items,
        alice_stacks=u.alice_stacks,
        ling_duel_stacks=u.ling_duel_stacks,
        cloned_copies=u.cloned_copies,
        blessed_synergy=u.blessed_synergy,
        shadow_empowered=u.shadow_empowered,
    )


def _fast_clone_prep_state(state: GameState) -> GameState:
    """Fast shallow-selective GameState clone for <0.2ms 1-step deterministic prep lookahead."""
    return GameState(
        round_num=state.round_num,
        hp=state.hp,
        gold=state.gold,
        level=state.level,
        xp=state.xp,
        shop=list(state.shop),
        bench=[_clone_unit_instance(b) if b is not None else None for b in state.bench],
        board=[_clone_unit_instance(u) for u in state.board],
        pool_remaining=dict(state.pool_remaining),
        match_bonus_synergies=state.match_bonus_synergies,
        shop_free_slots=list(state.shop_free_slots),
        free_shop_buys_left=state.free_shop_buys_left,
        item_bag=list(state.item_bag),
        crystal_bag=state.crystal_bag,
        hero_card_modifiers={k: dict(v) for k, v in state.hero_card_modifiers.items()},
        synergy_card_modifiers={k: dict(v) for k, v in state.synergy_card_modifiers.items()},
        card_phase_active=state.card_phase_active,
        card_offers=list(state.card_offers),
        card_rerolls_left=state.card_rerolls_left,
        current_card_rarity=state.current_card_rarity,
        extra_card_picks_pending=state.extra_card_picks_pending,
        bonus_capacity=state.bonus_capacity,
        team_atk_bonus_pct=state.team_atk_bonus_pct,
        team_hp_bonus_pct=state.team_hp_bonus_pct,
        team_aspd_bonus_pct=state.team_aspd_bonus_pct,
        team_lifesteal_bonus_pct=state.team_lifesteal_bonus_pct,
        team_shield_bonus_pct=state.team_shield_bonus_pct,
        free_rerolls_left=state.free_rerolls_left,
        free_rerolls_per_round=state.free_rerolls_per_round,
        reroll_cost_discount=state.reroll_cost_discount,
        max_interest_bonus=state.max_interest_bonus,
        gold_per_round_bonus=state.gold_per_round_bonus,
        temp_gold_per_round=state.temp_gold_per_round,
        temp_gold_rounds_left=state.temp_gold_rounds_left,
        commander_id=state.commander_id,
        emblem_id=state.emblem_id,
        minted_clone_copies=state.minted_clone_copies,
        commander_shield=state.commander_shield,
        commander_skill_charges=state.commander_skill_charges,
        commander_special_progress=state.commander_special_progress,
        commander_state=dict(state.commander_state),
        alive_bots_count=state.alive_bots_count,
        next_opponent_id=state.next_opponent_id,
        lobby_assassin_threat_ratio=state.lobby_assassin_threat_ratio,
        next_opp_assassin_count=state.next_opp_assassin_count,
        next_opp_avg_star=state.next_opp_avg_star,
        next_opp_board_size=state.next_opp_board_size,
        formation_id=state.formation_id,
        prep_actions_this_round=state.prep_actions_this_round,
        formation_changed_this_round=state.formation_changed_this_round,
    )


def _deterministic_merge_clone(st: GameState, config: MCGGConfig, extra_unit: Optional[UnitInstance] = None) -> None:
    """Fast deterministic merge resolver for 1-step lookahead clones."""
    max_items = int(config.board.get("max_items_per_unit", 3))
    pending_extra = extra_unit
    merged = True
    while merged:
        merged = False
        by_key: Dict[Tuple[str, int], List[Tuple[str, int]]] = {}
        for idx, inst in enumerate(st.board):
            if inst.star < 3:
                by_key.setdefault((inst.unit_id, inst.star), []).append(("board", idx))
        for idx, inst in enumerate(st.bench):
            if inst is not None and inst.star < 3:
                by_key.setdefault((inst.unit_id, inst.star), []).append(("bench", idx))
        if pending_extra is not None and pending_extra.star < 3:
            by_key.setdefault((pending_extra.unit_id, pending_extra.star), []).append(("extra", 0))
        for (uid, star), locs in by_key.items():
            mc = get_merge_count_for_unit(uid, config)
            if len(locs) >= mc:
                extra_locs = [loc for loc in locs if loc[0] == "extra"]
                non_extra = [loc for loc in locs if loc[0] != "extra"]
                if not non_extra:
                    continue
                keep_loc = non_extra[0]
                consume_locs = (extra_locs + non_extra[1 : mc - len(extra_locs)])[: mc - 1]
                keep_u = st.board[keep_loc[1]] if keep_loc[0] == "board" else st.bench[keep_loc[1]]
                if keep_u is None:
                    continue
                keep_u.star = star + 1
                for lt, idx in consume_locs:
                    c_u = st.board[idx] if lt == "board" else (st.bench[idx] if lt == "bench" else pending_extra)
                    if lt == "extra":
                        pending_extra = None
                    if c_u is not None:
                        for it in c_u.items:
                            if len(keep_u.items) < max_items:
                                keep_u.items.append(it)
                        for syn in c_u.bonus_synergies:
                            if syn not in keep_u.bonus_synergies:
                                keep_u.bonus_synergies.append(syn)
                        keep_u.alice_stacks += c_u.alice_stacks
                        keep_u.ling_duel_stacks += c_u.ling_duel_stacks
                for b_idx in sorted([idx for lt, idx in consume_locs if lt == "board"], reverse=True):
                    st.board.pop(b_idx)
                for lt, idx in consume_locs:
                    if lt == "bench":
                        st.bench[idx] = None
                merged = True
                break


def _evaluate_prep_board_value(state: GameState, config: MCGGConfig) -> float:
    """Fast heuristic board + synergy + star + interest-bracket value for 1-step lookahead."""
    unit_map = config.unit_by_id
    board_power = 0.0
    star2_cnt = 0.0
    star3_cnt = 0.0
    for u in state.board:
        udef = unit_map.get(u.unit_id)
        if udef is None:
            continue
        board_power += (
            (u.star ** 1.85)
            * (5.0 + udef.cost * 2.4)
            * (1.0 + 0.16 * len(u.items))
            * (1.0 + 0.08 * (int(u.alice_stacks) + int(u.ling_duel_stacks)))
            * (1.15 if u.shadow_empowered else 1.0)
        )
        if u.star == 2:
            star2_cnt += 1.0
        elif u.star >= 3:
            star3_cnt += 1.0

    # Mild credit for bench pairs/2★/3★ so building merges isn't penalized vs holding raw gold
    bench_pair_val = 0.0
    copies_all: Dict[str, int] = {}
    for u in state.board:
        mc = get_merge_count_for_unit(u.unit_id, config)
        copies_all[u.unit_id] = copies_all.get(u.unit_id, 0) + (mc ** (u.star - 1))
    for b in state.bench:
        if b is not None and b.unit_id in unit_map:
            udef = unit_map[b.unit_id]
            mc = get_merge_count_for_unit(b.unit_id, config)
            copies_all[b.unit_id] = copies_all.get(b.unit_id, 0) + (mc ** (b.star - 1))
            if b.star == 2:
                star2_cnt += 0.6
            elif b.star >= 3:
                star3_cnt += 0.85
            else:
                bench_pair_val += 0.55 * udef.cost
    for uid, cnt in copies_all.items():
        if cnt >= 2 and uid in unit_map:
            bench_pair_val += min(8, cnt) * (0.9 + 0.35 * unit_map[uid].cost)

    syn_counts = compute_active_synergies(state.board, config, state.match_bonus_synergies)
    reached_tiers = sum(
        sum(1 for t in s.thresholds if syn_counts.get(s.id, 0) >= t)
        for s in config.synergies
    )

    cmd_def = next(
        (c for c in config.raw.get("commander_archetypes", []) if str(c.get("id", "")) == state.commander_id),
        {},
    )
    no_interest = bool(cmd_def.get("no_interest", False))
    if no_interest:
        interest_val = 0.0
        level_val = float(state.level) * 22.0 + float(state.xp) * 1.8
    else:
        interest_scale = 0.25 if (state.hp <= 38 or state.round_num >= 18) else 1.0
        interest_val = interest_scale * (2.5 * min(4, max(0, state.gold // 10)) * 10.0)
        level_val = float(state.level) * 7.5 + float(state.xp) * 0.25

    cmd_shield_val = 12.0 * float(state.commander_shield)
    alice_stack_val = 28.0 * float(sum(int(u.alice_stacks) for u in state.board))
    ling_stack_val = 18.0 * float(sum(int(u.ling_duel_stacks) for u in state.board))
    free_buys_val = 10.0 * float(state.free_shop_buys_left)

    # Moskov Shadow Ritual completion & next-cost lookahead bonus
    moskov_ritual_val = 0.0
    if str(cmd_def.get("skill_type", "")) == "shadow_ritual":
        cs = state.commander_state or {}
        if bool(cs.get("moskov_done", False)):
            moskov_ritual_val = 55.0
        else:
            costs_req = [int(c) for c in cmd_def.get("ritual_costs", [1, 2, 3, 4])]
            step_idx = int(cs.get("moskov_step", 0))
            moskov_ritual_val += 14.0 * float(step_idx)
            if step_idx < len(costs_req):
                need_cost = costs_req[step_idx]
                has_board_cost = any(
                    (unit_map.get(u.unit_id) is not None and unit_map[u.unit_id].cost == need_cost)
                    for u in state.board
                )
                if has_board_cost:
                    moskov_ritual_val += 18.0

    return (
        board_power
        + 18.0 * reached_tiers
        + 12.0 * star2_cnt
        + 45.0 * star3_cnt
        + interest_val
        + 0.45 * float(state.gold)
        + bench_pair_val
        + level_val
        + cmd_shield_val
        + alice_stack_val
        + ling_stack_val
        + free_buys_val
        + moskov_ritual_val
    )


def _simulate_prep_action_value(state: GameState, action: int, config: MCGGConfig) -> float:
    """Evaluate 1-step deterministic prep outcome value for candidate action `action`."""
    layout = get_action_layout(config)
    unit_map = config.unit_by_id
    shop_slots = layout["shop_slots"]
    reroll_idx = layout["reroll_idx"]
    xp_idx = layout["xp_idx"]
    deploy_offset = layout["deploy_offset"]
    sell_offset = layout["sell_offset"]
    recall_board_offset = layout["recall_board_offset"]
    sell_board_offset = layout["sell_board_offset"]
    formation_offset = layout["formation_offset"]
    equip_offset = layout["equip_offset"]
    crystal_idx = layout["crystal_idx"]

    # Stochastic reroll: estimate expected value cleanly without RNG roll
    if action == reroll_idx:
        base_val = _evaluate_prep_board_value(state, config)
        eff_rc = get_effective_reroll_cost(state, config)
        st_cost = _fast_clone_prep_state(state)
        if eff_rc > 0:
            st_cost.gold = max(0, st_cost.gold - eff_rc)
        after_cost_val = _evaluate_prep_board_value(st_cost, config)
        # Mild EV bonus when rerolling is free or chasing pairs at high gold
        ev_bonus = 6.0 if eff_rc == 0 else (2.0 if state.gold >= 22 else -1.0)
        return after_cost_val + ev_bonus if base_val >= 0.0 else after_cost_val

    st = _fast_clone_prep_state(state)
    max_board_slots = layout["max_board_slots"]
    board_cap = min(max_board_slots, st.level + st.bonus_capacity)

    if action == 0:
        # END_PREP auto-fills empty board slots from bench just like MCGGSimEnv.step(0)
        while len(st.board) < board_cap:
            fb = next((i for i, b in enumerate(st.bench) if b is not None), None)
            if fb is None:
                break
            inst = st.bench[fb]
            st.bench[fb] = None
            if inst is not None:
                st.board.append(inst)
        return _evaluate_prep_board_value(st, config)

    if 1 <= action <= shop_slots:
        slot = action - 1
        uid = st.shop[slot] if slot < len(st.shop) else None
        if uid is not None and uid in unit_map:
            used_free = slot < len(st.shop_free_slots) and bool(st.shop_free_slots[slot])
            if used_free:
                st.shop_free_slots[slot] = False
            elif st.free_shop_buys_left > 0:
                st.free_shop_buys_left -= 1
            else:
                st.gold -= unit_map[uid].cost
            st.shop[slot] = None
            alice_fav = str(st.commander_state.get("alice_fav_uid", ""))
            alice_tgt = (
                next((u for u in st.board if u.unit_id == uid and u.star >= 2), None)
                if (alice_fav and uid == alice_fav)
                else None
            )
            if alice_tgt is not None:
                alice_tgt.alice_stacks += 1
            else:
                new_u = UnitInstance(unit_id=uid, star=1)
                if any(b is None for b in st.bench):
                    st.bench[st.bench.index(None)] = new_u
                    _deterministic_merge_clone(st, config)
                elif can_buy_and_merge(st, uid, config):
                    _deterministic_merge_clone(st, config, extra_unit=new_u)
        return _evaluate_prep_board_value(st, config)

    if action == xp_idx:
        st.gold -= int(config.economy["xp_buy_cost"])
        st.xp += int(config.economy["xp_per_buy"])
        max_lvl = int(config.economy["max_level"])
        thresholds = {int(k): int(v) for k, v in config.economy["level_xp_thresholds"].items()}
        while st.level < max_lvl and st.xp >= thresholds.get(st.level + 1, 999999):
            st.level += 1
        return _evaluate_prep_board_value(st, config)

    if deploy_offset <= action < sell_offset:
        j = action - deploy_offset
        if j < len(st.bench) and st.bench[j] is not None and len(st.board) < board_cap:
            st.board.append(st.bench[j])
            st.bench[j] = None
        return _evaluate_prep_board_value(st, config)

    if sell_offset <= action < recall_board_offset:
        j = action - sell_offset
        if j < len(st.bench) and st.bench[j] is not None:
            inst = st.bench[j]
            mc = get_merge_count_for_unit(inst.unit_id, config)
            copies = (mc ** (inst.star - 1)) + int(inst.alice_stacks)
            st.gold += unit_map[inst.unit_id].cost * copies
            st.bench[j] = None
        return _evaluate_prep_board_value(st, config)

    if recall_board_offset <= action < sell_board_offset:
        k = action - recall_board_offset
        if k < len(st.board) and any(b is None for b in st.bench):
            st.bench[st.bench.index(None)] = st.board.pop(k)
        return _evaluate_prep_board_value(st, config)

    if sell_board_offset <= action < formation_offset:
        k = action - sell_board_offset
        if k < len(st.board):
            inst = st.board.pop(k)
            mc = get_merge_count_for_unit(inst.unit_id, config)
            copies = (mc ** (inst.star - 1)) + int(inst.alice_stacks)
            st.gold += unit_map[inst.unit_id].cost * copies
        return _evaluate_prep_board_value(st, config)

    if formation_offset <= action < equip_offset:
        f_id = action - formation_offset
        st.formation_id = f_id
        want_anti = (st.next_opp_assassin_count >= 2) or (
            st.next_opp_assassin_count < 0 and st.lobby_assassin_threat_ratio >= 0.25
        )
        form_bonus = 4.0 if ((f_id == 1 and want_anti) or (f_id == 0 and not want_anti)) else -2.0
        return _evaluate_prep_board_value(st, config) + form_bonus

    if layout["item_bag_size"] > 0 and equip_offset <= action < equip_offset + layout["item_bag_size"]:
        i_idx = action - equip_offset
        max_items = int(config.board.get("max_items_per_unit", 3))
        elig = [u for u in st.board if len(u.items) < max_items]
        if i_idx < len(st.item_bag) and elig:
            it_id = st.item_bag.pop(i_idx)
            select_optimal_item_target(it_id, elig, config).items.append(it_id)
        return _evaluate_prep_board_value(st, config)

    if crystal_idx >= 0 and action == crystal_idx:
        elig = [u for u in st.board if len(u.bonus_synergies) == 0]
        if st.crystal_bag > 0 and elig:
            syn_counts = compute_active_synergies(st.board, config, st.match_bonus_synergies)
            excl = set(config.board.get("crystal_excluded_synergies", []))
            ref_u = max(elig, key=lambda u: (u.star, unit_map[u.unit_id].cost))
            cand_syns = [
                sid
                for sid in (list(unit_map[ref_u.unit_id].synergies) + list(st.match_bonus_synergies.get(ref_u.unit_id, [])))
                if sid not in excl
            ]
            if cand_syns:
                syn_by_id = config.synergy_by_id
                best_sid = max(
                    cand_syns,
                    key=lambda sid: (
                        1 if any(sid not in unit_map[u.unit_id].synergies for u in elig) else 0,
                        1 if (syn_by_id.get(sid) is not None and (syn_counts.get(sid, 0) + 1) in syn_by_id[sid].thresholds) else 0,
                        syn_counts.get(sid, 0),
                    ),
                )
                non_dup = [u for u in elig if best_sid not in unit_map[u.unit_id].synergies]
                tgt = max(non_dup or elig, key=lambda u: (u.star, unit_map[u.unit_id].cost))
                tgt.bonus_synergies.append(best_sid)
                st.crystal_bag -= 1
        return _evaluate_prep_board_value(st, config)

    # Commander skill or fallback: give slight positive expected utility over idle
    return _evaluate_prep_board_value(st, config) + 6.0


def _action_causes_immediate_merge(state: GameState, action: int, config: MCGGConfig) -> bool:
    """Return True iff executing `action` immediately increases 2★ or 3★ unit count via merge."""
    layout = get_action_layout(config)
    shop_slots = layout["shop_slots"]
    if not (1 <= action <= shop_slots):
        return False
    slot = action - 1
    uid = state.shop[slot] if slot < len(state.shop) else None
    if uid is None or uid not in config.unit_by_id:
        return False
    alice_fav = str(state.commander_state.get("alice_fav_uid", ""))
    if alice_fav and uid == alice_fav and any(u.unit_id == uid and u.star >= 2 for u in state.board):
        return False

    st = _fast_clone_prep_state(state)
    before_23 = sum(1 for u in st.board if u.star >= 2) + sum(1 for b in st.bench if b is not None and b.star >= 2)
    before_3 = sum(1 for u in st.board if u.star >= 3) + sum(1 for b in st.bench if b is not None and b.star >= 3)
    new_u = UnitInstance(unit_id=uid, star=1)
    if any(b is None for b in st.bench):
        st.bench[st.bench.index(None)] = new_u
        _deterministic_merge_clone(st, config)
    elif can_buy_and_merge(st, uid, config):
        _deterministic_merge_clone(st, config, extra_unit=new_u)
    else:
        return False
    after_23 = sum(1 for u in st.board if u.star >= 2) + sum(1 for b in st.bench if b is not None and b.star >= 2)
    after_3 = sum(1 for u in st.board if u.star >= 3) + sum(1 for b in st.bench if b is not None and b.star >= 3)
    return (after_23 > before_23) or (after_3 > before_3)


def select_action_with_lookahead(
    logits: List[float],
    mask: List[int],
    state: GameState,
    config: MCGGConfig,
    lookahead_k: int = 1,
    lookahead_margin: float = 0.50,
    synergy_prior_weight: float = 0.0,
    commander_synergy_priors: Optional[Dict[str, List[Dict[str, Any]]]] = None,
) -> Tuple[int, List[Tuple[int, float]]]:
    """Select action using masked ONNX logits + optional commander synergy priors + 1-step lookahead tie-break."""
    adj = _apply_commander_synergy_priors(
        logits=logits,
        mask=mask,
        state=state,
        config=config,
        commander_synergy_priors=commander_synergy_priors,
        synergy_prior_weight=synergy_prior_weight,
    )
    legal_indices = [i for i, m in enumerate(mask) if m == 1]
    if not legal_indices:
        return 0, [(0, 1.0)]

    legal_indices.sort(key=lambda idx: adj[idx], reverse=True)
    ranked_top3 = _masked_softmax_top_k(adj, mask, k=3)
    top1_act = legal_indices[0]

    if (
        lookahead_k <= 1
        or state.card_phase_active
        or len(legal_indices) <= 1
        or (adj[legal_indices[0]] - adj[legal_indices[1]]) >= float(lookahead_margin)
    ):
        return top1_act, ranked_top3

    cand_acts = legal_indices[: min(int(lookahead_k), len(legal_indices))]
    max_l = max(adj[a] for a in cand_acts)
    exps = [math.exp(max(-50.0, adj[a] - max_l)) for a in cand_acts]
    sum_e = sum(exps) or 1.0
    norm_probs = [e / sum_e for e in exps]

    la_vals = [_simulate_prep_action_value(state, a, config) for a in cand_acts]
    v_min, v_max = min(la_vals), max(la_vals)
    spread = v_max - v_min
    norm_vals = [((v - v_min) / spread) if spread > 1e-6 else 0.5 for v in la_vals]

    scored = [
        (cand_acts[i], 0.65 * norm_probs[i] + 0.35 * norm_vals[i])
        for i in range(len(cand_acts))
    ]
    scored.sort(key=lambda pair: pair[1], reverse=True)
    best_act = scored[0][0]

    # Protect top-1 commander active skills from being demoted by deterministic 1-step lookahead
    # unless an alternative candidate produces a strictly higher immediate 2★/3★ merge.
    cmd_skill_idx = int(get_action_layout(config).get("cmd_skill_idx", -1))
    if (
        cmd_skill_idx >= 0
        and top1_act == cmd_skill_idx
        and best_act != cmd_skill_idx
        and not _action_causes_immediate_merge(state, best_act, config)
    ):
        best_act = top1_act

    if best_act != ranked_top3[0][0]:
        # Reorder top-3 display so the chosen lookahead winner appears first
        top3_map = dict(ranked_top3)
        reordered = [(best_act, top3_map.get(best_act, norm_probs[cand_acts.index(best_act)]))]
        for a, p in ranked_top3:
            if a != best_act and len(reordered) < 3:
                reordered.append((a, p))
        ranked_top3 = reordered
    return best_act, ranked_top3



class OnnxPolicyRunner:
    """Reusable, parameterized ONNX Runtime policy wrapper supporting single & batched masked action selection."""

    def __init__(
        self,
        onnx_path: Optional[str | Path] = None,
        *,
        expected_obs_dim: Optional[int] = None,
        expected_action_dim: Optional[int] = None,
        deterministic: bool = True,
        temperature: float = 1.0,
        seed: int = 0,
        intra_op_threads: int = 1,
        inter_op_threads: int = 1,
        session: Optional[Any] = None,
    ) -> None:
        import numpy as np  # type: ignore

        self.onnx_path = Path(onnx_path) if onnx_path is not None else None
        self.deterministic = bool(deterministic)
        self.temperature = max(1e-4, float(temperature))
        self.rng = np.random.default_rng(int(seed))

        if session is not None:
            self.session = session
        else:
            if self.onnx_path is None or not self.onnx_path.exists():
                raise FileNotFoundError(f"ONNX policy model not found: {self.onnx_path}")
            import onnxruntime as ort  # type: ignore

            so = ort.SessionOptions()
            so.intra_op_num_threads = max(1, int(intra_op_threads))
            so.inter_op_num_threads = max(1, int(inter_op_threads))
            self.session = ort.InferenceSession(
                str(self.onnx_path),
                sess_options=so,
                providers=["CPUExecutionProvider"],
            )

        self.input_name = str(self.session.get_inputs()[0].name)
        self.output_name = str(self.session.get_outputs()[0].name)
        in_shape = self.session.get_inputs()[0].shape
        out_shape = self.session.get_outputs()[0].shape
        self.obs_dim = int(in_shape[-1]) if isinstance(in_shape[-1], int) else None
        self.action_dim = int(out_shape[-1]) if isinstance(out_shape[-1], int) else None

        if expected_obs_dim is not None and self.obs_dim is not None and self.obs_dim != int(expected_obs_dim):
            raise ValueError(
                f"ONNX obs_dim mismatch for {self.onnx_path}: expected {int(expected_obs_dim)}, got {self.obs_dim}"
            )
        if expected_action_dim is not None and self.action_dim is not None and self.action_dim != int(expected_action_dim):
            raise ValueError(
                f"ONNX action_dim mismatch for {self.onnx_path}: expected {int(expected_action_dim)}, got {self.action_dim}"
            )

    def predict_logits(self, obs_batch: Any) -> Any:
        import numpy as np  # type: ignore

        arr = np.asarray(obs_batch, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr[None, :]
        if self.obs_dim is not None and arr.shape[-1] != self.obs_dim:
            raise ValueError(f"Input obs width {arr.shape[-1]} != ONNX obs_dim {self.obs_dim}")
        return np.asarray(self.session.run([self.output_name], {self.input_name: arr})[0], dtype=np.float32)

    def _select_from_logits(self, logits: Any, mask: Any, deterministic: Optional[bool] = None) -> int:
        import numpy as np  # type: ignore

        mask_b = np.asarray(mask, dtype=bool)
        if mask_b.ndim != 1 or not mask_b.any():
            return 0
        det = self.deterministic if deterministic is None else bool(deterministic)
        masked = np.where(mask_b, np.asarray(logits, dtype=np.float32), -1e9)
        if det:
            return int(np.argmax(masked))
        scaled = masked / self.temperature
        shifted = scaled - float(np.max(scaled))
        exps = np.where(mask_b, np.exp(np.clip(shifted, -50.0, 0.0)), 0.0)
        denom = float(np.sum(exps))
        if denom <= 0.0 or not math.isfinite(denom):
            return int(np.argmax(masked))
        probs = exps / denom
        return int(self.rng.choice(len(probs), p=probs))

    def predict_action(self, obs_vec: Any, mask_vec: Any, deterministic: Optional[bool] = None) -> int:
        logits = self.predict_logits(obs_vec)[0]
        return self._select_from_logits(logits, mask_vec, deterministic=deterministic)

    def predict_actions_batch(
        self,
        obs_batch: Any,
        mask_batch: Any,
        deterministic: Optional[bool] = None,
    ) -> List[int]:
        import numpy as np  # type: ignore

        obs_arr = np.asarray(obs_batch, dtype=np.float32)
        if obs_arr.ndim == 1:
            obs_arr = obs_arr[None, :]
        if obs_arr.shape[0] == 0:
            return []
        logits_batch = self.predict_logits(obs_arr)
        masks_arr = np.asarray(mask_batch, dtype=bool)
        return [
            self._select_from_logits(logits_batch[i], masks_arr[i], deterministic=deterministic)
            for i in range(int(obs_arr.shape[0]))
        ]

def recommend_action(
    raw_obs: Dict[str, Any],
    config: MCGGConfig,
    model_path: Optional[Path] = None,
    onnx_path: Optional[Path] = None,
    onnx_session: Optional[Any] = None,
    lookahead_k: int = 1,
    lookahead_margin: float = 0.50,
    synergy_prior_weight: float = 0.0,
    commander_synergy_priors: Optional[Dict[str, List[Dict[str, Any]]]] = None,
    prior_min_tstat: float = 1.50,
    prior_min_delta: float = 0.15,
    prior_min_active: float = 0.40,
) -> Dict[str, Any]:
    """Return an advisory-only action recommendation (with top-3 legal actions) for an observation snapshot."""
    assert_advisory_only(DEFAULT_SAFETY_POLICY)
    state = parse_cv_observation_stub(raw_obs, config)
    mask = legal_action_mask(state, config)
    obs_vec = encode_observation(state, config)

    backend = "heuristic_fallback"
    chosen_action = smart_reroll_merge_action(state, mask, config)
    top_actions: List[Tuple[int, float]] = [(chosen_action, 1.0)]

    # 1. Prefer cached or lightweight ONNX Runtime inference if available and dimensions match
    if onnx_session is not None or (onnx_path is not None and onnx_path.exists()):
        try:
            import numpy as np  # type: ignore

            sess = onnx_session
            if sess is None:
                import onnxruntime as ort  # type: ignore

                sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
            from src.state_schema import resolve_obs_schema_for_onnx

            prev_obs_ver = config.obs_schema_version
            resolve_obs_schema_for_onnx(onnx_path, config, onnx_session=sess)
            if config.obs_schema_version != prev_obs_ver:
                obs_vec = encode_observation(state, config)
            logits = sess.run(["action_logits"], {"obs": np.asarray([obs_vec], dtype=np.float32)})[0][0]
            if len(logits) == len(mask):
                priors = commander_synergy_priors
                if priors is None and synergy_prior_weight > 0.0:
                    priors = load_commander_synergy_priors(
                        min_tstat=prior_min_tstat,
                        min_delta=prior_min_delta,
                        min_active=prior_min_active,
                    )
                chosen_action, top_actions = select_action_with_lookahead(
                    logits=[float(x) for x in logits],
                    mask=mask,
                    state=state,
                    config=config,
                    lookahead_k=lookahead_k,
                    lookahead_margin=lookahead_margin,
                    synergy_prior_weight=synergy_prior_weight,
                    commander_synergy_priors=priors,
                )
                backend = "onnxruntime_lookahead" if (lookahead_k > 1 or synergy_prior_weight > 0.0) else "onnxruntime"
        except Exception as exc:
            logger.debug("local_infer_runner suppressed error: %s", exc)

    # 2. Fall back to MaskablePPO / PPO .zip checkpoint if ONNX wasn't used
    if backend == "heuristic_fallback" and model_path is not None and model_path.exists():
        try:
            import numpy as np  # type: ignore

            try:
                import torch  # type: ignore
                from sb3_contrib import MaskablePPO  # type: ignore

                model = MaskablePPO.load(str(model_path))
                obs_arr = np.asarray(obs_vec, dtype=np.float32)
                mask_arr = np.asarray(mask, dtype=bool)
                if int(model.observation_space.shape[0]) == len(obs_vec) and int(model.action_space.n) == len(mask):
                    with torch.no_grad():
                        obs_t = torch.as_tensor(obs_arr).unsqueeze(0).to(model.device)
                        dist = model.policy.get_distribution(obs_t, action_masks=mask_arr[None, :])
                        probs_np = dist.distribution.probs.cpu().numpy()[0]
                    legal_ranked = sorted(
                        [(i, float(probs_np[i])) for i, m in enumerate(mask) if m == 1],
                        key=lambda p: p[1],
                        reverse=True,
                    )[:3]
                    if legal_ranked:
                        chosen_action = legal_ranked[0][0]
                        top_actions = legal_ranked
                        backend = "maskable_ppo_checkpoint"
            except ImportError:
                from stable_baselines3 import PPO  # type: ignore

                model = PPO.load(str(model_path))
                if int(model.observation_space.shape[0]) == len(obs_vec):
                    pred, _ = model.predict(np.asarray(obs_vec, dtype=np.float32), deterministic=True)
                    candidate = int(pred)
                    if 0 <= candidate < len(mask) and mask[candidate] == 1:
                        chosen_action = candidate
                        top_actions = [(chosen_action, 1.0)]
                        backend = "ppo_checkpoint"
        except Exception as exc:
            logger.debug("local_infer_runner suppressed error: %s", exc)

    if backend == "heuristic_fallback":
        # Populate up to 3 legal entries for consistent schema
        others = [i for i, m in enumerate(mask) if m == 1 and i != chosen_action][:2]
        top_actions = [(chosen_action, 1.0)] + [(idx, 0.0) for idx in others]

    return {
        "advisory_only": True,
        "backend": backend,
        "action_id": chosen_action,
        "recommendation": describe_action(chosen_action, state, config),
        "top_3_recommendations": [
            {
                "action_id": idx,
                "probability": round(prob, 4),
                "recommendation": describe_action(idx, state, config),
            }
            for idx, prob in top_actions
        ],
        "legal_actions_count": sum(mask),
    }


def format_commander_leaderboard_markdown(report: Dict[str, Any]) -> str:
    """Format per-commander benchmark results as a clean Markdown leaderboard table."""
    rows = report.get("leaderboard", [])
    lines = [
        f"## Commander Efficiency Leaderboard ({report.get('episodes_per_commander', 0)} same-seed eps/commander, base_seed={report.get('base_seed', 5000)})",
        f"- Backend: `{report.get('backend', 'onnxruntime')}` | Model: `{report.get('onnx_path', '')}`",
        "",
        "| Rank | Commander | ID | Type | AvgPlace | Top4% | Win1% | Avg2★ | Avg3★ | AvgRnd | AvgSkill | AvgRew |",
        "| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for idx, r in enumerate(rows, start=1):
        ctype = "Active" if r.get("is_active") else "Passive"
        lines.append(
            f"| {idx} | {r['commander_name']} | `{r['commander_id']}` | {ctype} "
            f"| {r['avg_placement']:.3f} | {r['top4_rate'] * 100:.1f}% | {r['win1_rate'] * 100:.1f}% "
            f"| {r['avg_2star']:.2f} | {r['avg_3star']:.2f} | {r['avg_round']:.2f} "
            f"| {r['avg_skill_uses']:.2f} | {r['avg_reward']:+.3f} |"
        )
    return "\n".join(lines)


def benchmark_commanders_onnx(
    config: MCGGConfig,
    onnx_path: Optional[Path] = None,
    episodes_per_commander: int = 50,
    base_seed: int = 5000,
    commander_ids: Optional[List[str]] = None,
    onnx_session: Optional[Any] = None,
    policy_fn: Optional[Callable[[Any, List[int]], int]] = None,
    lookahead_k: int = 1,
    lookahead_margin: float = 0.50,
    synergy_prior_weight: float = 0.0,
    commander_synergy_priors: Optional[Dict[str, List[Dict[str, Any]]]] = None,
    prior_min_tstat: float = 1.50,
    prior_min_delta: float = 0.15,
    prior_min_active: float = 0.40,
) -> Dict[str, Any]:
    """Benchmark an ONNX policy deterministically across Commanders on identical episode seeds.

    Evaluates every requested Commander (defaulting to all Commanders defined in
    `config.raw["commander_archetypes"]`) across `base_seed .. base_seed + episodes_per_commander - 1`
    with `obs_noise_dropout_prob=0.0`, returning sorted leaderboard metrics.
    """
    assert_advisory_only(DEFAULT_SAFETY_POLICY)
    from src.sim_env import MCGGSimEnv

    cmd_defs = list(config.raw.get("commander_archetypes", []))
    cmd_by_id: Dict[str, Dict[str, Any]] = {
        str(c["id"]): c for c in cmd_defs if isinstance(c, dict) and c.get("id")
    }
    if not cmd_by_id:
        raise ValueError("No commander_archetypes defined in config.")

    if commander_ids is not None:
        selected_ids = [str(c).strip() for c in commander_ids if str(c).strip()]
        invalid = [c for c in selected_ids if c not in cmd_by_id]
        if invalid:
            raise ValueError(f"Unknown commander ID(s): {invalid}. Valid IDs: {sorted(cmd_by_id.keys())}")
    else:
        selected_ids = [str(c["id"]) for c in cmd_defs if isinstance(c, dict) and c.get("id")]

    n_eps = max(1, int(episodes_per_commander))
    layout = get_action_layout(config)
    cmd_skill_idx = int(layout.get("cmd_skill_idx", -1))

    sess = onnx_session
    backend = "onnxruntime"
    if policy_fn is not None:
        backend = "custom_callable"
    else:
        import numpy as np  # type: ignore

        if sess is None:
            if onnx_path is None or not Path(onnx_path).exists():
                raise FileNotFoundError(f"ONNX model not found for --benchmark-commanders: {onnx_path}")
            import onnxruntime as ort  # type: ignore

            sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        from src.state_schema import resolve_obs_schema_for_onnx

        resolve_obs_schema_for_onnx(onnx_path, config, onnx_session=sess)
        if lookahead_k > 1 or synergy_prior_weight > 0.0:
            backend = f"onnxruntime(k={lookahead_k},prior={synergy_prior_weight})"

    priors = commander_synergy_priors
    if priors is None and synergy_prior_weight > 0.0:
        priors = load_commander_synergy_priors(
            project_root=Path(onnx_path).parent.parent if onnx_path is not None else None,
            min_tstat=prior_min_tstat,
            min_delta=prior_min_delta,
            min_active=prior_min_active,
        )

    def _select_action(obs: Any, mask: List[int], state_now: GameState) -> int:
        if policy_fn is not None:
            return int(policy_fn(obs, mask))
        import numpy as np  # type: ignore

        obs_arr = np.asarray(obs, dtype=np.float32).reshape(1, -1)
        logits = sess.run(["action_logits"], {"obs": obs_arr})[0][0]
        if lookahead_k > 1 or synergy_prior_weight > 0.0:
            act, _ = select_action_with_lookahead(
                logits=[float(x) for x in logits],
                mask=mask,
                state=state_now,
                config=config,
                lookahead_k=lookahead_k,
                lookahead_margin=lookahead_margin,
                synergy_prior_weight=synergy_prior_weight,
                commander_synergy_priors=priors,
            )
            return act
        best_act = 0
        best_val = float("-inf")
        for idx, legal in enumerate(mask):
            if legal == 1:
                v = float(logits[idx])
                if v > best_val:
                    best_val = v
                    best_act = idx
        return best_act

    leaderboard: List[Dict[str, Any]] = []
    per_commander: Dict[str, Dict[str, Any]] = {}
    env = MCGGSimEnv(config=config, seed=base_seed, obs_noise_dropout_prob=0.0)

    for cid in selected_ids:
        cdef = cmd_by_id[cid]
        tot_place = 0
        top4 = 0
        win1 = 0
        tot_2star = 0
        tot_3star = 0
        tot_round = 0
        tot_skill_uses = 0
        tot_rew = 0.0

        for ep in range(n_eps):
            obs, info = env.reset(seed=base_seed + ep, options={"commander_id": cid})
            done = False
            steps = 0
            while not done and steps < 600:
                mask = info["action_mask"]
                assert env.state is not None
                act = _select_action(obs, mask, env.state)
                if act < 0 or act >= len(mask) or mask[act] != 1:
                    legal_list = [i for i, m in enumerate(mask) if m == 1]
                    act = legal_list[0] if legal_list else 0
                if cmd_skill_idx >= 0 and act == cmd_skill_idx:
                    tot_skill_uses += 1
                obs, rew, term, trunc, info = env.step(act)
                tot_rew += float(rew)
                done = term or trunc
                steps += 1

            rank = int(info.get("placement", 0)) or 8
            tot_place += rank
            if rank <= 4:
                top4 += 1
            if rank == 1:
                win1 += 1
            tot_2star += int(info.get("star_2_upgrades", 0))
            tot_3star += int(info.get("star_3_upgrades", 0))
            tot_round += int(info.get("round", 1))

        entry = {
            "commander_id": cid,
            "commander_name": str(cdef.get("name", cid)),
            "is_active": bool(cdef.get("is_active", False)),
            "episodes": n_eps,
            "avg_placement": round(tot_place / n_eps, 3),
            "top4_rate": round(top4 / n_eps, 4),
            "win1_rate": round(win1 / n_eps, 4),
            "avg_2star": round(tot_2star / n_eps, 3),
            "avg_3star": round(tot_3star / n_eps, 3),
            "avg_round": round(tot_round / n_eps, 2),
            "avg_skill_uses": round(tot_skill_uses / n_eps, 3),
            "avg_reward": round(tot_rew / n_eps, 3),
        }
        leaderboard.append(entry)
        per_commander[cid] = entry

    leaderboard.sort(key=lambda r: (r["avg_placement"], -r["avg_reward"], r["commander_id"]))
    for rank_i, row in enumerate(leaderboard, start=1):
        row["rank"] = rank_i

    return {
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "schema_version": config.schema_version,
        "backend": backend,
        "onnx_path": str(onnx_path) if onnx_path is not None else None,
        "lookahead_k": int(lookahead_k),
        "lookahead_margin": float(lookahead_margin),
        "synergy_prior_weight": float(synergy_prior_weight),
        "prior_min_tstat": float(prior_min_tstat),
        "prior_min_delta": float(prior_min_delta),
        "prior_min_active": float(prior_min_active),
        "active_prior_commanders": sorted(priors.keys()) if priors else [],
        "episodes_per_commander": n_eps,
        "base_seed": int(base_seed),
        "commanders_evaluated": len(leaderboard),
        "leaderboard": leaderboard,
        "per_commander": per_commander,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Advisory-only local inference runner & Commander benchmark.")
    parser.add_argument("--project-root", type=str, default=None)
    parser.add_argument("--obs-json", type=str, default=None, help="Path to JSON snapshot.")
    parser.add_argument("--model", type=str, default=None, help="Optional PPO .zip path.")
    parser.add_argument("--onnx", type=str, default=None, help="Optional ONNX model path.")
    parser.add_argument(
        "--prefer-best-model",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="When --onnx is omitted, prefer checkpoints/best/ppo_mcgg_best.onnx over checkpoints/ppo_mcgg.onnx (default: True).",
    )
    parser.add_argument(
        "--self-play-max-prep-steps",
        type=int,
        default=None,
        help="Optional in-memory override for lobby_bots.self_play_max_prep_steps (never modifies config on disk).",
    )
    parser.add_argument(
        "--bot-reroll-budget",
        type=int,
        default=None,
        help="Optional in-memory override for lobby_bots.bot_reroll_budget_per_round (never modifies config on disk).",
    )
    parser.add_argument(
        "--lookahead-k",
        type=int,
        default=1,
        help="1-step deterministic prep lookahead candidates (default 1 = disabled; e.g. 3 enables lookahead).",
    )
    parser.add_argument(
        "--lookahead-margin",
        type=float,
        default=0.50,
        help="Logit margin threshold below which 1-step lookahead tie-breaking activates (default 0.50).",
    )
    parser.add_argument(
        "--synergy-prior-weight",
        type=float,
        default=0.0,
        help="Soft prior weight for confidence-gated Top-3 commander synergies from checkpoints/synergy_experiment.json (default 0.0).",
    )
    parser.add_argument(
        "--prior-min-tstat",
        type=float,
        default=1.50,
        help="Minimum t_stat_vs_free required to activate a commander-synergy prior (default 1.50).",
    )
    parser.add_argument(
        "--prior-min-delta",
        type=float,
        default=0.15,
        help="Minimum delta_vs_free placement uplift required to activate a commander-synergy prior (default 0.15).",
    )
    parser.add_argument(
        "--prior-min-active",
        type=float,
        default=0.40,
        help="Minimum target_active_rate required to activate a commander-synergy prior (default 0.40).",
    )
    parser.add_argument(
        "--benchmark-commanders",
        action="store_true",
        help="Run deterministic per-Commander ONNX benchmark across identical seeds and print leaderboard.",
    )
    parser.add_argument(
        "--episodes-per-commander",
        type=int,
        default=50,
        help="Same-seed episodes per Commander for --benchmark-commanders (default 50).",
    )
    parser.add_argument(
        "--base-seed",
        type=int,
        default=5000,
        help="Base episode seed for --benchmark-commanders (default 5000).",
    )
    parser.add_argument(
        "--commanders",
        type=str,
        default=None,
        help="Optional comma-separated subset of Commander IDs (default: all Commanders in mcgg_config.json).",
    )
    parser.add_argument(
        "--obs-schema-version",
        type=str,
        default=None,
        choices=["3.0.0"],
        help="Canonical observation schema version ('3.0.0'->1759); non-1759 ONNX models fail fast.",
    )
    parser.add_argument(
        "--output-json",
        type=str,
        default=None,
        help="Output JSON path for --benchmark-commanders (default checkpoints/commander_benchmark.json).",
    )
    args = parser.parse_args()

    root = resolve_project_root(args.project_root)
    config = load_config(root / "configs" / "mcgg_config.json")
    model_path = Path(args.model) if args.model else (root / "checkpoints" / "ppo_mcgg.zip")
    from src.rl_utils import resolve_default_onnx_path

    onnx_path = resolve_default_onnx_path(
        root,
        explicit_onnx=args.onnx,
        prefer_best=bool(args.prefer_best_model),
    )
    if args.self_play_max_prep_steps is not None:
        config.raw.setdefault("lobby_bots", {})["self_play_max_prep_steps"] = int(args.self_play_max_prep_steps)
    if args.bot_reroll_budget is not None:
        config.raw.setdefault("lobby_bots", {})["bot_reroll_budget_per_round"] = int(args.bot_reroll_budget)
    from src.visual_db import detect_onnx_obs_schema

    detect_onnx_obs_schema(
        onnx_path if onnx_path.exists() else None,
        config=config,
        explicit_version=args.obs_schema_version,
    )
    from src.rl_utils import resolve_commander_pool
    from src.state_schema import get_observation_size

    print(
        f"[local_infer_runner] obs_schema_version={config.obs_schema_version} "
        f"(obs_n={get_observation_size(config)}, commanders={len(resolve_commander_pool(config))})"
    )

    priors = (
        load_commander_synergy_priors(
            root,
            min_tstat=args.prior_min_tstat,
            min_delta=args.prior_min_delta,
            min_active=args.prior_min_active,
        )
        if args.synergy_prior_weight > 0.0
        else None
    )

    if args.benchmark_commanders:
        cmd_filter = (
            [c.strip() for c in args.commanders.split(",") if c.strip()]
            if args.commanders
            else None
        )
        report = benchmark_commanders_onnx(
            config=config,
            onnx_path=onnx_path,
            episodes_per_commander=args.episodes_per_commander,
            base_seed=args.base_seed,
            commander_ids=cmd_filter,
            lookahead_k=args.lookahead_k,
            lookahead_margin=args.lookahead_margin,
            synergy_prior_weight=args.synergy_prior_weight,
            commander_synergy_priors=priors,
            prior_min_tstat=args.prior_min_tstat,
            prior_min_delta=args.prior_min_delta,
            prior_min_active=args.prior_min_active,
        )
        out_path = Path(args.output_json) if args.output_json else (root / "checkpoints" / "commander_benchmark.json")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(format_commander_leaderboard_markdown(report))
        print(f"\nSaved full Commander benchmark JSON -> {out_path}")
        return

    if args.obs_json:
        with Path(args.obs_json).open("r", encoding="utf-8") as f:
            raw_obs = json.load(f)
    else:
        raw_obs = {
            "round_num": 1,
            "hp": config.board["starting_hp"],
            "gold": config.economy["starting_gold"],
            "level": config.economy.get("starting_level", 3),
            "xp": 0,
            "shop": [u.id for u in config.units[: int(config.economy["shop_slots"])]],
            "bench": [],
            "board": [],
        }

    result = recommend_action(
        raw_obs,
        config,
        model_path=model_path,
        onnx_path=onnx_path,
        lookahead_k=args.lookahead_k,
        lookahead_margin=args.lookahead_margin,
        synergy_prior_weight=args.synergy_prior_weight,
        commander_synergy_priors=priors,
        prior_min_tstat=args.prior_min_tstat,
        prior_min_delta=args.prior_min_delta,
        prior_min_active=args.prior_min_active,
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
