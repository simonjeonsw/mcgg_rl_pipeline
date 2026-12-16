"""Advisory-only local inference runner for MCGG RL pipeline (v2)."""

from __future__ import annotations

import argparse
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from src.card_engine import (
    get_effective_max_interest,
    get_effective_reroll_cost,
    resolve_card_obs_archetype,
)
from src.config_loader import MCGGConfig, load_config, resolve_project_root
from src.cv_stub_and_guard import (
    DEFAULT_SAFETY_POLICY,
    assert_advisory_only,
    parse_cv_observation_stub,
)
from src.state_schema import (
    GameState,
    can_buy_and_merge,
    compute_active_synergies,
    encode_observation,
    get_action_layout,
    get_merge_count_for_unit,
    legal_action_mask,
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
    max_prep = int(config.economy.get("max_prep_actions_per_round", 15))

    # 1. Go Go Card selection (reroll once if both offers are low-value archetypes)
    if layout["card_offset"] >= 0 and state.card_phase_active:
        pref = {
            "exp_or_capacity": 6,
            "combat_buff": 5,
            "economy": 5,
            "equipment": 4,
            "synergy": 3,
            "hero_recruit": 2,
        }
        best_c: Optional[int] = None
        best_score = -1
        for k in range(2):
            act = layout["card_offset"] + k
            if mask[act] == 1:
                c_key = resolve_card_obs_archetype(state.card_offers[k], config) if k < len(state.card_offers) else ""
                sc = pref.get(c_key, 0)
                if sc > best_score:
                    best_score = sc
                    best_c = act
        reroll_card_act = layout["card_offset"] + 2
        if best_score <= 2 and mask[reroll_card_act] == 1:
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
        if state.commander_id != "franco" or len(state.commander_state.get("franco_loot", [])) >= 2 or state.hp <= 40:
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

    syn_counts = compute_active_synergies(state.board, config, state.match_bonus_synergies)
    syn_next_threshold: Dict[str, int] = {}
    for sdef in config.synergies:
        cur_c = syn_counts.get(sdef.id, 0)
        nxt = next((t for t in sdef.thresholds if t > cur_c), None)
        if nxt is not None:
            syn_next_threshold[sdef.id] = nxt - cur_c

    def _unit_board_value(uid: str, star: int, item_cnt: int = 0) -> float:
        udef = unit_map[uid]
        syn_val = 0.0
        for s in udef.synergies:
            dist = syn_next_threshold.get(s)
            if dist == 1:
                syn_val += 3.5
            elif syn_counts.get(s, 0) >= 1:
                syn_val += 1.8
        return (star ** 1.7) * (5.5 + udef.cost * 2.2) + syn_val + item_cnt * 3.0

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

    # 5. Always buy any shop unit that triggers an immediate merge (2★ or 3★)
    for i in range(layout["shop_slots"]):
        act = 1 + i
        if mask[act] == 1:
            uid = state.shop[i]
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

    # Interest & tempo leveling parameters
    interest_step = int(config.economy.get("interest_step", 10))
    max_interest = get_effective_max_interest(state, config)
    interest_per = max(1, int(config.economy.get("interest_per_step", 2)))
    max_interest_gold = (max_interest // interest_per) * interest_step
    low_hp = state.hp <= 38
    gold_floor = 0 if (low_hp or state.round_num <= 3) else min(max_interest_gold, 20 + state.max_interest_bonus * 5)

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
        hits_threshold = any(syn_next_threshold.get(s) == 1 for s in udef.synergies)

        if is_free:
            score = 80.0 + udef.cost * 3.0 + owned_copies * 5.0
            if best_buy is None or score > best_buy[0]:
                best_buy = (score, act)
        elif owned_copies >= 2 and (state.gold - eff_cost >= gold_floor or low_hp or udef.cost >= 3):
            # Prioritize finishing pairs & 3★ on 2G+ carries without ruining economy on 1G late game
            if owned_copies >= 3 and udef.cost == 1 and state.level >= 7 and owned_copies < 6:
                continue
            score = 45.0 + owned_copies * 7.0 + udef.cost * 3.0 + syn_overlap * 1.5
            if best_buy is None or score > best_buy[0]:
                best_buy = (score, act)
        elif owned_copies == 1 and (state.gold - eff_cost >= gold_floor or state.round_num <= 5 or low_hp):
            if udef.cost >= 2 or state.round_num <= 8:
                score = 26.0 + udef.cost * 2.5 + syn_overlap * 2.0 + (4.0 if hits_threshold else 0.0)
                if best_buy is None or score > best_buy[0]:
                    best_buy = (score, act)
        elif len(state.board) < board_cap:
            score = 18.0 + udef.cost * 2.2 + syn_overlap * 2.5 + (6.0 if hits_threshold else 0.0)
            if best_buy is None or score > best_buy[0]:
                best_buy = (score, act)
        elif occupied_bench < 5 and (state.gold - eff_cost >= gold_floor) and (
            hits_threshold or (syn_overlap >= 2) or (udef.cost >= 4 and state.level >= 7)
        ):
            score = 12.0 + udef.cost * 2.5 + syn_overlap * 2.2 + (6.0 if hits_threshold else 0.0)
            if best_buy is None or score > best_buy[0]:
                best_buy = (score, act)
    if best_buy is not None:
        return best_buy[1]

    # 9. Tempo leveling curve (push Lv.7 -> Lv.8 -> Lv.9 ahead of slow-roll lobbies)
    xp_cost = int(config.economy["xp_buy_cost"])
    max_level = int(config.economy["max_level"])
    eff_reroll_cost = get_effective_reroll_cost(state, config)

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
        target_lvl = 6
    elif state.round_num <= 11:
        target_lvl = 7
    elif state.round_num <= 16:
        target_lvl = 8
    else:
        target_lvl = min(max_level, 9)

    if state.level < target_lvl and mask[layout["xp_idx"]] == 1 and state.gold - xp_cost >= gold_floor:
        return layout["xp_idx"]

    # 10. Emergency low-HP roll-down OR Lv.8+ stabilization roll-down for 2★ carries
    has_pairs_or_carries = any(
        (2 <= c < 9) for uid, c in copies_by_uid.items() if uid not in has_3star
    ) or bool(has_2star - has_3star)

    if (
        mask[layout["reroll_idx"]] == 1
        and occupied_bench < layout["bench_size"]
        and state.prep_actions_this_round < max_prep - 2
    ):
        if low_hp and state.level >= 6 and state.gold >= eff_reroll_cost + 2:
            return layout["reroll_idx"]
        if state.level >= 8 and has_pairs_or_carries and state.gold - eff_reroll_cost >= gold_floor:
            return layout["reroll_idx"]

    # Excess gold beyond interest floor -> push to Lv.9 / Lv.10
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


def recommend_action(
    raw_obs: Dict[str, Any],
    config: MCGGConfig,
    model_path: Optional[Path] = None,
    onnx_path: Optional[Path] = None,
    onnx_session: Optional[Any] = None,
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
            logits = sess.run(["action_logits"], {"obs": np.asarray([obs_vec], dtype=np.float32)})[0][0]
            if len(logits) == len(mask):
                ranked = _masked_softmax_top_k([float(x) for x in logits], mask, k=3)
                if ranked:
                    chosen_action = ranked[0][0]
                    top_actions = ranked
                    backend = "onnxruntime"
        except Exception:
            pass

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
        except Exception:
            pass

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

    def _select_action(obs: Any, mask: List[int]) -> int:
        if policy_fn is not None:
            return int(policy_fn(obs, mask))
        import numpy as np  # type: ignore

        obs_arr = np.asarray(obs, dtype=np.float32).reshape(1, -1)
        logits = sess.run(["action_logits"], {"obs": obs_arr})[0][0]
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
                act = _select_action(obs, mask)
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
        "--output-json",
        type=str,
        default=None,
        help="Output JSON path for --benchmark-commanders (default checkpoints/commander_benchmark.json).",
    )
    args = parser.parse_args()

    root = resolve_project_root(args.project_root)
    config = load_config(root / "configs" / "mcgg_config.json")
    model_path = Path(args.model) if args.model else (root / "checkpoints" / "ppo_mcgg.zip")
    if args.onnx:
        onnx_path = Path(args.onnx)
    else:
        default_onnx = root / "checkpoints" / "ppo_mcgg.onnx"
        best_onnx = root / "checkpoints" / "best" / "ppo_mcgg_best.onnx"
        onnx_path = default_onnx if default_onnx.exists() else (best_onnx if best_onnx.exists() else default_onnx)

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

    result = recommend_action(raw_obs, config, model_path=model_path, onnx_path=onnx_path)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
