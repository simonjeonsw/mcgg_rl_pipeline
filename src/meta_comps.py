"""Config-driven Season 8 Meta Composition loader, matcher, and MetaCompBot policy (v2.7.2).

Reads `configs/meta_comps.json` and validates every hero/synergy ID against `MCGGConfig`.
Shared by:
  1) `LobbyManager` (`src/lobby_bots.py`) to run realistic `meta_comp` opponents that build
     toward real current-season meta lineups without modifying `obs_n == 1712` or `action_n == 65`.
  2) `MCGGOverlayApp` (`src/overlay_advisor.py`) to display the best-matching Goal Comp,
     completion percentage, missing core heroes, recommended carry items, and positioning hints.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from src.card_engine import (
    get_effective_max_interest,
    get_effective_reroll_cost,
    resolve_card_obs_archetype,
    score_card_offer,
)
from src.config_loader import MCGGConfig, resolve_project_root
from src.state_schema import (
    GameState,
    UnitInstance,
    can_buy_and_merge,
    compute_active_synergies,
    get_action_layout,
    get_merge_count_for_unit,
)


def load_meta_comps(
    config: MCGGConfig,
    project_root: Optional[Path] = None,
    meta_comps_path: Optional[Path] = None,
) -> List[Dict[str, Any]]:
    """Load and validate current-season meta comps from `configs/meta_comps.json` (cached on config)."""
    if meta_comps_path is None:
        cached = getattr(config, "_meta_comps_cache", None)
        if cached is not None:
            return cached

    if meta_comps_path is not None:
        path = Path(meta_comps_path)
    else:
        root = resolve_project_root(project_root)
        path = root / "configs" / "meta_comps.json"
    if not path.exists():
        return []

    raw = json.loads(path.read_text(encoding="utf-8"))
    unit_ids = set(config.unit_by_id.keys())
    syn_ids = set(config.synergy_by_id.keys())
    valid_comps: List[Dict[str, Any]] = []

    for comp in raw.get("comps", []):
        if not isinstance(comp, dict) or not comp.get("id"):
            continue
        core = [str(u) for u in comp.get("core_units", []) if str(u) in unit_ids]
        flex = [str(u) for u in comp.get("flex_units", []) if str(u) in unit_ids]
        syns = {str(k): int(v) for k, v in comp.get("target_synergies", {}).items() if str(k) in syn_ids}
        if not core:
            continue
        cleaned = dict(comp)
        cleaned["core_units"] = core
        cleaned["flex_units"] = flex
        cleaned["target_synergies"] = syns
        valid_comps.append(cleaned)

    if meta_comps_path is None:
        setattr(config, "_meta_comps_cache", valid_comps)
    return valid_comps


def match_best_meta_comps(
    board: Sequence[UnitInstance],
    bench: Sequence[Optional[UnitInstance]],
    config: MCGGConfig,
    meta_comps: Optional[Sequence[Dict[str, Any]]] = None,
    commander_id: str = "",
    match_bonus_synergies: Optional[Dict[str, List[str]]] = None,
    top_k: int = 2,
) -> List[Dict[str, Any]]:
    """Rank current-season meta comps against owned board/bench heroes, active synergies & commander."""
    comps = list(meta_comps) if meta_comps is not None else load_meta_comps(config)
    if not comps:
        return []

    unit_map = config.unit_by_id
    item_names = {
        str(it["id"]): str(it.get("name", it["id"]))
        for it in config.raw.get("item_archetypes", [])
        if isinstance(it, dict) and it.get("id")
    }
    owned_max_star: Dict[str, int] = {}
    for u in board:
        owned_max_star[u.unit_id] = max(owned_max_star.get(u.unit_id, 0), int(u.star))
    for u in bench:
        if u is not None:
            owned_max_star[u.unit_id] = max(owned_max_star.get(u.unit_id, 0), int(u.star))

    syn_counts = compute_active_synergies(list(board), config, match_bonus_synergies)
    tier_bonus_map = {"S": 3.5, "A": 1.5, "B": 0.0}

    scored: List[Tuple[float, Dict[str, Any]]] = []
    for comp in comps:
        core = comp["core_units"]
        flex = comp.get("flex_units", [])
        target_syns = comp.get("target_synergies", {})

        owned_core = [u for u in core if u in owned_max_star]
        missing_core = [u for u in core if u not in owned_max_star]
        owned_flex = [u for u in flex if u in owned_max_star]

        score = tier_bonus_map.get(str(comp.get("tier", "A")), 0.0)
        for uid in owned_core:
            udef = unit_map.get(uid)
            cost_w = (udef.cost if udef else 2) * 1.6
            star_w = owned_max_star[uid] * 5.0
            score += 8.0 + cost_w + star_w
            if uid == comp.get("main_carry"):
                score += 6.0
        for uid in owned_flex:
            score += 3.5 + owned_max_star[uid] * 1.5
        for sid, target_cnt in target_syns.items():
            cur_cnt = syn_counts.get(sid, 0)
            score += min(cur_cnt, target_cnt) * 4.0
        if commander_id and commander_id in comp.get("recommended_commanders", []):
            score += 4.5

        completion_pct = round(100.0 * len(owned_core) / max(1, len(core)), 1)
        carry_id = str(comp.get("main_carry", ""))
        tank_id = str(comp.get("main_tank", ""))
        carry_name = unit_map[carry_id].name if carry_id in unit_map else carry_id
        tank_name = unit_map[tank_id].name if tank_id in unit_map else tank_id
        carry_item_names = [item_names.get(it_id, it_id) for it_id in comp.get("carry_items", [])]
        missing_names = [unit_map[u].name if u in unit_map else u for u in missing_core]

        scored.append(
            (
                score,
                {
                    "id": comp["id"],
                    "name": comp["name"],
                    "tier": comp.get("tier", "A"),
                    "score": round(score, 2),
                    "completion_pct": completion_pct,
                    "owned_core_count": len(owned_core),
                    "total_core_count": len(core),
                    "missing_core": missing_core,
                    "missing_core_names": missing_names,
                    "main_carry_id": carry_id,
                    "main_carry_name": carry_name,
                    "main_tank_id": tank_id,
                    "main_tank_name": tank_name,
                    "carry_items": carry_item_names,
                    "preferred_formation": int(comp.get("preferred_formation", 0)),
                    "positioning_hint": str(comp.get("positioning_hint", "")),
                },
            )
        )

    scored.sort(key=lambda pair: (-pair[0], pair[1]["id"]))
    return [item for _, item in scored[: max(1, int(top_k))]]


def meta_comp_bot_action(
    state: GameState,
    mask: List[int],
    config: MCGGConfig,
    target_comp: Dict[str, Any],
) -> int:
    """Goal-comp-driven competitive bot policy (`MetaCompBot`) targeting a Season 8 meta lineup.

    Combines tempo economy/leveling (`Lv.7->8->9`), bench clutter clearing, full-board quality swaps,
    and emergency roll-down with strong buy/deploy preference for `target_comp['core_units']`,
    `target_comp['flex_units']`, and `target_comp['target_synergies']`.
    """
    layout = get_action_layout(config)
    unit_map = config.unit_by_id
    max_prep = int(config.economy.get("max_prep_actions_per_round", 22))

    core_set = set(target_comp.get("core_units", []))
    flex_set = set(target_comp.get("flex_units", []))
    target_syns = set(target_comp.get("target_synergies", {}).keys())
    main_carry = str(target_comp.get("main_carry", ""))
    pref_form = int(target_comp.get("preferred_formation", 0))

    # 1. Go Go Card pick (v2.7.9 config-driven scoring aligned with target comp synergies)
    if layout["card_offset"] >= 0 and state.card_phase_active:
        best_c: Optional[int] = None
        best_sc = -1e9
        for k in range(2):
            act = layout["card_offset"] + k
            if mask[act] == 1:
                sc = (
                    score_card_offer(state.card_offers[k], state, config, preferred_synergies=list(target_syns))
                    if k < len(state.card_offers)
                    else 0.0
                )
                if sc > best_sc:
                    best_sc = sc
                    best_c = act
        reroll_c_act = layout["card_offset"] + 2
        reroll_thresh = 6.5 if state.current_card_rarity == "blue" else 9.0
        if best_sc < reroll_thresh and mask[reroll_c_act] == 1:
            return reroll_c_act
        if best_c is not None:
            return best_c

    # 2. Consume crystal, equip items, and trigger active Commander Skill
    if layout["crystal_idx"] >= 0 and mask[layout["crystal_idx"]] == 1:
        return layout["crystal_idx"]
    for k in range(layout["item_bag_size"]):
        if mask[layout["equip_offset"] + k] == 1:
            return layout["equip_offset"] + k
    cmd_idx = layout.get("cmd_skill_idx", -1)
    if cmd_idx >= 0 and mask[cmd_idx] == 1:
        if state.commander_id != "franco" or len(state.commander_state.get("franco_loot", [])) >= 2 or state.hp <= 40:
            return cmd_idx

    # 3. Formation alignment (respect target comp preference or counter heavy assassin threat)
    if len(state.board) >= 3 and not state.formation_changed_this_round:
        desired_form = 1 if (state.next_opp_assassin_count >= 2 or pref_form == 1) else 0
        f_act = layout["formation_offset"] + desired_form
        if state.formation_id != desired_form and mask[f_act] == 1:
            return f_act

    syn_counts = compute_active_synergies(state.board, config, state.match_bonus_synergies)
    board_uids = {u.unit_id for u in state.board}

    def _comp_unit_value(uid: str, star: int, item_cnt: int = 0) -> float:
        udef = unit_map[uid]
        in_core = 14.0 if uid in core_set else (6.0 if uid in flex_set else 0.0)
        carry_b = 7.0 if uid == main_carry else 0.0
        syn_b = sum(3.2 for s in udef.synergies if s in target_syns)
        syn_b += sum(1.5 for s in udef.synergies if syn_counts.get(s, 0) >= 1)
        return (star ** 1.7) * (5.0 + udef.cost * 2.2) + in_core + carry_b + syn_b + item_cnt * 3.0

    # 4. Deploy highest-value comp bench unit if board has space
    best_dep: Optional[Tuple[float, int]] = None
    for j in range(layout["bench_size"]):
        act = layout["deploy_offset"] + j
        if mask[act] == 1 and j < len(state.bench) and state.bench[j] is not None:
            inst = state.bench[j]
            dup_pen = -12.0 if (inst.unit_id in board_uids and inst.star == 1) else 0.0
            val = _comp_unit_value(inst.unit_id, inst.star, len(inst.items)) + dup_pen
            if best_dep is None or val > best_dep[0]:
                best_dep = (val, act)
    if best_dep is not None:
        return best_dep[1]

    # Count copies across board + bench
    copies_by_uid: Dict[str, int] = {}
    has_3star: set[str] = set()
    for u in state.board:
        mc = get_merge_count_for_unit(u.unit_id, config)
        copies_by_uid[u.unit_id] = copies_by_uid.get(u.unit_id, 0) + (mc ** (u.star - 1))
        if u.star >= 3:
            has_3star.add(u.unit_id)
    for u in state.bench:
        if u is not None:
            mc = get_merge_count_for_unit(u.unit_id, config)
            copies_by_uid[u.unit_id] = copies_by_uid.get(u.unit_id, 0) + (mc ** (u.star - 1))
            if u.star >= 3:
                has_3star.add(u.unit_id)

    # 5. Always buy immediate merges (2★ or 3★) for comp units or strong carries
    for i in range(layout["shop_slots"]):
        act = 1 + i
        if mask[act] == 1:
            uid = state.shop[i]
            if uid is not None and uid not in has_3star and can_buy_and_merge(state, uid, config):
                if uid in core_set or uid in flex_set or state.round_num <= 10 or unit_map[uid].cost >= 4:
                    return act

    # 6. Upgrade full board by swapping out non-comp 1★ filler for a stronger core comp bench unit
    board_cap = min(layout["max_board_slots"], state.level + state.bonus_capacity)
    if len(state.board) >= board_cap and state.prep_actions_this_round < max_prep - 2:
        best_bench_val = -1.0
        for inst in state.bench:
            if inst is not None and (inst.unit_id not in board_uids or inst.star >= 2):
                v = _comp_unit_value(inst.unit_id, inst.star, len(inst.items))
                if v > best_bench_val:
                    best_bench_val = v
        if best_bench_val > 0.0:
            weak_cands: List[Tuple[float, int]] = []
            for k, u in enumerate(state.board):
                if u.star == 1 and len(u.items) == 0 and len(u.bonus_synergies) == 0:
                    bv = _comp_unit_value(u.unit_id, u.star, 0)
                    if best_bench_val - bv >= 6.0:
                        weak_cands.append((bv, k))
            if weak_cands:
                weak_cands.sort(key=lambda t: t[0])
                wk_idx = weak_cands[0][1]
                wk_u = state.board[wk_idx]
                recall_act = layout["recall_board_offset"] + wk_idx
                sell_b_act = layout["sell_board_offset"] + wk_idx
                if (wk_u.unit_id in core_set or copies_by_uid.get(wk_u.unit_id, 1) >= 2) and mask[recall_act] == 1:
                    return recall_act
                if mask[sell_b_act] == 1:
                    return sell_b_act

    # 7. Clear non-comp 1★ bench clutter when bench >= 6
    occupied_bench = sum(1 for b in state.bench if b is not None)
    if occupied_bench >= 6:
        clutter: List[Tuple[Tuple[int, int, int], int]] = []
        for j in range(layout["bench_size"]):
            inst = state.bench[j]
            if inst is not None and inst.star == 1 and copies_by_uid.get(inst.unit_id, 0) == 1:
                act = layout["sell_offset"] + j
                if mask[act] == 1:
                    in_comp = 2 if inst.unit_id in core_set else (1 if inst.unit_id in flex_set else 0)
                    clutter.append(((in_comp, unit_map[inst.unit_id].cost, j), act))
        if clutter:
            clutter.sort(key=lambda t: t[0])
            if clutter[0][0][0] == 0 or occupied_bench >= 7:
                return clutter[0][1]

    # Interest & tempo leveling
    interest_step = int(config.economy.get("interest_step", 10))
    max_interest = get_effective_max_interest(state, config)
    interest_per = max(1, int(config.economy.get("interest_per_step", 2)))
    max_interest_gold = (max_interest // interest_per) * interest_step
    low_hp = state.hp <= 38
    gold_floor = 0 if (low_hp or state.round_num <= 3) else min(max_interest_gold, 20 + state.max_interest_bonus * 5)

    # 8. Buy comp core/flex heroes, free slots, and early synergy holders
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
        owned = copies_by_uid.get(uid, 0)
        in_core = uid in core_set
        in_flex = uid in flex_set
        syn_hit = any(s in target_syns for s in udef.synergies)

        if is_free:
            sc = 85.0 + (20.0 if in_core else 0.0) + udef.cost * 3.0
            if best_buy is None or sc > best_buy[0]:
                best_buy = (sc, act)
        elif in_core and (owned == 0 or owned < 3 or uid == main_carry or udef.cost >= 3):
            if state.gold - eff_cost >= gold_floor or low_hp or owned == 0 or owned == 2 or state.round_num <= 5:
                sc = 55.0 + (15.0 if uid == main_carry else 0.0) + (12.0 if owned == 0 else owned * 5.0) + udef.cost * 3.0
                if best_buy is None or sc > best_buy[0]:
                    best_buy = (sc, act)
        elif in_flex and (state.gold - eff_cost >= gold_floor or len(state.board) < board_cap):
            if owned < 3:
                sc = 32.0 + owned * 4.0 + udef.cost * 2.0
                if best_buy is None or sc > best_buy[0]:
                    best_buy = (sc, act)
        elif (len(state.board) < board_cap) or (state.round_num <= 7 and syn_hit and occupied_bench < 5 and state.gold - eff_cost >= gold_floor):
            sc = 18.0 + (6.0 if syn_hit else 0.0) + udef.cost * 1.8 + owned * 4.0
            if best_buy is None or sc > best_buy[0]:
                best_buy = (sc, act)
    if best_buy is not None:
        return best_buy[1]

    # 9. Free rerolls & tempo leveling toward Lv.8/9 where core 4G/5G comp carries appear
    xp_cost = int(config.economy["xp_buy_cost"])
    max_level = int(config.economy["max_level"])
    eff_rc = get_effective_reroll_cost(state, config)

    if (
        eff_rc == 0
        and mask[layout["reroll_idx"]] == 1
        and occupied_bench < layout["bench_size"]
        and state.prep_actions_this_round < max_prep - 2
    ):
        return layout["reroll_idx"]

    target_lvl = 4 if state.round_num <= 4 else (6 if state.round_num <= 7 else (7 if state.round_num <= 11 else (8 if state.round_num <= 16 else min(max_level, 9))))
    if state.level < target_lvl and mask[layout["xp_idx"]] == 1 and state.gold - xp_cost >= gold_floor:
        return layout["xp_idx"]

    # 10. Roll down at Lv.8+ or low HP to finish core 2★ comp carries
    missing_core_cnt = sum(1 for u in core_set if copies_by_uid.get(u, 0) < 3)
    if (
        mask[layout["reroll_idx"]] == 1
        and occupied_bench < layout["bench_size"]
        and state.prep_actions_this_round < max_prep - 2
    ):
        if low_hp and state.level >= 6 and state.gold >= eff_rc + 2:
            return layout["reroll_idx"]
        if state.level >= 8 and missing_core_cnt > 0 and state.gold - eff_rc >= gold_floor:
            return layout["reroll_idx"]

    if mask[layout["xp_idx"]] == 1 and state.gold - xp_cost >= gold_floor:
        return layout["xp_idx"]

    return 0
