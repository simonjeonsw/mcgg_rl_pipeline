"""Modular config-driven Go Go Card engine shared by MCGGSimEnv and LobbyManager (v2.7.0).

All card definitions live in `configs/mcgg_config.json["card_catalog"]` (with backward-compatible
fallback to `card_effect_archetypes`). Each catalog card maps via `obs_archetype_id` onto the 6
canonical observation archetypes (`economy`, `exp_or_capacity`, `equipment`, `hero_recruit`,
`synergy`, `combat_buff`), preserving `obs_n == 1759` and `action_n == 65`.

Shared-pool invariant: every card-granted hero is strictly drawn from `pool_remaining` and
only minted when bench space or an immediate merge exists (otherwise refunded in gold so total
shared-pool copies stay strictly conserved at 914/914).
"""

from __future__ import annotations

import random
from typing import Any, Callable, Dict, List, Optional, Sequence

from src.config_loader import MCGGConfig
from src.state_schema import (
    GameState,
    UnitInstance,
    can_buy_and_merge,
    compute_active_synergies,
    get_merge_count_for_unit,
)


def get_card_catalog(config: MCGGConfig) -> Dict[str, Dict[str, Any]]:
    """Return mapping of card_id -> catalog entry from config (cached on config)."""
    cached = getattr(config, "_card_catalog_cache", None)
    if cached is not None:
        return cached
    catalog: Dict[str, Dict[str, Any]] = {}
    for entry in config.raw.get("card_catalog", []):
        if isinstance(entry, dict) and entry.get("id"):
            catalog[str(entry["id"])] = entry
    setattr(config, "_card_catalog_cache", catalog)
    return catalog


def resolve_card_obs_archetype(card_id: str, config: MCGGConfig) -> str:
    """Resolve a card_id (or legacy alias / archetype key) to one of the 6 canonical obs_archetype_id keys."""
    archetypes = config.raw.get("card_effect_archetypes", {})
    if card_id in archetypes:
        return card_id
    entry = get_card_catalog(config).get(card_id)
    if entry is None:
        legacy = config.raw.get("card_legacy_aliases", {})
        if isinstance(legacy, dict) and card_id in legacy:
            entry = legacy[card_id]
    if entry is not None:
        obs_arch = str(entry.get("obs_archetype_id", ""))
        if obs_arch in archetypes:
            return obs_arch
    return card_id


def roll_card_offers(
    config: MCGGConfig,
    rarity: str,
    rng: random.Random,
    count: int = 2,
    exclude_ids: Optional[Sequence[str]] = None,
    commander_id: str = "",
    round_num: int = 99,
) -> List[str]:
    """Roll `count` distinct eligible Go Go Card IDs for `rarity` from config['card_catalog'].

    Enforces `sim_enabled=True`, `exclusive_commander_id` matching `commander_id` (if set),
    and `min_round <= round_num` (e.g. gating Purple 3★ Hero Augments out of Round 2 `I-2`).
    """
    catalog = get_card_catalog(config)
    excl = set(exclude_ids or [])
    if catalog:
        cid_cur = str(commander_id or "").strip()
        r_cur = int(round_num)

        def _is_eligible(cdef: Dict[str, Any]) -> bool:
            if not bool(cdef.get("sim_enabled", True)):
                return False
            excl_cmd = str(cdef.get("exclusive_commander_id", "") or "").strip()
            if excl_cmd and excl_cmd != cid_cur:
                return False
            excl_out = str(cdef.get("exclude_commander_id", "") or "").strip()
            if excl_out and excl_out == cid_cur:
                return False
            if r_cur < int(cdef.get("min_round", 1)):
                return False
            return True

        pool_src = {cid: cdef for cid, cdef in catalog.items() if _is_eligible(cdef)}
        if not pool_src:
            pool_src = {
                cid: cdef
                for cid, cdef in catalog.items()
                if bool(cdef.get("sim_enabled", True)) and not str(cdef.get("exclusive_commander_id", "") or "").strip()
            } or catalog

        rarity_pool = [
            cid for cid, cdef in pool_src.items() if str(cdef.get("rarity", "blue")) == rarity and cid not in excl
        ]
        if len(rarity_pool) < count:
            rarity_pool = [cid for cid, cdef in pool_src.items() if str(cdef.get("rarity", "blue")) == rarity]
        if len(rarity_pool) < count:
            rarity_pool = [cid for cid in pool_src.keys() if cid not in excl] or list(pool_src.keys())
        if len(rarity_pool) >= count:
            return rng.sample(rarity_pool, k=count)
        return [rng.choice(rarity_pool) for _ in range(count)]

    # Fallback to legacy archetype keys if card_catalog is absent
    keys = list(config.raw.get("card_effect_archetypes", {}).keys()) or ["economy", "combat_buff"]
    if len(keys) >= count:
        return rng.sample(keys, k=count)
    return [rng.choice(keys) for _ in range(count)]


def get_effective_reroll_cost(entity: Any, config: MCGGConfig) -> int:
    """Return effective gold cost of a shop reroll (0 while free_rerolls_left > 0)."""
    if int(getattr(entity, "free_rerolls_left", 0)) > 0:
        return 0
    base_cost = int(config.economy.get("reroll_cost", 2))
    discount = max(0, int(getattr(entity, "reroll_cost_discount", 0)))
    return max(1, base_cost - discount)


def get_effective_max_interest(entity: Any, config: MCGGConfig) -> int:
    """Return effective max interest cap (base max_interest + card max_interest_bonus)."""
    base_cap = int(config.economy.get("max_interest", 4))
    bonus = max(0, int(getattr(entity, "max_interest_bonus", 0)))
    return base_cap + bonus


def consume_reroll_payment(entity: Any, config: MCGGConfig) -> int:
    """Consume either 1 free reroll or deduct effective reroll gold cost; returns gold spent."""
    free_left = int(getattr(entity, "free_rerolls_left", 0))
    if free_left > 0:
        entity.free_rerolls_left = free_left - 1
        return 0
    cost = get_effective_reroll_cost(entity, config)
    entity.gold -= cost
    return cost


def on_card_round_start(entity: Any) -> None:
    """Apply per-round persistent Go Go Card triggers (free rerolls & finite-duration gold payouts)."""
    per_round = int(getattr(entity, "free_rerolls_per_round", 0))
    if per_round > 0:
        cur = int(getattr(entity, "free_rerolls_left", 0))
        entity.free_rerolls_left = min(20, cur + per_round)

    temp_rounds = int(getattr(entity, "temp_gold_rounds_left", 0))
    temp_gold = int(getattr(entity, "temp_gold_per_round", 0))
    if temp_rounds > 0 and temp_gold > 0:
        entity.gold = int(getattr(entity, "gold", 0)) + temp_gold
        temp_rounds -= 1
        entity.temp_gold_rounds_left = temp_rounds
        if temp_rounds <= 0:
            entity.temp_gold_per_round = 0


def _grant_pool_conserved_heroes(
    entity: Any,
    count: int,
    cost_tier: int,
    pool_remaining: Dict[str, int],
    config: MCGGConfig,
    rng: random.Random,
    merge_fn: Optional[Callable[[Optional[UnitInstance]], float]] = None,
) -> float:
    """Draw up to `count` heroes of `cost_tier` strictly from `pool_remaining` (never minting copies)."""
    reward_delta = 0.0
    if count <= 0:
        return 0.0
    unit_map = config.unit_by_id
    for _ in range(count):
        cands = [
            u.id
            for u in config.units
            if u.shop_rollable and u.cost == cost_tier and pool_remaining.get(u.id, 0) > 0
        ]
        if not cands:
            cands = [
                u.id
                for u in config.units
                if u.shop_rollable and pool_remaining.get(u.id, 0) > 0
            ]
        if not cands:
            entity.gold += max(1, cost_tier)
            continue

        picked_uid = rng.choice(cands)
        has_bench_space = any(b is None for b in entity.bench)
        can_merge_now = False
        if not has_bench_space:
            # Build lightweight view for can_buy_and_merge (works for both GameState and BotPlayer)
            proxy_state = (
                entity
                if isinstance(entity, GameState)
                else GameState(
                    round_num=1,
                    hp=int(getattr(entity, "hp", 100)),
                    gold=int(getattr(entity, "gold", 0)),
                    level=int(getattr(entity, "level", 3)),
                    xp=int(getattr(entity, "xp", 0)),
                    shop=[],
                    bench=entity.bench,
                    board=entity.board,
                    pool_remaining=pool_remaining,
                )
            )
            can_merge_now = can_buy_and_merge(proxy_state, picked_uid, config)

        if has_bench_space:
            pool_remaining[picked_uid] -= 1
            entity.bench[entity.bench.index(None)] = UnitInstance(unit_id=picked_uid, star=1)
            if merge_fn is not None:
                reward_delta += float(merge_fn(None) or 0.0)
        elif can_merge_now and merge_fn is not None:
            pool_remaining[picked_uid] -= 1
            reward_delta += float(merge_fn(UnitInstance(unit_id=picked_uid, star=1)) or 0.0)
        else:
            # Bench is full and cannot merge -> convert to gold refund so shared pool stays 914/914
            actual_cost = unit_map[picked_uid].cost if picked_uid in unit_map else max(1, cost_tier)
            entity.gold += actual_cost

    return reward_delta


def _grant_mirror_clones(
    entity: Any,
    count: int,
    pool_remaining: Dict[str, int],
    config: MCGGConfig,
    merge_fn: Optional[Callable[[Optional[UnitInstance]], float]] = None,
) -> float:
    """Clone the entity's highest-value carry (preferring 4G/5G heroes), with optional pool-overflow tracking."""
    if count <= 0:
        return 0.0
    unit_map = config.unit_by_id
    allow_overflow = bool(config.economy.get("allow_pool_overflow_on_clone", True))
    reward_delta = 0.0

    for _ in range(count):
        all_u = list(entity.board) + [b for b in entity.bench if b is not None]
        valid = [u for u in all_u if u.unit_id in unit_map and u.star < 3]
        if not valid:
            valid = [u for u in all_u if u.unit_id in unit_map]
        if not valid:
            entity.gold += 4
            continue
        target = max(
            valid,
            key=lambda u: (
                1 if unit_map[u.unit_id].cost >= 4 else 0,
                unit_map[u.unit_id].cost,
                u.star,
                1 if u in entity.board else 0,
            ),
        )
        uid = target.unit_id
        from_pool = pool_remaining.get(uid, 0) > 0
        if not from_pool and not allow_overflow:
            entity.gold += unit_map[uid].cost
            continue

        has_bench_space = any(b is None for b in entity.bench)
        can_merge_now = False
        if not has_bench_space:
            proxy_state = (
                entity
                if isinstance(entity, GameState)
                else GameState(
                    round_num=1,
                    hp=int(getattr(entity, "hp", 100)),
                    gold=int(getattr(entity, "gold", 0)),
                    level=int(getattr(entity, "level", 3)),
                    xp=int(getattr(entity, "xp", 0)),
                    shop=[],
                    bench=entity.bench,
                    board=entity.board,
                    pool_remaining=pool_remaining,
                )
            )
            can_merge_now = can_buy_and_merge(proxy_state, uid, config)

        if not has_bench_space and not (can_merge_now and merge_fn is not None):
            entity.gold += unit_map[uid].cost
            continue

        if from_pool:
            pool_remaining[uid] -= 1
            clone_inst = UnitInstance(unit_id=uid, star=1, cloned_copies=0)
        else:
            clone_inst = UnitInstance(unit_id=uid, star=1, cloned_copies=1)
            if hasattr(entity, "minted_clone_copies"):
                entity.minted_clone_copies = int(entity.minted_clone_copies) + 1

        if has_bench_space:
            entity.bench[entity.bench.index(None)] = clone_inst
            if merge_fn is not None:
                reward_delta += float(merge_fn(None) or 0.0)
        elif merge_fn is not None:
            reward_delta += float(merge_fn(clone_inst) or 0.0)

    return reward_delta


def _grant_specific_star_unit(
    entity: Any,
    unit_id: str,
    star: int,
    pool_remaining: Dict[str, int],
    config: MCGGConfig,
    merge_fn: Optional[Callable[[Optional[UnitInstance]], float]] = None,
) -> float:
    """Grant a specific hero at `star` (e.g., 2★ or 3★ 1-cost augment) while preserving the 914 pool invariant.

    Draws available copies from `pool_remaining` first, tracks any contested remainder as
    `UnitInstance.cloned_copies` + `entity.minted_clone_copies`, or refunds `udef.cost * copies_needed`
    gold if the bench has no open slot.
    """
    udef = config.unit_by_id.get(unit_id)
    if udef is None:
        entity.gold += 8
        return 0.0

    target_star = max(1, min(3, int(star)))
    mc = get_merge_count_for_unit(unit_id, config)
    copies_needed = mc ** (target_star - 1)

    has_bench_space = any(b is None for b in entity.bench)
    can_merge_to_3star_full_bench = False
    if not has_bench_space and target_star == 2 and merge_fn is not None:
        owned_2star = sum(1 for u in entity.board if u.unit_id == unit_id and u.star == 2) + sum(
            1 for b in entity.bench if b is not None and b.unit_id == unit_id and b.star == 2
        )
        can_merge_to_3star_full_bench = owned_2star >= (mc - 1)

    if not has_bench_space and not can_merge_to_3star_full_bench:
        entity.gold += int(udef.cost) * copies_needed
        return 0.0

    avail = max(0, int(pool_remaining.get(unit_id, 0)))
    from_pool = min(copies_needed, avail)
    pool_remaining[unit_id] = avail - from_pool
    overflow = copies_needed - from_pool

    new_inst = UnitInstance(unit_id=unit_id, star=target_star, cloned_copies=overflow)
    if overflow > 0 and hasattr(entity, "minted_clone_copies"):
        entity.minted_clone_copies = int(getattr(entity, "minted_clone_copies", 0)) + overflow

    if has_bench_space:
        entity.bench[entity.bench.index(None)] = new_inst
        if merge_fn is not None:
            return float(merge_fn(None) or 0.0)
        return 0.0
    if merge_fn is not None:
        return float(merge_fn(new_inst) or 0.0)
    return 0.0


def _grant_specific_synergy_crystal(
    entity: Any,
    synergy_id: str,
    config: MCGGConfig,
    grant_crystals_fn: Callable[[int], None],
) -> None:
    """Attach a named Synergy Magic Crystal directly onto the best eligible board unit.

    Falls back to a universal Choice Magic Crystal (`grant_crystals_fn(1)`) if no board unit can
    accept the synergy (e.g. empty board), preserving `obs_n == 1759` and `action_n == 65`.
    """
    sid = str(synergy_id or "").strip()
    if not sid or sid not in config.synergy_by_id:
        grant_crystals_fn(1)
        return

    unit_map = config.unit_by_id
    board: List[UnitInstance] = list(getattr(entity, "board", []) or [])
    if not board:
        grant_crystals_fn(1)
        return

    def _has_synergy(u: UnitInstance) -> bool:
        udef = unit_map.get(u.unit_id)
        if udef is not None and sid in udef.synergies:
            return True
        return sid in (u.bonus_synergies or [])

    def _unit_rank(u: UnitInstance) -> tuple:
        udef = unit_map.get(u.unit_id)
        cost = udef.cost if udef is not None else 1
        return (u.star, cost, len(u.items))

    # Tier 1: board unit with no bonus_synergies yet and not already holding `sid`
    tier1 = [u for u in board if len(u.bonus_synergies) == 0 and not _has_synergy(u)]
    if tier1:
        target = max(tier1, key=_unit_rank)
        target.bonus_synergies.append(sid)
        return

    # Tier 2: any board unit not already holding `sid` with < 2 bonus_synergies
    tier2 = [u for u in board if len(u.bonus_synergies) < 2 and not _has_synergy(u)]
    if tier2:
        target = max(tier2, key=_unit_rank)
        target.bonus_synergies.append(sid)
        return

    # Fallback: all units already carry this synergy or are crystal-capped
    grant_crystals_fn(1)


def score_card_offer(
    card_id: str,
    entity: Any,
    config: MCGGConfig,
    preferred_synergies: Optional[Sequence[str]] = None,
) -> float:
    """Config-driven Go Go Card offer evaluator shared by BC Teacher (`MetaHybrid`) and lobby bots.

    Evaluates the actual `card_catalog` entry against the entity's current board, bench, active
    synergies, HP, and optional `preferred_synergies` (for `MetaCompBot`).
    """
    catalog = get_card_catalog(config)
    legacy = config.raw.get("card_legacy_aliases", {})
    archetypes = config.raw.get("card_effect_archetypes", {})
    eff = catalog.get(card_id)
    if eff is None and isinstance(legacy, dict):
        eff = legacy.get(card_id)
    if eff is None:
        eff = archetypes.get(card_id, {})
    if not isinstance(eff, dict) or not eff:
        return 0.0

    unit_map = config.unit_by_id
    board: List[UnitInstance] = list(getattr(entity, "board", []) or [])
    bench: List[Optional[UnitInstance]] = list(getattr(entity, "bench", []) or [])
    hp = int(getattr(entity, "hp", 100))
    match_bonus = getattr(entity, "match_bonus_synergies", None)
    active_syns = compute_active_synergies(board, config, match_bonus)
    pref_syn_set = set(preferred_synergies or [])

    def _synergy_match_weight(sid: str) -> float:
        w = 0.0
        for u in board:
            udef = unit_map.get(u.unit_id)
            syns = set(udef.synergies) if udef is not None else set()
            syns.update(u.bonus_synergies or [])
            if sid in syns:
                w += 1.0
        for b in bench:
            if b is None:
                continue
            udef = unit_map.get(b.unit_id)
            syns = set(udef.synergies) if udef is not None else set()
            syns.update(b.bonus_synergies or [])
            if sid in syns:
                w += 0.5
        return w

    score = 0.0

    # 1. Capacity & 3★ Hero Augments & Mirror Devices
    extra_cap = int(eff.get("extra_capacity", 0))
    if extra_cap > 0:
        score += 26.0 * extra_cap

    spec_uid = str(eff.get("grant_specific_unit_id", "") or "").strip()
    if spec_uid:
        spec_star = int(eff.get("grant_specific_unit_star", 3))
        udef = unit_map.get(spec_uid)
        syn_fit = 0.0
        if udef is not None:
            for sid in udef.synergies:
                if active_syns.get(sid, 0) > 0 or sid in pref_syn_set:
                    syn_fit += 2.5
        if spec_star >= 3:
            score += 24.0 + syn_fit
        elif spec_star == 2:
            score += 13.0 + syn_fit
        else:
            score += 6.0 + syn_fit

    mirror_cnt = int(eff.get("mirror_clone_count", 0))
    if mirror_cnt > 0:
        has_high_carry = any(
            (u.unit_id in unit_map and unit_map[u.unit_id].cost >= 4) or u.star >= 2 for u in board
        )
        score += (17.0 if has_high_carry else 13.5) * mirror_cnt

    # 2. Synergy-specific Magic Crystal (Badge / Blessing)
    spec_syn = str(eff.get("grant_specific_crystal_synergy", "") or "").strip()
    if spec_syn:
        mw = _synergy_match_weight(spec_syn)
        in_pref = spec_syn in pref_syn_set
        cur_cnt = int(active_syns.get(spec_syn, 0))
        sdef = config.synergy_by_id.get(spec_syn)
        crosses_tier = bool(
            sdef is not None and any(cur_cnt < t <= cur_cnt + 1 for t in sdef.thresholds)
        )
        if mw <= 0.0 and not in_pref:
            # Off-synergy crystal is weak unless bundled with items/gold
            score -= 2.5
        else:
            score += 8.5 + 3.2 * min(5.0, mw) + (6.5 if crosses_tier else 0.0) + (4.5 if in_pref else 0.0)

    # 3. Synergy-scoped combat buff (`synergy_modifier`)
    syn_mod = eff.get("synergy_modifier")
    if isinstance(syn_mod, dict) and syn_mod.get("synergy_id"):
        sid = str(syn_mod["synergy_id"])
        mw = _synergy_match_weight(sid)
        in_pref = sid in pref_syn_set
        raw_power = (
            float(syn_mod.get("atk_pct", 0.0)) * 80.0
            + float(syn_mod.get("hp_pct", 0.0)) * 65.0
            + float(syn_mod.get("aspd_pct", 0.0)) * 65.0
            + float(syn_mod.get("shield_pct", 0.0)) * 55.0
            + float(syn_mod.get("lifesteal_pct", 0.0)) * 55.0
        )
        if mw <= 0.0 and not in_pref:
            # Strongly penalize dead off-synergy cards so BC teacher avoids them
            score -= 6.0
        else:
            eff_scale = 0.55 + 0.30 * min(6.0, mw) + (0.25 if in_pref else 0.0)
            score += raw_power * eff_scale

    # 4. Economy, EXP, Items, Crystals, Rerolls, Shield & Heal
    gold_gain = int(eff.get("gold_gain", 0))
    if gold_gain > 0:
        score += 0.78 * gold_gain

    rand_gold = eff.get("random_gold_choices")
    if isinstance(rand_gold, list) and rand_gold:
        avg_rg = sum(float(x) for x in rand_gold) / len(rand_gold)
        score += 0.78 * avg_rg

    gpr = int(eff.get("gold_per_round_bonus", 0))
    if gpr > 0:
        score += 6.5 * gpr

    tpr = int(eff.get("temp_gold_per_round", 0))
    trnd = int(eff.get("temp_gold_rounds", 0))
    if tpr > 0 and trnd > 0:
        score += 0.70 * tpr * trnd

    int_b = int(eff.get("max_interest_bonus", 0))
    if int_b > 0:
        score += 5.5 * int_b

    exp_gain = int(eff.get("exp_gain", 0))
    if exp_gain > 0:
        score += 0.85 * exp_gain

    free_items = int(eff.get("free_items", 0))
    if free_items > 0:
        score += 8.5 * free_items

    free_crystals = int(eff.get("free_crystals", 0))
    if free_crystals > 0:
        score += 13.0 * free_crystals

    f_rerolls = int(eff.get("instant_free_rerolls", 0))
    if f_rerolls > 0:
        score += 1.25 * f_rerolls

    pr_rerolls = int(eff.get("free_rerolls_per_round", 0))
    if pr_rerolls > 0:
        score += 5.2 * pr_rerolls

    r_disc = int(eff.get("reroll_cost_discount", 0))
    if r_disc > 0:
        score += 8.5 * r_disc

    sh_gain = int(eff.get("commander_shield_gain", 0))
    if sh_gain > 0:
        score += (0.60 if hp <= 45 else 0.38) * sh_gain

    c_heal = int(eff.get("commander_heal", 0))
    if c_heal > 0:
        score += (0.85 if hp <= 55 else 0.50) * c_heal

    fh_cnt = int(eff.get("free_heroes_count", 0))
    if fh_cnt > 0:
        fh_tier = int(eff.get("free_heroes_cost_tier", 2))
        fh_star = int(eff.get("free_heroes_star", 1))
        if fh_star >= 3:
            score += fh_cnt * (18.0 + 4.5 * fh_tier)
        elif fh_star == 2:
            score += fh_cnt * (10.5 + 3.8 * fh_tier)
        else:
            score += fh_cnt * (1.8 + 1.45 * fh_tier)

    # 5. Team-wide combat buffs (handles negative tradeoff modifiers like Forbidden Power cleanly)
    score += float(eff.get("team_atk_bonus_pct", eff.get("team_atk_pct", 0.0))) * 88.0
    score += float(eff.get("team_hp_bonus_pct", eff.get("team_hp_pct", 0.0))) * 68.0
    score += float(eff.get("team_aspd_bonus_pct", eff.get("team_aspd_pct", 0.0))) * 68.0
    score += float(eff.get("team_shield_bonus_pct", eff.get("team_shield_pct", 0.0))) * 58.0
    score += float(eff.get("team_lifesteal_bonus_pct", eff.get("team_lifesteal_pct", 0.0))) * 58.0

    return round(score, 4)


def apply_card_effect(
    entity: Any,
    card_id: str,
    rarity: str,
    config: MCGGConfig,
    rng: random.Random,
    pool_remaining: Dict[str, int],
    apply_xp_fn: Callable[[int], None],
    grant_items_fn: Callable[[int], None],
    grant_crystals_fn: Callable[[int], None],
    merge_fn: Optional[Callable[[Optional[UnitInstance]], float]] = None,
) -> float:
    """Apply a Go Go Card (from `card_catalog`, `card_legacy_aliases`, or `card_effect_archetypes`).

    Returns any merge reward delta produced when card-granted heroes trigger merges.
    """
    catalog = get_card_catalog(config)
    legacy = config.raw.get("card_legacy_aliases", {})
    archetypes = config.raw.get("card_effect_archetypes", {})
    if card_id in catalog:
        eff = catalog[card_id]
        r_mult = 1.0  # Catalog entries carry explicit rarity-calibrated values
    elif isinstance(legacy, dict) and card_id in legacy:
        eff = legacy[card_id]
        r_mult = 1.0
    else:
        eff = archetypes.get(card_id, {})
        rar_mults = config.board.get("gogo_card_rounds", {}).get("rarity_multipliers", {})
        r_mult = float(rar_mults.get(rarity, 1.0))

    if hasattr(entity, "active_cards") and isinstance(entity.active_cards, list):
        entity.active_cards.append(f"{rarity}:{card_id}")

    # 1. Instant effects
    gold_gain = int(round(int(eff.get("gold_gain", 0)) * r_mult))
    if gold_gain > 0:
        entity.gold += gold_gain

    rand_gold_choices = eff.get("random_gold_choices")
    if isinstance(rand_gold_choices, list) and rand_gold_choices:
        picked_rg = int(rng.choice(rand_gold_choices))
        if picked_rg > 0:
            entity.gold += picked_rg

    exp_gain = int(round(int(eff.get("exp_gain", 0)) * r_mult))
    if exp_gain > 0:
        apply_xp_fn(exp_gain)

    extra_cap = int(eff.get("extra_capacity", 0))
    if extra_cap > 0:
        entity.bonus_capacity += extra_cap

    free_items = int(eff.get("free_items", 0))
    if free_items > 0 and config.feature_flags.use_items:
        grant_items_fn(free_items)

    free_crystals = int(eff.get("free_crystals", 0))
    if free_crystals > 0 and config.feature_flags.use_items:
        grant_crystals_fn(free_crystals)

    spec_crystal_syn = str(eff.get("grant_specific_crystal_synergy", "") or "").strip()
    if spec_crystal_syn and config.feature_flags.use_items:
        _grant_specific_synergy_crystal(
            entity=entity,
            synergy_id=spec_crystal_syn,
            config=config,
            grant_crystals_fn=grant_crystals_fn,
        )

    sh_gain = int(round(int(eff.get("commander_shield_gain", 0)) * r_mult))
    if sh_gain > 0 and hasattr(entity, "commander_shield"):
        entity.commander_shield = int(getattr(entity, "commander_shield", 0)) + sh_gain

    heal = int(round(int(eff.get("commander_heal", 0)) * r_mult))
    if heal > 0:
        max_hp = int(config.board.get("max_hp", 100))
        entity.hp = min(max_hp, int(entity.hp) + heal)

    reward_delta = 0.0
    free_heroes_count = int(eff.get("free_heroes_count", 0))
    if free_heroes_count > 0:
        cost_tier = int(eff.get("free_heroes_cost_tier", 2))
        free_heroes_star = int(eff.get("free_heroes_star", 1))
        if free_heroes_star >= 2:
            for _ in range(free_heroes_count):
                cands_s = [
                    u.id
                    for u in config.units
                    if u.shop_rollable and u.cost == cost_tier and pool_remaining.get(u.id, 0) > 0
                ]
                if not cands_s:
                    cands_s = [u.id for u in config.units if u.shop_rollable and u.cost == cost_tier]
                if cands_s:
                    picked_s = rng.choice(cands_s)
                    reward_delta += _grant_specific_star_unit(
                        entity=entity,
                        unit_id=picked_s,
                        star=free_heroes_star,
                        pool_remaining=pool_remaining,
                        config=config,
                        merge_fn=merge_fn,
                    )
        else:
            reward_delta += _grant_pool_conserved_heroes(
                entity=entity,
                count=free_heroes_count,
                cost_tier=cost_tier,
                pool_remaining=pool_remaining,
                config=config,
                rng=rng,
                merge_fn=merge_fn,
            )

    mirror_clone_count = int(eff.get("mirror_clone_count", 0))
    if mirror_clone_count > 0:
        reward_delta += _grant_mirror_clones(
            entity=entity,
            count=mirror_clone_count,
            pool_remaining=pool_remaining,
            config=config,
            merge_fn=merge_fn,
        )

    specific_uid = str(eff.get("grant_specific_unit_id", "")).strip()
    if specific_uid:
        specific_star = int(eff.get("grant_specific_unit_star", 3))
        reward_delta += _grant_specific_star_unit(
            entity=entity,
            unit_id=specific_uid,
            star=specific_star,
            pool_remaining=pool_remaining,
            config=config,
            merge_fn=merge_fn,
        )

    hero_mod = eff.get("hero_modifier")
    if isinstance(hero_mod, dict) and hero_mod.get("unit_id"):
        target_uid = str(hero_mod["unit_id"])
        mods = getattr(entity, "hero_card_modifiers", None)
        if isinstance(mods, dict):
            cur = mods.setdefault(target_uid, {})
            for mk, mv in hero_mod.items():
                if mk != "unit_id" and isinstance(mv, (int, float)):
                    cur[mk] = max(float(cur.get(mk, 0.0)), float(mv))

    syn_mod = eff.get("synergy_modifier")
    if isinstance(syn_mod, dict) and syn_mod.get("synergy_id"):
        target_sid = str(syn_mod["synergy_id"])
        smods = getattr(entity, "synergy_card_modifiers", None)
        if isinstance(smods, dict):
            cur_s = smods.setdefault(target_sid, {})
            for mk, mv in syn_mod.items():
                if mk != "synergy_id" and isinstance(mv, (int, float)):
                    cur_s[mk] = float(cur_s.get(mk, 0.0)) + float(mv)

    # 2. Persistent economy & reroll modifiers
    inst_rerolls = int(eff.get("instant_free_rerolls", 0))
    if inst_rerolls > 0:
        entity.free_rerolls_left = min(20, int(getattr(entity, "free_rerolls_left", 0)) + inst_rerolls)

    per_rnd_rerolls = int(eff.get("free_rerolls_per_round", 0))
    if per_rnd_rerolls > 0:
        entity.free_rerolls_per_round = int(getattr(entity, "free_rerolls_per_round", 0)) + per_rnd_rerolls
        # Grant immediately for the current round as well
        entity.free_rerolls_left = min(20, int(getattr(entity, "free_rerolls_left", 0)) + per_rnd_rerolls)

    reroll_disc = int(eff.get("reroll_cost_discount", 0))
    if reroll_disc > 0:
        entity.reroll_cost_discount = int(getattr(entity, "reroll_cost_discount", 0)) + reroll_disc

    int_bonus = int(eff.get("max_interest_bonus", 0))
    if int_bonus > 0:
        entity.max_interest_bonus = int(getattr(entity, "max_interest_bonus", 0)) + int_bonus

    gpr_bonus = int(eff.get("gold_per_round_bonus", 0))
    if gpr_bonus > 0:
        entity.gold_per_round_bonus = int(getattr(entity, "gold_per_round_bonus", 0)) + gpr_bonus

    temp_gpr = int(eff.get("temp_gold_per_round", 0))
    temp_rounds = int(eff.get("temp_gold_rounds", 0))
    if temp_gpr > 0 and temp_rounds > 0:
        entity.temp_gold_per_round = int(getattr(entity, "temp_gold_per_round", 0)) + temp_gpr
        entity.temp_gold_rounds_left = max(int(getattr(entity, "temp_gold_rounds_left", 0)), temp_rounds)

    # 3. Persistent team combat modifiers
    atk_bonus = float(eff.get("team_atk_bonus_pct", eff.get("team_atk_pct", 0.0))) * r_mult
    hp_bonus = float(eff.get("team_hp_bonus_pct", eff.get("team_hp_pct", 0.0))) * r_mult
    aspd_bonus = float(eff.get("team_aspd_bonus_pct", eff.get("team_aspd_pct", 0.0))) * r_mult
    ls_bonus = float(eff.get("team_lifesteal_bonus_pct", eff.get("team_lifesteal_pct", 0.0))) * r_mult
    sh_bonus = float(eff.get("team_shield_bonus_pct", eff.get("team_shield_pct", 0.0))) * r_mult

    if atk_bonus != 0.0:
        entity.team_atk_bonus_pct = float(getattr(entity, "team_atk_bonus_pct", 0.0)) + atk_bonus
    if hp_bonus != 0.0:
        entity.team_hp_bonus_pct = float(getattr(entity, "team_hp_bonus_pct", 0.0)) + hp_bonus
    if aspd_bonus != 0.0:
        entity.team_aspd_bonus_pct = float(getattr(entity, "team_aspd_bonus_pct", 0.0)) + aspd_bonus
    if ls_bonus != 0.0:
        entity.team_lifesteal_bonus_pct = float(getattr(entity, "team_lifesteal_bonus_pct", 0.0)) + ls_bonus
    if sh_bonus != 0.0:
        entity.team_shield_bonus_pct = float(getattr(entity, "team_shield_bonus_pct", 0.0)) + sh_bonus

    return reward_delta
