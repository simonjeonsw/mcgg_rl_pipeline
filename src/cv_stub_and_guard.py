"""Non-invasive CV observation parser and advisory-only safety guard (v2).

Strict boundaries:
- Advisory-only output: never emits automated mouse/keyboard input.
- Never reads process memory, injects DLLs, or hooks game binaries.
- Accepts only passive screen-CV / OCR / manual observation snapshots
  and validates them against MCGGConfig.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from src.config_loader import MCGGConfig
from src.state_schema import GameState, UnitInstance, compute_active_synergies


@dataclass(frozen=True)
class SafetyPolicy:
    allow_process_memory_read: bool = False
    allow_input_automation: bool = False
    advisory_only: bool = True


DEFAULT_SAFETY_POLICY = SafetyPolicy()


def assert_advisory_only(policy: SafetyPolicy = DEFAULT_SAFETY_POLICY) -> None:
    """Enforce read-only, advisory-only runtime boundaries."""
    if policy.allow_process_memory_read:
        raise PermissionError("Process memory reading is strictly prohibited.")
    if policy.allow_input_automation:
        raise PermissionError("Input automation is strictly prohibited.")
    if not policy.advisory_only:
        raise PermissionError("Runner must operate in advisory-only mode.")


def parse_cv_observation_stub(
    raw_obs: Dict[str, Any],
    config: MCGGConfig,
    policy: SafetyPolicy = DEFAULT_SAFETY_POLICY,
) -> GameState:
    """Convert a screen-CV / OCR / manual JSON snapshot into a validated v2 GameState."""
    assert_advisory_only(policy)

    shop_slots = int(config.economy["shop_slots"])
    bench_size = int(config.board["bench_size"])
    valid_ids = config.unit_by_id

    raw_shop = list(raw_obs.get("shop", []))[:shop_slots]
    shop: List[Optional[str]] = []
    for i in range(shop_slots):
        uid = raw_shop[i] if i < len(raw_shop) else None
        shop.append(str(uid) if uid is not None and str(uid) in valid_ids else None)

    raw_bench = list(raw_obs.get("bench", []))[:bench_size]
    bench: List[Optional[UnitInstance]] = [None] * bench_size
    for j, entry in enumerate(raw_bench):
        if isinstance(entry, dict) and str(entry.get("unit_id")) in valid_ids:
            bench[j] = UnitInstance(
                unit_id=str(entry["unit_id"]),
                star=max(1, min(3, int(entry.get("star", 1)))),
                items=[str(x) for x in entry.get("items", [])],
                bonus_synergies=[str(x) for x in entry.get("bonus_synergies", [])],
            )

    board: List[UnitInstance] = []
    for entry in raw_obs.get("board", []):
        if isinstance(entry, dict) and str(entry.get("unit_id")) in valid_ids:
            board.append(
                UnitInstance(
                    unit_id=str(entry["unit_id"]),
                    star=max(1, min(3, int(entry.get("star", 1)))),
                    row=int(entry.get("row", -1)),
                    col=int(entry.get("col", -1)),
                    items=[str(x) for x in entry.get("items", [])],
                    bonus_synergies=[str(x) for x in entry.get("bonus_synergies", [])],
                )
            )

    pool_remaining: Dict[str, int] = {
        u.id: int(config.pool_sizes_by_cost.get(u.cost, 10)) for u in config.units
    }
    raw_pool = raw_obs.get("pool_remaining")
    if isinstance(raw_pool, dict):
        for uid, cnt in raw_pool.items():
            if uid in pool_remaining and isinstance(cnt, (int, float)):
                max_p = int(config.pool_sizes_by_cost.get(valid_ids[uid].cost, 10))
                pool_remaining[uid] = max(0, min(max_p, int(cnt)))

    valid_card_keys = set(config.raw.get("card_effect_archetypes", {}).keys())
    card_offers = [
        str(c) for c in raw_obs.get("card_offers", []) if str(c) in valid_card_keys
    ][:2]

    state = GameState(
        round_num=max(1, int(raw_obs.get("round_num", 1))),
        hp=max(0, int(raw_obs.get("hp", config.board["starting_hp"]))),
        gold=max(0, int(raw_obs.get("gold", config.economy["starting_gold"]))),
        level=max(1, min(int(config.economy["max_level"]), int(raw_obs.get("level", config.economy.get("starting_level", 3))))),
        xp=max(0, int(raw_obs.get("xp", 0))),
        shop=shop,
        bench=bench,
        board=board,
        pool_remaining=pool_remaining,
        item_bag=[str(x) for x in raw_obs.get("item_bag", [])][: int(config.board.get("item_bag_size", 6))],
        crystal_bag=max(0, int(raw_obs.get("crystal_bag", 0))),
        active_cards=[str(x) for x in raw_obs.get("active_cards", [])],
        card_phase_active=bool(raw_obs.get("card_phase_active", False)),
        card_offers=card_offers,
        card_rerolls_left=max(0, min(2, int(raw_obs.get("card_rerolls_left", 0)))),
        bonus_capacity=max(0, int(raw_obs.get("bonus_capacity", 0))),
        team_atk_bonus_pct=max(0.0, float(raw_obs.get("team_atk_bonus_pct", 0.0))),
        team_hp_bonus_pct=max(0.0, float(raw_obs.get("team_hp_bonus_pct", 0.0))),
        commander_id=str(raw_obs.get("commander_id", "")),
        commander_shield=max(0, int(raw_obs.get("commander_shield", 0))),
        commander_skill_charges=max(0, int(raw_obs.get("commander_skill_charges", 0))),
        free_shop_buys_left=max(0, int(raw_obs.get("free_shop_buys_left", 0))),
        commander_special_progress=max(0.0, min(1.0, float(raw_obs.get("commander_special_progress", 0.0)))),
        alive_bots_count=max(0, min(7, int(raw_obs.get("alive_bots_count", 7)))),
        next_opponent_id=str(raw_obs.get("next_opponent_id", "")),
        lobby_assassin_threat_ratio=max(0.0, min(1.0, float(raw_obs.get("lobby_assassin_threat_ratio", 0.0)))),
        next_opp_assassin_count=int(raw_obs.get("next_opp_assassin_count", -1)),
        next_opp_avg_star=float(raw_obs.get("next_opp_avg_star", -1.0)),
        next_opp_board_size=int(raw_obs.get("next_opp_board_size", -1)),
        wins=max(0, int(raw_obs.get("wins", 0))),
        losses=max(0, int(raw_obs.get("losses", 0))),
        win_streak=max(0, int(raw_obs.get("win_streak", 0))),
        loss_streak=max(0, int(raw_obs.get("loss_streak", 0))),
        done=bool(raw_obs.get("done", False)),
    )
    state.active_synergies = compute_active_synergies(state.board, config, state.match_bonus_synergies)
    return state
