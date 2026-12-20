"""8-player shared pool lobby bots (Self-Play parity + mixed smart-reroll/economy lobby) & Go Go Box manager."""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

from src.card_engine import (
    apply_card_effect,
    consume_reroll_payment,
    get_effective_max_interest,
    get_effective_reroll_cost,
    on_card_round_start,
    resolve_card_obs_archetype,
    roll_card_offers,
    score_card_offer,
)
from src.combat_sim import _round_base_damage, resolve_spatial_combat_detailed
from src.commander_engine import (
    apply_commander_hp_damage,
    build_commander_combat_cfg,
    compute_commander_round_end_bonuses,
    execute_commander_active_skill,
    init_commander_runtime,
    on_commander_level_up,
    on_commander_merge_2star,
    on_commander_post_combat,
    on_commander_round_start,
)
from src.config_loader import MCGGConfig, get_fast_bot_combat, UnitDef
from src.local_infer_runner import smart_reroll_merge_action
from src.meta_comps import load_meta_comps, match_best_meta_comps, meta_comp_bot_action
from src.state_schema import (
    GameState,
    UnitInstance,
    apply_team_formation,
    can_buy_and_merge,
    can_use_commander_skill,
    compute_active_synergies,
    encode_observation,
    get_action_layout,
    get_commander_extra_synergies,
    get_merge_count_for_unit,
    legal_action_mask,
    release_unit_to_pool,
    select_optimal_item_target,
)


@dataclass
class BotPlayer:
    bot_id: str
    hp: int
    gold: int
    level: int
    xp: int = 0
    board: List[UnitInstance] = field(default_factory=list)
    bench: List[Optional[UnitInstance]] = field(default_factory=list)
    item_bag: List[str] = field(default_factory=list)
    crystal_bag: int = 0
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
    active_cards: List[str] = field(default_factory=list)
    hero_card_modifiers: Dict[str, Dict[str, float]] = field(default_factory=dict)
    synergy_card_modifiers: Dict[str, Dict[str, float]] = field(default_factory=dict)
    commander_id: str = ""
    emblem_id: str = ""
    minted_clone_copies: int = 0
    commander_shield: int = 0
    commander_skill_charges: int = 0
    commander_special_progress: float = 0.0
    commander_state: Dict[str, Any] = field(default_factory=dict)
    shop_free_slots: List[bool] = field(default_factory=list)
    free_shop_buys_left: int = 0
    formation_id: int = 0
    bot_style: str = "economy"  # "smart_reroll", "meta_comp", or "economy"
    target_comp_id: str = ""
    win_streak: int = 0
    loss_streak: int = 0
    spirit_sand: int = 0
    echo_energy: int = 0
    echo_milestones_claimed: List[int] = field(default_factory=list)
    spectre_tiers_claimed: List[int] = field(default_factory=list)
    dawnbringer_tiers_claimed: List[int] = field(default_factory=list)
    alive: bool = True


class LobbyManager:
    """Manages 7 mixed competitive (or full Self-Play policy) bots sharing `pool_remaining`."""

    def __init__(
        self,
        config: MCGGConfig,
        rng: random.Random,
        bot_policy_fn: Optional[Callable[[List[float], List[int]], int]] = None,
        self_play_bot_ratio: float = 0.5,
        bot_policy_batch_fn: Optional[Callable[[List[List[float]], List[List[int]]], List[int]]] = None,
    ) -> None:
        self.config = config
        self.rng = rng
        self.unit_map: Dict[str, UnitDef] = config.unit_by_id
        self.bots: List[BotPlayer] = []
        self.bot_policy_fn = bot_policy_fn
        self.bot_policy_batch_fn = bot_policy_batch_fn
        self.self_play_bot_ratio = max(0.0, min(1.0, float(self_play_bot_ratio)))
        self.match_bonus_synergies: Dict[str, List[str]] = {}
        self._item_ids: List[str] = [str(it["id"]) for it in config.raw.get("item_archetypes", [])]
        self._item_archetypes: Dict[str, Dict[str, Any]] = {
            str(it["id"]): it for it in config.raw.get("item_archetypes", [])
        }
        for ex_it in config.raw.get("exclusive_items", []):
            self._item_archetypes[str(ex_it["id"])] = ex_it
        self._battle_spells_by_elem: Dict[str, List[str]] = {}
        for ex_it in config.raw.get("exclusive_items", []):
            if ex_it.get("special_tag") == "battle_spell":
                self._battle_spells_by_elem.setdefault(str(ex_it.get("element", "fire")), []).append(str(ex_it["id"]))
        self._match_element: str = "fire"
        self._crystal_excluded: set[str] = set(
            str(s) for s in config.board.get("crystal_excluded_synergies", ["mistbender", "shadeweaver", "frostrider", "scavenger", "phasewarper"])
        )
        self._raw_units_by_id: Dict[str, Dict[str, Any]] = {
            str(u["id"]): u for u in config.raw.get("units", [])
        }
        self._commander_map: Dict[str, Dict[str, Any]] = {
            str(c["id"]): c for c in config.raw.get("commander_archetypes", [])
        }
        emblem_list = config.raw.get("emblem_archetypes") or config.raw.get("commander_emblems", [])
        self._emblem_map: Dict[str, Dict[str, Any]] = {
            str(e["id"]): e for e in emblem_list if isinstance(e, dict) and e.get("id")
        }
        self._creep_rounds_by_index: Dict[int, Dict[str, Any]] = {
            int(v["round_index"]): v
            for v in config.board.get("creep_rounds", {}).values()
            if isinstance(v, dict) and "round_index" in v
        }
        self._creep_round_indices: set[int] = set(self._creep_rounds_by_index.keys())
        self._box_round_indices: set[int] = {
            int(v["round_index"])
            for v in config.board.get("gogo_box_rounds", {}).get("stages", {}).values()
            if isinstance(v, dict) and "round_index" in v
        }
        self._crystal_grant_rounds: set[int] = {
            int(x) for x in config.board.get("choice_crystal_grant_rounds", [5, 12, 19])
        }
        self._card_round_indices: set[int] = {
            int(r["round_index"])
            for r in config.board.get("gogo_card_rounds", {}).get("rounds", [])
            if isinstance(r, dict) and "round_index" in r
        }
        self._card_round_rarities: Dict[int, str] = {}
        self._card_effects: Dict[str, Dict[str, Any]] = dict(
            config.raw.get("card_effect_archetypes", {})
        )
        self._meta_comps: List[Dict[str, Any]] = load_meta_comps(config)
        self._meta_comp_by_id: Dict[str, Dict[str, Any]] = {str(c["id"]): c for c in self._meta_comps}

    def _merge_count(self, uid: str) -> int:
        return get_merge_count_for_unit(uid, self.config)

    def get_bot_combat_buffs(self, bot: BotPlayer, round_num: int) -> Tuple[float, float, float]:
        """Return (hp_buff, atk_buff, aspd_buff) combining bot Go Go Cards & Commander hooks."""
        cmd_def = self._commander_map.get(bot.commander_id, {}) if self.config.feature_flags.use_commanders else {}
        hp_buff = bot.team_hp_bonus_pct + float(cmd_def.get("hp_bonus_pct", 0.0))
        atk_buff = bot.team_atk_bonus_pct + float(cmd_def.get("atk_bonus_pct", 0.0))
        aspd_buff = bot.team_aspd_bonus_pct + float(cmd_def.get("aspd_per_round", 0.0)) * round_num
        return hp_buff, atk_buff, aspd_buff

    def get_bot_emblem_cfg(self, bot: BotPlayer) -> Optional[Dict[str, Any]]:
        """Return the bot's pre-match Commander Emblem config dict if emblems are enabled."""
        if not self.config.feature_flags.use_emblems or not bot.emblem_id:
            return None
        cfg = self._emblem_map.get(bot.emblem_id)
        return dict(cfg) if cfg is not None else None

    def init_lobby(
        self,
        pool_remaining: Dict[str, int],
        match_bonus_synergies: Optional[Dict[str, List[str]]] = None,
        card_round_rarities: Optional[Dict[int, str]] = None,
        match_element: str = "fire",
    ) -> None:
        """Spawn 7 bots with commanders, valid (row, col) coords, mixed styles, and shared match bonuses."""
        self.match_bonus_synergies = dict(match_bonus_synergies or {})
        self._card_round_rarities = dict(card_round_rarities or {})
        self._match_element = str(match_element or "fire")
        bot_cfg = self.config.raw.get("lobby_bots", {})
        num_bots = int(bot_cfg.get("num_bots", 7))
        start_hp = int(bot_cfg.get("starting_hp", self.config.board["starting_hp"]))
        start_lvl = int(self.config.economy.get("starting_level", 3))
        thresholds = {int(k): int(v) for k, v in self.config.economy["level_xp_thresholds"].items()}
        start_xp = thresholds.get(start_lvl, 0)
        base_start_gold = int(self.config.economy.get("starting_gold", 2))
        bench_size = int(self.config.board["bench_size"])
        start_spec = self.config.economy.get("starting_units", {})
        smart_ratio = max(0.0, min(1.0, float(bot_cfg.get("smart_bot_ratio", 0.4))))
        num_smart = int(round(num_bots * smart_ratio))
        meta_ratio = 0.0 if smart_ratio >= 0.999 else max(0.0, min(1.0, float(bot_cfg.get("meta_comp_bot_ratio", 0.0))))
        num_meta = min(max(0, num_bots - num_smart), int(round(num_bots * meta_ratio))) if self._meta_comps else 0
        cmd_keys = list(self._commander_map.keys())

        styles = (
            ["smart_reroll"] * num_smart
            + ["meta_comp"] * num_meta
            + ["economy"] * max(0, num_bots - num_smart - num_meta)
        )
        self.rng.shuffle(styles)
        comp_pool_ids = [str(c["id"]) for c in self._meta_comps]
        self.rng.shuffle(comp_pool_ids)
        meta_comp_cursor = 0

        self.bots = []
        for b_idx in range(num_bots):
            board: List[UnitInstance] = []
            for key, count in start_spec.items():
                if not key.endswith("_cost_count"):
                    continue
                cost_val = int(key.split("_")[0])
                cands = [
                    u.id
                    for u in self.config.units
                    if u.shop_rollable and u.cost == cost_val and pool_remaining.get(u.id, 0) > 0
                ]
                for _ in range(int(count)):
                    cands = [u for u in cands if pool_remaining.get(u, 0) > 0]
                    if not cands or len(board) >= start_lvl:
                        break
                    picked = self.rng.choice(cands)
                    pool_remaining[picked] -= 1
                    board.append(UnitInstance(unit_id=picked, star=1))

            apply_team_formation(board, 0, self.config)

            cmd_id = ""
            start_gold = base_start_gold
            if self.config.feature_flags.use_commanders and cmd_keys:
                cmd_id = self.rng.choice(cmd_keys)
                start_gold += int(self._commander_map[cmd_id].get("starting_gold_bonus", 0))

            emblem_id = ""
            if self.config.feature_flags.use_emblems and self._emblem_map:
                emblem_id = self.rng.choice(list(self._emblem_map.keys()))

            style_now = styles[b_idx] if b_idx < len(styles) else "economy"
            assigned_comp = ""
            if style_now == "meta_comp" and comp_pool_ids:
                assigned_comp = comp_pool_ids[meta_comp_cursor % len(comp_pool_ids)]
                meta_comp_cursor += 1

            new_bot = BotPlayer(
                bot_id=f"bot_{b_idx + 1}",
                hp=start_hp,
                gold=start_gold,
                level=start_lvl,
                xp=start_xp,
                board=board,
                bench=[None] * bench_size,
                commander_id=cmd_id,
                emblem_id=emblem_id,
                shop_free_slots=[False] * int(self.config.economy["shop_slots"]),
                formation_id=0,
                bot_style=style_now,
                target_comp_id=assigned_comp,
            )
            if self.config.feature_flags.use_commanders and cmd_id:
                use_bag = (self.bot_policy_fn is not None or self.bot_policy_batch_fn is not None) or (new_bot.bot_style in ("smart_reroll", "meta_comp"))
                init_commander_runtime(
                    self._commander_map.get(cmd_id, {}),
                    new_bot,
                    self.config,
                    lambda n, b=new_bot, ub=use_bag: self._grant_bot_items(b, n, use_bag=ub),
                )
            self.bots.append(new_bot)

    def total_units_held_copies(self) -> int:
        """Return total 1-star-equivalent unit copies held by all alive bots (board + bench + Alice stacks)."""
        total = 0
        for bot in self.bots:
            if not bot.alive:
                continue
            for inst in bot.board:
                mc = self._merge_count(inst.unit_id)
                total += (mc ** (inst.star - 1)) + inst.alice_stacks
            for inst in bot.bench:
                if inst is not None:
                    mc = self._merge_count(inst.unit_id)
                    total += (mc ** (inst.star - 1)) + inst.alice_stacks
        return total

    def total_minted_clone_copies(self) -> int:
        """Return total pool-overflow clone copies currently held by all alive bots."""
        return sum(int(bot.minted_clone_copies) for bot in self.bots if bot.alive)

    def _try_merge_bot(
        self,
        bot: BotPlayer,
        extra_unit: Optional[UnitInstance] = None,
        pool_remaining: Optional[Dict[str, int]] = None,
    ) -> float:
        max_items = int(self.config.board.get("max_items_per_unit", 3))
        pending_extra = extra_unit
        merged = True
        while merged:
            merged = False
            by_key: Dict[Tuple[str, int], List[Tuple[str, int]]] = {}
            for idx, inst in enumerate(bot.board):
                if inst.star < 3:
                    by_key.setdefault((inst.unit_id, inst.star), []).append(("board", idx))
            for idx, inst in enumerate(bot.bench):
                if inst is not None and inst.star < 3:
                    by_key.setdefault((inst.unit_id, inst.star), []).append(("bench", idx))
            if pending_extra is not None and pending_extra.star < 3:
                by_key.setdefault((pending_extra.unit_id, pending_extra.star), []).append(("extra", 0))

            for (uid, star), locs in by_key.items():
                mc = self._merge_count(uid)
                if len(locs) >= mc:
                    extra_locs = [loc for loc in locs if loc[0] == "extra"]
                    non_extra = [loc for loc in locs if loc[0] != "extra"]
                    if not non_extra:
                        continue
                    keep_loc = non_extra[0]
                    consume_locs = (extra_locs + non_extra[1 : mc - len(extra_locs)])[: mc - 1]
                    keep_unit = bot.board[keep_loc[1]] if keep_loc[0] == "board" else bot.bench[keep_loc[1]]
                    if keep_unit is None:
                        continue
                    keep_unit.star += 1
                    if star == 1 and self.config.feature_flags.use_commanders:
                        cmd_def = self._commander_map.get(bot.commander_id, {})
                        bot.gold += int(cmd_def.get("mirror_gold_bonus", 0))
                        on_commander_merge_2star(cmd_def, bot)

                    for loc_type, idx in consume_locs:
                        if loc_type == "board":
                            consumed = bot.board[idx]
                        elif loc_type == "bench":
                            consumed = bot.bench[idx]
                        else:
                            consumed = pending_extra
                            pending_extra = None
                        if consumed is not None:
                            for it in consumed.items:
                                if len(keep_unit.items) < max_items:
                                    keep_unit.items.append(it)
                            for syn in consumed.bonus_synergies:
                                if syn not in keep_unit.bonus_synergies:
                                    keep_unit.bonus_synergies.append(syn)
                            keep_unit.enhanced_items = min(
                                len(keep_unit.items), keep_unit.enhanced_items + consumed.enhanced_items
                            )
                            keep_unit.alice_stacks += consumed.alice_stacks
                            max_ling_st = (
                                int(self._commander_map.get(bot.commander_id, {}).get("max_win_stacks", 11))
                                if self.config.feature_flags.use_commanders
                                else 11
                            )
                            keep_unit.ling_duel_stacks = min(
                                max_ling_st, keep_unit.ling_duel_stacks + consumed.ling_duel_stacks
                            )
                            keep_unit.cloned_copies += consumed.cloned_copies
                            keep_unit.shadow_empowered = keep_unit.shadow_empowered or consumed.shadow_empowered
                            if keep_unit.blessed_synergy is None and consumed.blessed_synergy is not None:
                                keep_unit.blessed_synergy = consumed.blessed_synergy

                    board_rm = sorted([idx for lt, idx in consume_locs if lt == "board"], reverse=True)
                    for b_idx in board_rm:
                        bot.board.pop(b_idx)
                    for lt, idx in consume_locs:
                        if lt == "bench":
                            bot.bench[idx] = None

                    # SPECTRE synergy parity for bots: first-time 2-star SPECTRE hero unlocks higher-cost SPECTRE / Alpha
                    if star == 1 and pool_remaining is not None and self.config.feature_flags.use_synergies:
                        udef = self.unit_map.get(uid)
                        if udef and "spectre" in udef.synergies and any(b is None for b in bot.bench):
                            syn_cnt = compute_active_synergies(
                                bot.board, self.config, self.match_bonus_synergies
                            ).get("spectre", 0)
                            if syn_cnt >= 6 and 6 not in bot.spectre_tiers_claimed and udef.cost == 5:
                                bot.spectre_tiers_claimed.append(6)
                                if pool_remaining.get("alpha", 0) > 0:
                                    pool_remaining["alpha"] -= 1
                                    bot.bench[bot.bench.index(None)] = UnitInstance(unit_id="alpha", star=1)
                            elif syn_cnt >= 4 and 4 not in bot.spectre_tiers_claimed and udef.cost in (3, 4):
                                bot.spectre_tiers_claimed.append(4)
                                cands = [
                                    u.id for u in self.config.units
                                    if "spectre" in u.synergies and u.cost in (4, 5) and pool_remaining.get(u.id, 0) > 0
                                ]
                                if cands:
                                    picked = self.rng.choice(cands)
                                    pool_remaining[picked] -= 1
                                    bot.bench[bot.bench.index(None)] = UnitInstance(unit_id=picked, star=1)
                            elif syn_cnt >= 2 and 2 not in bot.spectre_tiers_claimed and udef.cost in (1, 2):
                                bot.spectre_tiers_claimed.append(2)
                                cands = [
                                    u.id for u in self.config.units
                                    if "spectre" in u.synergies and u.cost in (2, 3) and pool_remaining.get(u.id, 0) > 0
                                ]
                                if cands:
                                    picked = self.rng.choice(cands)
                                    pool_remaining[picked] -= 1
                                    bot.bench[bot.bench.index(None)] = UnitInstance(unit_id=picked, star=1)

                    merged = True
                    break
        if pending_extra is not None and pool_remaining is not None:
            if any(b is None for b in bot.bench):
                bot.bench[bot.bench.index(None)] = pending_extra
            else:
                release_unit_to_pool(pending_extra, bot, pool_remaining, self.config)
        return 0.0

    def _release_bot_units_to_pool(self, bot: BotPlayer, pool_remaining: Dict[str, int]) -> None:
        for inst in bot.board:
            release_unit_to_pool(inst, bot, pool_remaining, self.config)
        bot.board.clear()
        for idx, inst in enumerate(bot.bench):
            if inst is not None:
                release_unit_to_pool(inst, bot, pool_remaining, self.config)
                bot.bench[idx] = None
        bot.minted_clone_copies = 0

    def damage_bot(self, bot: BotPlayer, damage: int, pool_remaining: Dict[str, int]) -> bool:
        """Deal damage to a real bot (with Franco shield & Nana death-defy); return True if eliminated."""
        if not bot.alive or damage <= 0:
            return False
        cmd_def = self._commander_map.get(bot.commander_id, {}) if self.config.feature_flags.use_commanders else {}
        use_bag = (self.bot_policy_fn is not None or self.bot_policy_batch_fn is not None) or (bot.bot_style in ("smart_reroll", "meta_comp"))
        apply_commander_hp_damage(
            cmd_def,
            bot,
            int(damage),
            lambda n: self._grant_bot_items(bot, n, use_bag=use_bag),
        )
        if bot.hp <= 0:
            bot.alive = False
            self._release_bot_units_to_pool(bot, pool_remaining)
            return True
        return False

    def _roll_bot_shop(self, bot: BotPlayer, pool_remaining: Dict[str, int]) -> List[Optional[str]]:
        shop_slots = int(self.config.economy.get("shop_slots", 5))
        odds = self.config.shop_odds_by_level.get(
            bot.level, self.config.shop_odds_by_level[max(self.config.shop_odds_by_level.keys())]
        )
        costs = sorted(odds.keys())
        weights = [odds[c] for c in costs]
        owned_3star = {u.unit_id for u in bot.board if u.star >= 3} | {
            u.unit_id for u in bot.bench if u is not None and u.star >= 3
        }
        offers: List[Optional[str]] = []
        for _ in range(shop_slots):
            chosen_cost = self.rng.choices(costs, weights=weights, k=1)[0]
            cands = [
                u.id
                for u in self.config.units
                if u.shop_rollable
                and u.cost == chosen_cost
                and pool_remaining.get(u.id, 0) > 0
                and u.id not in owned_3star
            ]
            if not cands:
                cands = [
                    u.id
                    for u in self.config.units
                    if u.shop_rollable and pool_remaining.get(u.id, 0) > 0 and u.id not in owned_3star
                ]
            if not cands:
                offers.append(None)
                continue
            uid = self.rng.choices(cands, weights=[pool_remaining[u] for u in cands], k=1)[0]
            pool_remaining[uid] -= 1
            offers.append(uid)
        return offers

    def _apply_bot_xp(self, bot: BotPlayer, added_xp: int) -> None:
        max_level = int(self.config.economy["max_level"])
        thresholds = {int(k): int(v) for k, v in self.config.economy["level_xp_thresholds"].items()}
        cmd_def = self._commander_map.get(bot.commander_id, {}) if self.config.feature_flags.use_commanders else {}
        bot.xp += added_xp
        while bot.level < max_level:
            nxt = bot.level + 1
            if bot.xp >= thresholds.get(nxt, 999999):
                bot.level = nxt
                if self.config.feature_flags.use_commanders:
                    on_commander_level_up(cmd_def, bot, nxt)
            else:
                break

    def _apply_card_effect_to_bot(
        self,
        bot: BotPlayer,
        picked_key: str,
        max_items: int,
        use_bag: bool,
        rarity: str = "blue",
        pool_remaining: Optional[Dict[str, int]] = None,
    ) -> None:
        apply_card_effect(
            entity=bot,
            card_id=picked_key,
            rarity=rarity,
            config=self.config,
            rng=self.rng,
            pool_remaining=pool_remaining if pool_remaining is not None else {},
            apply_xp_fn=lambda dxp: self._apply_bot_xp(bot, dxp),
            grant_items_fn=lambda n: self._grant_bot_items(bot, n, use_bag=use_bag),
            grant_crystals_fn=lambda n: self._grant_bot_crystals(bot, n),
            merge_fn=lambda ex: self._try_merge_bot(bot, extra_unit=ex, pool_remaining=pool_remaining),
        )

    def _select_bot_item_target(self, item_id: str, eligible_units: List[UnitInstance]) -> UnitInstance:
        """Select optimal board unit via shared unit-value carry-stacking selector."""
        return select_optimal_item_target(item_id, eligible_units, self.config, self._item_archetypes)

    def compute_scouting_summary(
        self,
        next_opp: Optional[BotPlayer],
        exclude_bot: Optional[BotPlayer] = None,
    ) -> Dict[str, Any]:
        """Compute compact opponent/lobby threat features (config-driven backline_access_roles)."""
        backline_roles = set(
            self.config.raw.get("spatial_combat", {}).get("backline_access_roles", ["swiftblade", "phasewarper"])
        )
        alive_bots = [b for b in self.bots if b.alive and b is not exclude_bot]
        if not alive_bots:
            return {
                "next_opponent_id": "",
                "lobby_assassin_threat_ratio": 0.0,
                "next_opp_assassin_count": 0,
                "next_opp_avg_star": 0.0,
                "next_opp_board_size": 0,
            }

        def _count_backline(board: List[UnitInstance]) -> int:
            cnt = 0
            for inst in board:
                udef = self.unit_map.get(inst.unit_id)
                if udef is None:
                    continue
                syns = set(udef.synergies) | set(inst.bonus_synergies) | set(self.match_bonus_synergies.get(inst.unit_id, []))
                if syns & backline_roles:
                    cnt += 1
            return cnt

        bots_with_assn = sum(1 for b in alive_bots if _count_backline(b.board) > 0)
        threat_ratio = bots_with_assn / float(len(alive_bots))
        if next_opp is not None and next_opp.alive:
            opp_assn = _count_backline(next_opp.board)
            opp_size = len(next_opp.board)
            opp_avg_star = (sum(u.star for u in next_opp.board) / float(opp_size)) if opp_size > 0 else 0.0
            opp_id = next_opp.bot_id
        else:
            opp_assn = -1
            opp_size = -1
            opp_avg_star = -1.0
            opp_id = ""
        return {
            "next_opponent_id": opp_id,
            "lobby_assassin_threat_ratio": threat_ratio,
            "next_opp_assassin_count": opp_assn,
            "next_opp_avg_star": opp_avg_star,
            "next_opp_board_size": opp_size,
        }

    def apply_bot_post_combat_synergies(self, bot: BotPlayer, cast_resource: int) -> None:
        """Apply config-driven post-combat synergy economies (cast resource & echo milestones) to a bot."""
        if not bot.alive or not self.config.feature_flags.use_synergies:
            return
        syn_counts = compute_active_synergies(
            bot.board,
            self.config,
            self.match_bonus_synergies,
            extra_synergy_counts=get_commander_extra_synergies(bot.commander_state),
        )
        use_bag = (self.bot_policy_fn is not None or self.bot_policy_batch_fn is not None) or (bot.bot_style in ("smart_reroll", "meta_comp"))
        for sdef in self.config.synergies:
            cnt = syn_counts.get(sdef.id, 0)
            reached = [t for t in sdef.thresholds if cnt >= t]
            if not reached:
                continue
            tm = sdef.tier_modifiers.get(str(max(reached)), {})
            cre = tm.get("cast_resource_economy")
            if isinstance(cre, dict) and cast_resource > 0:
                max_per = int(cre.get("max_per_round", 60))
                storage_lim = int(cre.get("storage_limit", 99))
                threshold = max(1, int(cre.get("gold_threshold", 15)))
                gold_rew = int(cre.get("gold_reward", 2))
                bot.spirit_sand = min(storage_lim, bot.spirit_sand + min(max_per, cast_resource))
                while bot.spirit_sand >= threshold:
                    bot.spirit_sand -= threshold
                    bot.gold += gold_rew
            if "echo_gain_base" in tm:
                gain = int(tm.get("echo_gain_base", 0)) + int(tm.get("echo_gain_per_ally", 0)) * len(bot.board)
                bot.echo_energy = min(999, bot.echo_energy + gain)
                milestones = (sdef.special_mechanics or {}).get("echo_milestones", {})
                for m_str, m_cfg in sorted(milestones.items(), key=lambda kv: int(kv[0])):
                    m_val = int(m_str)
                    if bot.echo_energy >= m_val and m_val not in bot.echo_milestones_claimed and isinstance(m_cfg, dict):
                        bot.echo_milestones_claimed.append(m_val)
                        bot.gold += int(m_cfg.get("gold", 0))
                        free_items = int(m_cfg.get("free_items", 0))
                        if free_items > 0:
                            self._grant_bot_items(bot, free_items, use_bag=use_bag)

    def _score_candidate(self, uid: str, bot: BotPlayer, syn_counts: Dict[str, int]) -> float:
        udef = self.unit_map[uid]
        owned = sum(1 for inst in bot.board if inst.unit_id == uid)
        syn_overlap = sum(syn_counts.get(s, 0) for s in udef.synergies)
        return owned * 10.0 + syn_overlap * 2.5 + udef.cost * 1.2

    def _roll_card_offers(
        self,
        rarity: str = "blue",
        exclude_ids: Optional[List[str]] = None,
        commander_id: str = "",
        round_num: int = 99,
    ) -> List[str]:
        return roll_card_offers(
            self.config,
            rarity=rarity,
            rng=self.rng,
            count=2,
            exclude_ids=exclude_ids,
            commander_id=commander_id,
            round_num=round_num,
        )

    def _step_bot_with_actor(
        self,
        bot: BotPlayer,
        round_num: int,
        pool_remaining: Dict[str, int],
        policy_callable: Optional[Callable[[List[float], List[int]], int]] = None,
        use_smart_heuristic: bool = False,
        use_meta_comp: bool = False,
    ) -> None:
        """Execute a bot's full prep phase using single-bot policy or heuristic."""
        gen = self._iter_bot_with_actor(
            bot, round_num, pool_remaining,
            policy_callable=policy_callable,
            use_smart_heuristic=use_smart_heuristic,
            use_meta_comp=use_meta_comp,
            yield_for_batch=False,
        )
        for _ in gen:
            pass

    def _iter_bot_with_actor(
        self,
        bot: BotPlayer,
        round_num: int,
        pool_remaining: Dict[str, int],
        policy_callable: Optional[Callable[[List[float], List[int]], int]] = None,
        use_smart_heuristic: bool = False,
        use_meta_comp: bool = False,
        yield_for_batch: bool = False,
    ):
        """Execute a bot's full prep phase (including Go Go Cards & formations) with parity to MCGGSimEnv."""
        layout = get_action_layout(self.config)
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
        card_offset = layout["card_offset"]
        cmd_skill_idx = layout["cmd_skill_idx"]
        max_board_slots = layout["max_board_slots"]
        max_items = int(self.config.board.get("max_items_per_unit", 3))
        bag_cap = int(self.config.board.get("item_bag_size", 6))

        cmd_def = self._commander_map.get(bot.commander_id, {}) if self.config.feature_flags.use_commanders else {}
        shop = self._roll_bot_shop(bot, pool_remaining)
        if self.config.feature_flags.use_commanders:
            on_commander_round_start(
                cmd_def=cmd_def,
                entity=bot,
                round_num=round_num,
                shop=shop,
                pool_remaining=pool_remaining,
                config=self.config,
                rng=self.rng,
                match_bonus_synergies=self.match_bonus_synergies,
                merge_fn=lambda ex: self._try_merge_bot(bot, extra_unit=ex, pool_remaining=pool_remaining),
            )
        other_alive_bots = [b for b in self.bots if b.alive and b is not bot]
        alive_others = len(other_alive_bots)
        sampled_opp = self.rng.choice(other_alive_bots) if other_alive_bots else None
        scouting = self.compute_scouting_summary(sampled_opp, exclude_bot=bot)

        # Go Go Card phase parity on I-2, II-3, III-3 (including Valir double card + rarity EXP)
        card_phase_active = self.config.feature_flags.use_cards and (round_num in self._card_round_indices)
        card_rarity = self._card_round_rarities.get(round_num, "blue")
        extra_card_picks = 0
        if card_phase_active and self.config.feature_flags.use_commanders:
            if (
                str(cmd_def.get("skill_type", "")) == "double_gogo_card_and_exp"
                and round_num == int(cmd_def.get("double_card_round", 7))
            ):
                extra_card_picks = 1
                exp_bonus = int(cmd_def.get("exp_by_card_rarity", {}).get(card_rarity, 0))
                if exp_bonus > 0:
                    self._apply_bot_xp(bot, exp_bonus)
        card_offers = (
            self._roll_card_offers(rarity=card_rarity, commander_id=bot.commander_id, round_num=round_num)
            if card_phase_active
            else []
        )
        card_rerolls_left = int(self.config.board.get("gogo_card_rounds", {}).get("rerolls_per_player", 2)) if card_phase_active else 0

        max_prep_steps = int(
            self.config.raw.get("lobby_bots", {}).get(
                "self_play_max_prep_steps",
                int(self.config.economy.get("max_prep_actions_per_round", 22)),
            )
        )
        bot_prep_actions = 0
        bot_formation_changed = False
        for _ in range(max_prep_steps + 5):
            bot_state = GameState(
                round_num=round_num,
                hp=bot.hp,
                gold=bot.gold,
                level=bot.level,
                xp=bot.xp,
                shop=shop,
                bench=bot.bench,
                board=bot.board,
                pool_remaining=pool_remaining,
                match_bonus_synergies=self.match_bonus_synergies,
                shop_free_slots=list(bot.shop_free_slots),
                free_shop_buys_left=bot.free_shop_buys_left,
                item_bag=bot.item_bag,
                crystal_bag=bot.crystal_bag,
                card_phase_active=card_phase_active,
                card_offers=card_offers,
                card_rerolls_left=card_rerolls_left,
                current_card_rarity=card_rarity,
                extra_card_picks_pending=extra_card_picks,
                bonus_capacity=bot.bonus_capacity,
                team_atk_bonus_pct=bot.team_atk_bonus_pct,
                team_hp_bonus_pct=bot.team_hp_bonus_pct,
                team_aspd_bonus_pct=bot.team_aspd_bonus_pct,
                team_lifesteal_bonus_pct=bot.team_lifesteal_bonus_pct,
                team_shield_bonus_pct=bot.team_shield_bonus_pct,
                free_rerolls_left=bot.free_rerolls_left,
                free_rerolls_per_round=bot.free_rerolls_per_round,
                reroll_cost_discount=bot.reroll_cost_discount,
                max_interest_bonus=bot.max_interest_bonus,
                gold_per_round_bonus=bot.gold_per_round_bonus,
                commander_id=bot.commander_id,
                emblem_id=bot.emblem_id,
                minted_clone_copies=bot.minted_clone_copies,
                commander_shield=bot.commander_shield,
                commander_skill_charges=bot.commander_skill_charges,
                commander_special_progress=bot.commander_special_progress,
                commander_state=bot.commander_state,
                alive_bots_count=min(7, alive_others + 1),
                next_opponent_id=str(scouting["next_opponent_id"]),
                lobby_assassin_threat_ratio=float(scouting["lobby_assassin_threat_ratio"]),
                next_opp_assassin_count=int(scouting["next_opp_assassin_count"]),
                next_opp_avg_star=float(scouting["next_opp_avg_star"]),
                next_opp_board_size=int(scouting["next_opp_board_size"]),
                formation_id=bot.formation_id,
                prep_actions_this_round=bot_prep_actions,
                formation_changed_this_round=bot_formation_changed,
            )
            mask = legal_action_mask(bot_state, self.config)
            if yield_for_batch:
                obs = encode_observation(bot_state, self.config)
                chosen = yield (obs, mask)
                action = int(chosen) if chosen is not None else 0
            elif policy_callable is not None:
                obs = encode_observation(bot_state, self.config)
                action = int(policy_callable(obs, mask))
            elif use_meta_comp and self._meta_comps:
                if round_num == 5 and bot_prep_actions == 0:
                    best_m = match_best_meta_comps(
                        bot.board,
                        bot.bench,
                        self.config,
                        meta_comps=self._meta_comps,
                        commander_id=bot.commander_id,
                        match_bonus_synergies=self.match_bonus_synergies,
                        top_k=1,
                    )
                    if best_m and best_m[0]["owned_core_count"] >= 2:
                        bot.target_comp_id = best_m[0]["id"]
                t_comp = self._meta_comp_by_id.get(bot.target_comp_id) or self._meta_comps[0]
                action = meta_comp_bot_action(bot_state, mask, self.config, t_comp)
            elif use_smart_heuristic:
                action = smart_reroll_merge_action(bot_state, mask, self.config)
            else:
                action = 0

            if action < 0 or action >= layout["total"] or mask[action] == 0:
                if card_phase_active and card_offers:
                    self._apply_card_effect_to_bot(
                        bot, card_offers[0], max_items, use_bag=True, rarity=card_rarity, pool_remaining=pool_remaining
                    )
                    card_phase_active = False
                    card_offers = []
                    card_rerolls_left = 0
                    continue
                break

            if action == 0:
                break

            if card_offset >= 0 and card_offset <= action < card_offset + 3:
                c_act = action - card_offset
                if c_act in (0, 1) and c_act < len(card_offers):
                    picked_c = card_offers[c_act]
                    self._apply_card_effect_to_bot(
                        bot, picked_c, max_items, use_bag=True, rarity=card_rarity, pool_remaining=pool_remaining
                    )
                    if extra_card_picks > 0:
                        extra_card_picks -= 1
                        card_offers = self._roll_card_offers(
                            rarity=card_rarity,
                            exclude_ids=[picked_c],
                            commander_id=bot.commander_id,
                            round_num=round_num,
                        )
                        card_rerolls_left = int(self.config.board.get("gogo_card_rounds", {}).get("rerolls_per_player", 2))
                    else:
                        card_phase_active = False
                        card_offers = []
                        card_rerolls_left = 0
                elif c_act == 2 and card_rerolls_left > 0:
                    card_rerolls_left -= 1
                    card_offers = self._roll_card_offers(
                        rarity=card_rarity,
                        exclude_ids=list(card_offers),
                        commander_id=bot.commander_id,
                        round_num=round_num,
                    )
            elif 1 <= action <= shop_slots:
                slot = action - 1
                uid = shop[slot]
                if uid is not None:
                    used_free_slot = slot < len(bot.shop_free_slots) and bool(bot.shop_free_slots[slot])
                    if used_free_slot:
                        bot.shop_free_slots[slot] = False
                    elif bot.free_shop_buys_left > 0:
                        bot.free_shop_buys_left -= 1
                    else:
                        bot.gold -= self.unit_map[uid].cost
                    shop[slot] = None
                    alice_fav = str(bot.commander_state.get("alice_fav_uid", ""))
                    alice_target = (
                        next((u for u in bot.board if u.unit_id == uid and u.star >= 2), None)
                        if (alice_fav and uid == alice_fav)
                        else None
                    )
                    if (
                        str(cmd_def.get("skill_type", "")) == "alice_stat_stacking"
                        and alice_target is not None
                        and alice_target.star >= 2
                        and alice_target.alice_stacks < int(cmd_def.get("max_stacks", 12))
                    ):
                        alice_target.alice_stacks += 1
                    else:
                        new_inst = UnitInstance(unit_id=uid, star=1)
                        if any(b is None for b in bot.bench):
                            bot.bench[bot.bench.index(None)] = new_inst
                            self._try_merge_bot(bot, pool_remaining=pool_remaining)
                        elif can_buy_and_merge(bot_state, uid, self.config):
                            self._try_merge_bot(bot, extra_unit=new_inst, pool_remaining=pool_remaining)
            elif action == reroll_idx:
                consume_reroll_payment(bot, self.config)
                for u_rem in shop:
                    if u_rem is not None:
                        pool_remaining[u_rem] = pool_remaining.get(u_rem, 0) + 1
                shop = self._roll_bot_shop(bot, pool_remaining)
                bot.shop_free_slots = [False] * shop_slots
            elif action == xp_idx:
                bot.gold -= int(self.config.economy["xp_buy_cost"])
                self._apply_bot_xp(bot, int(self.config.economy["xp_per_buy"]))
            elif deploy_offset <= action < sell_offset:
                b_idx = action - deploy_offset
                inst = bot.bench[b_idx]
                if inst is not None and len(bot.board) < min(max_board_slots, bot.level + bot.bonus_capacity):
                    bot.bench[b_idx] = None
                    bot.board.append(inst)
                    apply_team_formation(bot.board, bot.formation_id, self.config)
            elif sell_offset <= action < recall_board_offset:
                b_idx = action - sell_offset
                inst = bot.bench[b_idx]
                if inst is not None:
                    cost = self.unit_map[inst.unit_id].cost
                    copies = release_unit_to_pool(inst, bot, pool_remaining, self.config)
                    full_ref = bool(self.config.economy.get("sell_refund_full_cost", True))
                    bot.gold += (cost * copies) if (full_ref or (inst.star == 1 and inst.alice_stacks == 0)) else max(1, cost * copies - 1)
                    for it in inst.items:
                        if len(bot.item_bag) < bag_cap:
                            bot.item_bag.append(it)
                    bot.bench[b_idx] = None
                    fav_uid = str(bot.commander_state.get("alice_fav_uid", ""))
                    if fav_uid and not any(u.unit_id == fav_uid for u in bot.board) and not any(
                        b is not None and b.unit_id == fav_uid for b in bot.bench
                    ):
                        bot.commander_state.pop("alice_fav_uid", None)
            elif recall_board_offset <= action < sell_board_offset:
                k = action - recall_board_offset
                if k < len(bot.board) and any(b is None for b in bot.bench):
                    inst = bot.board.pop(k)
                    inst.row, inst.col = -1, -1
                    bot.bench[bot.bench.index(None)] = inst
            elif sell_board_offset <= action < formation_offset:
                k = action - sell_board_offset
                if k < len(bot.board):
                    inst = bot.board.pop(k)
                    cost = self.unit_map[inst.unit_id].cost
                    copies = release_unit_to_pool(inst, bot, pool_remaining, self.config)
                    full_ref = bool(self.config.economy.get("sell_refund_full_cost", True))
                    bot.gold += (cost * copies) if (full_ref or (inst.star == 1 and inst.alice_stacks == 0)) else max(1, cost * copies - 1)
                    for it in inst.items:
                        if len(bot.item_bag) < bag_cap:
                            bot.item_bag.append(it)
                    fav_uid = str(bot.commander_state.get("alice_fav_uid", ""))
                    if fav_uid and not any(u.unit_id == fav_uid for u in bot.board) and not any(
                        b is not None and b.unit_id == fav_uid for b in bot.bench
                    ):
                        bot.commander_state.pop("alice_fav_uid", None)
            elif formation_offset <= action < equip_offset:
                bot.formation_id = action - formation_offset
                bot_formation_changed = True
                apply_team_formation(bot.board, bot.formation_id, self.config)
            elif layout["item_bag_size"] > 0 and equip_offset <= action < equip_offset + layout["item_bag_size"]:
                item_idx = action - equip_offset
                eligible = [u for u in bot.board if len(u.items) < max_items]
                if item_idx < len(bot.item_bag) and eligible:
                    item_id = bot.item_bag.pop(item_idx)
                    target = self._select_bot_item_target(item_id, eligible)
                    target.items.append(item_id)
            elif crystal_idx >= 0 and action == crystal_idx:
                self._consume_bot_crystal(bot)
            elif cmd_skill_idx >= 0 and action == cmd_skill_idx:
                def _ret_bot_shop(sh: List[Optional[str]], pl: Dict[str, int]) -> None:
                    for u_r in sh:
                        if u_r is not None:
                            pl[u_r] = pl.get(u_r, 0) + 1
                def _ret_bot_items(its: List[str]) -> None:
                    for it_x in its:
                        if len(bot.item_bag) < bag_cap:
                            bot.item_bag.append(it_x)
                shop, _ = execute_commander_active_skill(
                    cmd_def=cmd_def,
                    entity=bot,
                    shop=shop,
                    pool_remaining=pool_remaining,
                    config=self.config,
                    rng=self.rng,
                    return_shop_fn=_ret_bot_shop,
                    apply_xp_fn=lambda dxp: self._apply_bot_xp(bot, dxp),
                    return_items_fn=_ret_bot_items,
                    merge_fn=lambda ex: self._try_merge_bot(bot, extra_unit=ex, pool_remaining=pool_remaining),
                )

            if not (card_offset >= 0 and card_offset <= action < card_offset + 3):
                bot_prep_actions += 1

        # Guarantee card pick finishes if prep step budget exhausted during card phase
        if card_phase_active and card_offers:
            self._apply_card_effect_to_bot(
                bot, card_offers[0], max_items, use_bag=True, rarity=card_rarity, pool_remaining=pool_remaining
            )

        # Auto-fill empty board slots from bench up to capacity and apply scouting-reactive formation
        cap = min(max_board_slots, bot.level + bot.bonus_capacity)
        while len(bot.board) < cap:
            first_b = next((i for i, b in enumerate(bot.bench) if b is not None), None)
            if first_b is None:
                break
            inst = bot.bench[first_b]
            bot.bench[first_b] = None
            if inst is not None:
                bot.board.append(inst)
        if not bot_formation_changed and len(bot.board) >= 2:
            if float(scouting["lobby_assassin_threat_ratio"]) >= 0.25 or int(scouting["next_opp_assassin_count"]) >= 2:
                bot.formation_id = 1
            else:
                bot.formation_id = 0
        apply_team_formation(bot.board, bot.formation_id, self.config)

        # Return unbought shop slots back to shared pool
        for uid in shop:
            if uid is not None:
                pool_remaining[uid] = pool_remaining.get(uid, 0) + 1

    def _grant_bot_items(self, bot: BotPlayer, count: int, use_bag: bool) -> None:
        if not self.config.feature_flags.use_items or not self._item_ids or count <= 0:
            return
        max_items = int(self.config.board.get("max_items_per_unit", 3))
        bag_cap = int(self.config.board.get("item_bag_size", 6))
        for _ in range(count):
            it = self.rng.choice(self._item_ids)
            if use_bag and len(bot.item_bag) < bag_cap:
                bot.item_bag.append(it)
            elif bot.board:
                eligible = [u for u in bot.board if len(u.items) < max_items]
                if eligible:
                    self._select_bot_item_target(it, eligible).items.append(it)
            elif len(bot.item_bag) < bag_cap:
                bot.item_bag.append(it)

    def _grant_bot_crystals(self, bot: BotPlayer, count: int) -> None:
        if not self.config.feature_flags.use_items or count <= 0:
            return
        cap = int(self.config.board.get("crystal_bag_size", 3))
        bot.crystal_bag = min(cap, bot.crystal_bag + count)

    def _consume_bot_crystal(self, bot: BotPlayer) -> bool:
        """Consume 1 Choice Magic Crystal for a bot using exact config-driven offer & exclusion rules."""
        eligible = [u for u in bot.board if len(u.bonus_synergies) == 0]
        if bot.crystal_bag <= 0 or not eligible:
            return False
        syn_counts = compute_active_synergies(
            bot.board,
            self.config,
            self.match_bonus_synergies,
            extra_synergy_counts=get_commander_extra_synergies(bot.commander_state),
        )
        elig_syns = [s.id for s in self.config.synergies if s.id not in self._crystal_excluded]
        if not elig_syns:
            return False
        offer_count = max(1, int(self.config.board.get("crystal_offer_count", 3)))
        own_k = max(0, min(offer_count, int(self.config.board.get("crystal_own_synergy_offers", 2))))
        offer_source = str(self.config.board.get("crystal_offer_source", "target_unit"))

        if offer_source == "target_unit":
            ref_unit = max(eligible, key=lambda u: (u.star, self.unit_map[u.unit_id].cost))
            raw_ref = list(self.unit_map[ref_unit.unit_id].synergies) + list(
                self.match_bonus_synergies.get(ref_unit.unit_id, [])
            )
            dedup_ref: List[str] = []
            for sid in raw_ref:
                if sid in elig_syns and sid not in dedup_ref:
                    dedup_ref.append(sid)
            own_o = dedup_ref[:own_k]
        else:
            active_el = sorted(
                [sid for sid in elig_syns if syn_counts.get(sid, 0) > 0],
                key=lambda s: syn_counts.get(s, 0),
                reverse=True,
            )
            own_o = active_el[:own_k]

        rem_p = [sid for sid in elig_syns if sid not in own_o]
        rand_o = self.rng.sample(rem_p, k=min(max(0, offer_count - len(own_o)), len(rem_p))) if rem_p else []
        offers_c = own_o + rand_o

        def _unit_has_syn(u: UnitInstance, sid: str) -> bool:
            return (sid in self.unit_map[u.unit_id].synergies) or (
                sid in self.match_bonus_synergies.get(u.unit_id, [])
            )

        syn_by_id = self.config.synergy_by_id

        def _offer_score(sid: str) -> Tuple[int, int, int]:
            has_non_dup = 1 if any(not _unit_has_syn(u, sid) for u in eligible) else 0
            cur_cnt = syn_counts.get(sid, 0)
            sdef = syn_by_id.get(sid)
            crosses_tier = 1 if (has_non_dup and sdef is not None and (cur_cnt + 1) in sdef.thresholds) else 0
            return (has_non_dup, crosses_tier, cur_cnt)

        best_syn = max(offers_c, key=_offer_score) if offers_c else elig_syns[0]
        non_dup = [u for u in eligible if not _unit_has_syn(u, best_syn)]
        target = max(non_dup or eligible, key=lambda u: (u.star, self.unit_map[u.unit_id].cost))
        target.bonus_synergies.append(best_syn)
        bot.crystal_bag -= 1
        return True

    def record_bot_pvp_result(self, bot: BotPlayer, won: bool, round_num: int) -> None:
        """Update bot win/loss streaks and award victory + streak + commander gold."""
        if not bot.alive or round_num in self._creep_round_indices:
            return
        cmd_def = self._commander_map.get(bot.commander_id, {}) if self.config.feature_flags.use_commanders else {}
        if won:
            bot.win_streak += 1
            bot.loss_streak = 0
            bot.gold += int(self.config.economy.get("victory_gold_reward", 0))
            bot.gold += int(cmd_def.get("gold_on_win_bonus", 0))
        else:
            bot.loss_streak += 1
            bot.win_streak = 0
            bot.gold += int(cmd_def.get("gold_on_loss_bonus", 0))

        streak_table = {int(k): int(v) for k, v in self.config.economy.get("streak_bonus_by_length", {}).items()}
        if streak_table:
            active_streak = bot.win_streak
            if self.config.economy.get("streak_applies_to_losses", True):
                active_streak = max(bot.win_streak, bot.loss_streak)
            eligible = [v for k, v in streak_table.items() if active_streak >= k]
            if eligible:
                bot.gold += max(eligible)

    def step_bots_prep(self, round_num: int, pool_remaining: Dict[str, int]) -> None:
        """Advance each alive bot's economy, Go Go Cards, creeps/crystals, and Self-Play/Smart/Economy prep."""
        max_lvl = int(self.config.economy["max_level"])
        base_inc = int(self.config.economy.get("base_round_income", 5))
        interest_step = max(1, int(self.config.economy.get("interest_step", 10)))
        interest_per = int(self.config.economy.get("interest_per_step", 2))
        max_interest = int(self.config.economy.get("max_interest", 4))
        reroll_cost = int(self.config.economy.get("reroll_cost", 2))
        xp_cost = int(self.config.economy.get("xp_buy_cost", 4))
        reroll_budget = int(self.config.raw.get("lobby_bots", {}).get("bot_reroll_budget_per_round", 2))
        max_items = int(self.config.board.get("max_items_per_unit", 3))

        has_sp_fn = (self.bot_policy_fn is not None) or (self.bot_policy_batch_fn is not None)
        num_sp_bots = int(round(len(self.bots) * self.self_play_bot_ratio)) if has_sp_fn else 0
        batched_sp_gens: List[Any] = []
        for b_idx, bot in enumerate(self.bots):
            if not bot.alive:
                continue
            use_sp_for_bot = has_sp_fn and (b_idx < num_sp_bots)
            cmd_def = self._commander_map.get(bot.commander_id, {}) if self.config.feature_flags.use_commanders else {}

            # Round 1 starts with starting_gold=2 (no pre-Round-1 income); end-of-round income/XP starts Round 2+
            if round_num >= 2:
                eff_max_int = get_effective_max_interest(bot, self.config)
                if bool(cmd_def.get("no_interest", False)):
                    interest = 0
                else:
                    interest = min(eff_max_int, (bot.gold // interest_step) * interest_per)
                c_gold, c_xp = compute_commander_round_end_bonuses(cmd_def, bot, round_num - 1)
                bot.gold += base_inc + interest + c_gold + int(bot.gold_per_round_bonus)
                self._apply_bot_xp(bot, int(self.config.economy.get("round_auto_xp", 2)) + c_xp)
                if self.config.feature_flags.use_cards:
                    on_card_round_start(bot)

            use_actor_loop = use_sp_for_bot or (bot.bot_style in ("smart_reroll", "meta_comp"))

            # Synergy economy parity for bots: Scavenger free hero + Dawnbringer tier equipment
            if self.config.feature_flags.use_synergies:
                syn_now_bot = compute_active_synergies(bot.board, self.config, self.match_bonus_synergies)
                scav_cnt = syn_now_bot.get("scavenger", 0)
                if scav_cnt >= 2 and any(b is None for b in bot.bench):
                    if scav_cnt >= 3:
                        bot.gold += 1
                        sc_cands = [u.id for u in self.config.units if u.shop_rollable and pool_remaining.get(u.id, 0) > 0]
                    else:
                        sc_cands = [u.id for u in self.config.units if u.shop_rollable and u.cost == 1 and pool_remaining.get(u.id, 0) > 0]
                    if sc_cands:
                        picked_sc = self.rng.choice(sc_cands)
                        pool_remaining[picked_sc] -= 1
                        bot.bench[bot.bench.index(None)] = UnitInstance(unit_id=picked_sc, star=1)
                        self._try_merge_bot(bot, pool_remaining=pool_remaining)
                dawn_cnt = syn_now_bot.get("dawnbringer", 0)
                for d_tier in (2, 4, 6):
                    if dawn_cnt >= d_tier and d_tier not in bot.dawnbringer_tiers_claimed:
                        bot.dawnbringer_tiers_claimed.append(d_tier)
                        self._grant_bot_items(bot, 1, use_bag=use_actor_loop)

            if self.config.feature_flags.use_items:
                if round_num in self._crystal_grant_rounds:
                    self._grant_bot_crystals(bot, 1)
                if round_num == int(cmd_def.get("bonus_crystal_round", -1)):
                    self._grant_bot_crystals(bot, 1)
                if round_num == int(cmd_def.get("bonus_item_round", -1)):
                    self._grant_bot_items(bot, 1, use_bag=use_actor_loop)

                creep = self._creep_rounds_by_index.get(round_num)
                if creep:
                    rtype = creep.get("reward_type", "")
                    if rtype == "choose_1_of_3_basic_equipment":
                        sp_pool = self._battle_spells_by_elem.get(self._match_element, [])
                        if sp_pool:
                            picked_sp = self.rng.choice(self.rng.sample(sp_pool, k=min(3, len(sp_pool))))
                            bag_cap = int(self.config.board.get("item_bag_size", 6))
                            if use_actor_loop and len(bot.item_bag) < bag_cap:
                                bot.item_bag.append(picked_sp)
                            elif bot.board:
                                elig_u = [u for u in bot.board if len(u.items) < max_items]
                                if elig_u:
                                    self._select_bot_item_target(picked_sp, elig_u).items.append(picked_sp)
                        else:
                            self._grant_bot_items(bot, 1, use_bag=use_actor_loop)
                    elif rtype == "choose_1_of_3_random_equipment":
                        self._grant_bot_items(bot, 1, use_bag=use_actor_loop)
                    elif rtype == "random_equipment":
                        self._grant_bot_items(bot, int(creep.get("count", 2)), use_bag=use_actor_loop)
                    elif rtype == "random_equipment_and_crystal":
                        self._grant_bot_items(bot, int(creep.get("equipment_count", 2)), use_bag=use_actor_loop)
                        self._grant_bot_crystals(bot, int(creep.get("crystal_count", 1)))

            if use_sp_for_bot:
                if self.bot_policy_batch_fn is not None:
                    batched_sp_gens.append(
                        self._iter_bot_with_actor(
                            bot, round_num, pool_remaining, yield_for_batch=True
                        )
                    )
                else:
                    self._step_bot_with_actor(bot, round_num, pool_remaining, policy_callable=self.bot_policy_fn)
                continue

            if bot.bot_style == "meta_comp" and self._meta_comps:
                self._step_bot_with_actor(bot, round_num, pool_remaining, use_meta_comp=True)
                continue

            if bot.bot_style == "smart_reroll":
                self._step_bot_with_actor(bot, round_num, pool_remaining, use_smart_heuristic=True)
                continue

            # Standard economy bot prep (round_auto_xp & commander round-end bonuses already applied above)
            first_shop = self._roll_bot_shop(bot, pool_remaining)
            if self.config.feature_flags.use_commanders:
                on_commander_round_start(
                    cmd_def=cmd_def,
                    entity=bot,
                    round_num=round_num,
                    shop=first_shop,
                    pool_remaining=pool_remaining,
                    config=self.config,
                    rng=self.rng,
                    match_bonus_synergies=self.match_bonus_synergies,
                    merge_fn=lambda ex: self._try_merge_bot(bot, extra_unit=ex, pool_remaining=pool_remaining),
                )

            if self.config.feature_flags.use_cards and round_num in self._card_round_indices and self._card_effects:
                card_rarity = self._card_round_rarities.get(round_num, "blue")
                n_picks = 1
                if self.config.feature_flags.use_commanders:
                    if (
                        str(cmd_def.get("skill_type", "")) == "double_gogo_card_and_exp"
                        and round_num == int(cmd_def.get("double_card_round", 7))
                    ):
                        n_picks = 2
                        exp_bonus = int(cmd_def.get("exp_by_card_rarity", {}).get(card_rarity, 0))
                        if exp_bonus > 0:
                            self._apply_bot_xp(bot, exp_bonus)
                for _ in range(n_picks):
                    offers = self._roll_card_offers(
                        rarity=card_rarity,
                        commander_id=bot.commander_id,
                        round_num=round_num,
                    )
                    picked_key = max(
                        offers,
                        key=lambda k: score_card_offer(k, bot, self.config),
                    )
                    self._apply_card_effect_to_bot(
                        bot, picked_key, max_items, use_bag=False, rarity=card_rarity, pool_remaining=pool_remaining
                    )

            if self.config.feature_flags.use_commanders and cmd_def:
                econ_state = GameState(
                    round_num=round_num,
                    hp=bot.hp,
                    gold=bot.gold,
                    level=bot.level,
                    xp=bot.xp,
                    shop=first_shop,
                    bench=bot.bench,
                    board=bot.board,
                    pool_remaining=pool_remaining,
                    match_bonus_synergies=self.match_bonus_synergies,
                    commander_id=bot.commander_id,
                    commander_shield=bot.commander_shield,
                    commander_skill_charges=bot.commander_skill_charges,
                    commander_special_progress=bot.commander_special_progress,
                    commander_state=bot.commander_state,
                )
                if can_use_commander_skill(econ_state, self.config):
                    bag_cap = int(self.config.board.get("item_bag_size", 6))
                    def _ret_econ_shop(sh: List[Optional[str]], pl: Dict[str, int]) -> None:
                        for u_r in sh:
                            if u_r is not None:
                                pl[u_r] = pl.get(u_r, 0) + 1
                    def _ret_econ_items(its: List[str]) -> None:
                        for it_x in its:
                            elig_u = [u for u in bot.board if len(u.items) < max_items]
                            if elig_u:
                                self._select_bot_item_target(it_x, elig_u).items.append(it_x)
                            elif len(bot.item_bag) < bag_cap:
                                bot.item_bag.append(it_x)
                    first_shop, _ = execute_commander_active_skill(
                        cmd_def=cmd_def,
                        entity=bot,
                        shop=first_shop,
                        pool_remaining=pool_remaining,
                        config=self.config,
                        rng=self.rng,
                        return_shop_fn=_ret_econ_shop,
                        apply_xp_fn=lambda dxp: self._apply_bot_xp(bot, dxp),
                        return_items_fn=_ret_econ_items,
                        merge_fn=lambda ex: self._try_merge_bot(bot, extra_unit=ex, pool_remaining=pool_remaining),
                    )

            xp_per_buy = int(self.config.economy.get("xp_per_buy", 4))
            target_lvl = min(max_lvl, 3 + (round_num + 1) // 3)
            gold_floor = 0 if bot.hp <= 40 else 10
            while bot.level < target_lvl and bot.gold - xp_cost >= gold_floor:
                bot.gold -= xp_cost
                self._apply_bot_xp(bot, xp_per_buy)

            cap = min(int(self.config.economy["max_level"]) + 4, bot.level + bot.bonus_capacity)
            rolls_left = reroll_budget if bot.hp <= 50 or bot.gold >= 16 else 0
            first_iter = True

            while True:
                if first_iter:
                    raw_offers = first_shop
                    first_iter = False
                else:
                    raw_offers = self._roll_bot_shop(bot, pool_remaining)
                    bot.shop_free_slots = [False] * int(self.config.economy["shop_slots"])
                indexed_offers = [(idx_s, u) for idx_s, u in enumerate(raw_offers) if u is not None]
                syn_counts = compute_active_synergies(
            bot.board,
            self.config,
            self.match_bonus_synergies,
            extra_synergy_counts=get_commander_extra_synergies(bot.commander_state),
        )
                scored = sorted(
                    indexed_offers,
                    key=lambda pair: self._score_candidate(pair[1], bot, syn_counts),
                    reverse=True,
                )
                remaining_slots = dict(indexed_offers)

                for slot_i, uid in scored:
                    is_free = (slot_i < len(bot.shop_free_slots) and bool(bot.shop_free_slots[slot_i])) or (bot.free_shop_buys_left > 0)
                    cost = 0 if is_free else self.unit_map[uid].cost
                    if cost > bot.gold:
                        continue
                    owned = sum(1 for inst in bot.board if inst.unit_id == uid) + sum(
                        1 for b in bot.bench if b is not None and b.unit_id == uid
                    )
                    want_buy = (
                        len(bot.board) < cap
                        or owned >= 1
                        or (self.unit_map[uid].cost >= 4 and bot.level >= 7)
                    )
                    if not want_buy:
                        continue
                    has_bench_sp = any(b is None for b in bot.bench)
                    mc_u = self._merge_count(uid)
                    owned_1s = sum(1 for u in bot.board if u.unit_id == uid and u.star == 1) + sum(
                        1 for b in bot.bench if b is not None and b.unit_id == uid and b.star == 1
                    )
                    can_direct_merge = owned_1s >= (mc_u - 1)
                    if not has_bench_sp and not can_direct_merge:
                        continue

                    remaining_slots.pop(slot_i, None)
                    if slot_i < len(bot.shop_free_slots) and bool(bot.shop_free_slots[slot_i]):
                        bot.shop_free_slots[slot_i] = False
                    elif bot.free_shop_buys_left > 0:
                        bot.free_shop_buys_left -= 1
                    else:
                        bot.gold -= cost

                    new_inst = UnitInstance(unit_id=uid, star=1)
                    if has_bench_sp:
                        bot.bench[bot.bench.index(None)] = new_inst
                        self._try_merge_bot(bot, pool_remaining=pool_remaining)
                    else:
                        self._try_merge_bot(bot, extra_unit=new_inst, pool_remaining=pool_remaining)

                    # Deploy strongest bench units up to board capacity
                    while len(bot.board) < cap:
                        occ_b = [(i, b) for i, b in enumerate(bot.bench) if b is not None]
                        if not occ_b:
                            break
                        best_bi, best_b = max(occ_b, key=lambda pair: (pair[1].star, self.unit_map[pair[1].unit_id].cost))
                        bot.bench[best_bi] = None
                        bot.board.append(best_b)

                    # Keep up to 4 bench slots for pairs & 4G/5G upgrades; clear low-value non-pair clutter when <=2 empty
                    while sum(1 for b in bot.bench if b is None) <= 2:
                        copies_map: Dict[str, int] = {}
                        for u in bot.board:
                            copies_map[u.unit_id] = copies_map.get(u.unit_id, 0) + 1
                        for b in bot.bench:
                            if b is not None:
                                copies_map[b.unit_id] = copies_map.get(b.unit_id, 0) + 1
                        sell_cands = [
                            (i, b)
                            for i, b in enumerate(bot.bench)
                            if b is not None and b.star == 1 and copies_map.get(b.unit_id, 0) == 1
                        ]
                        if not sell_cands:
                            break
                        v_idx, victim = min(
                            sell_cands,
                            key=lambda pair: (
                                1 if self.unit_map[pair[1].unit_id].cost >= 4 else 0,
                                self.unit_map[pair[1].unit_id].cost,
                            ),
                        )
                        v_cost = self.unit_map[victim.unit_id].cost
                        v_copies = release_unit_to_pool(victim, bot, pool_remaining, self.config)
                        full_ref = bool(self.config.economy.get("sell_refund_full_cost", True))
                        bot.gold += (v_cost * v_copies) if (full_ref or (victim.star == 1 and victim.alice_stacks == 0)) else max(1, v_cost * v_copies - 1)
                        bot.bench[v_idx] = None
                        fav_uid = str(bot.commander_state.get("alice_fav_uid", ""))
                        if fav_uid and not any(u.unit_id == fav_uid for u in bot.board) and not any(
                            b is not None and b.unit_id == fav_uid for b in bot.bench
                        ):
                            bot.commander_state.pop("alice_fav_uid", None)

                for uid in remaining_slots.values():
                    pool_remaining[uid] = pool_remaining.get(uid, 0) + 1

                eff_rc = get_effective_reroll_cost(bot, self.config)
                if rolls_left > 0 and (eff_rc == 0 or bot.gold >= eff_rc + (10 if bot.hp > 40 else 0)):
                    consume_reroll_payment(bot, self.config)
                    rolls_left -= 1
                else:
                    break

            # Auto-deploy strongest bench units up to board cap & swap in strictly stronger 2★/3★ bench units
            while len(bot.board) < cap:
                occ_b = [(i, b) for i, b in enumerate(bot.bench) if b is not None]
                if not occ_b:
                    break
                best_bi, best_b = max(occ_b, key=lambda pair: (pair[1].star, self.unit_map[pair[1].unit_id].cost))
                bot.bench[best_bi] = None
                bot.board.append(best_b)
            if len(bot.board) >= cap:
                occ_b = [(i, b) for i, b in enumerate(bot.bench) if b is not None]
                if occ_b and bot.board:
                    best_bi, best_b = max(occ_b, key=lambda pair: (pair[1].star, self.unit_map[pair[1].unit_id].cost))
                    weak_i, weak_u = min(
                        enumerate(bot.board),
                        key=lambda pair: (pair[1].star, len(pair[1].items), self.unit_map[pair[1].unit_id].cost),
                    )
                    if (best_b.star, self.unit_map[best_b.unit_id].cost) > (
                        weak_u.star,
                        self.unit_map[weak_u.unit_id].cost + (2 if weak_u.items else 0),
                    ):
                        weak_u.row, weak_u.col = -1, -1
                        bot.board[weak_i] = best_b
                        bot.bench[best_bi] = weak_u

            # Equip any items in item_bag and consume Choice Magic Crystals for economy bots
            while bot.item_bag and bot.board:
                elig_u = [u for u in bot.board if len(u.items) < max_items]
                if not elig_u:
                    break
                it_id = bot.item_bag.pop(0)
                self._select_bot_item_target(it_id, elig_u).items.append(it_id)
            while bot.crystal_bag > 0 and self._consume_bot_crystal(bot):
                pass

            # Dynamic anti-assassin formation scouting for economy bots
            other_alive = [b for b in self.bots if b.alive and b is not bot]
            sampled_opp = self.rng.choice(other_alive) if other_alive else None
            econ_scouting = self.compute_scouting_summary(sampled_opp, exclude_bot=bot)
            if (
                float(econ_scouting["lobby_assassin_threat_ratio"]) >= 0.25
                or int(econ_scouting["next_opp_assassin_count"]) >= 2
            ):
                bot.formation_id = 1
            else:
                bot.formation_id = 0
            apply_team_formation(bot.board, bot.formation_id, self.config)

        # Lock-step batched round-robin micro-stepping across all active self-play bots
        if batched_sp_gens and self.bot_policy_batch_fn is not None:
            active_entries: List[Tuple[Any, List[float], List[int]]] = []
            for gen in batched_sp_gens:
                try:
                    obs, mask = next(gen)
                    active_entries.append((gen, obs, mask))
                except StopIteration:
                    pass
            while active_entries:
                obs_batch = [e[1] for e in active_entries]
                mask_batch = [e[2] for e in active_entries]
                actions = list(self.bot_policy_batch_fn(obs_batch, mask_batch))
                if len(actions) != len(active_entries):
                    raise ValueError(
                        f"bot_policy_batch_fn returned {len(actions)} actions for {len(active_entries)} bots."
                    )
                next_active: List[Tuple[Any, List[float], List[int]]] = []
                for (gen, _o, _m), act in zip(active_entries, actions):
                    try:
                        obs, mask = gen.send(int(act))
                        next_active.append((gen, obs, mask))
                    except StopIteration:
                        pass
                active_entries = next_active

    def pair_round(self) -> Dict[str, Any]:
        """Pair all alive participants ('agent' + alive bots); odd count uses a ghost opponent."""
        alive_bots = [b for b in self.bots if b.alive]
        if not alive_bots:
            return {
                "agent_opponent": None,
                "is_ghost": False,
                "bot_pairs": [],
                "ghost_bot": None,
            }

        participants: List[Any] = ["agent"] + list(alive_bots)
        self.rng.shuffle(participants)

        agent_opponent: Optional[BotPlayer] = None
        is_ghost = False
        bot_pairs: List[Tuple[BotPlayer, BotPlayer]] = []
        ghost_bot: Optional[BotPlayer] = None

        n = len(participants)
        for i in range(0, n - 1, 2):
            p1, p2 = participants[i], participants[i + 1]
            if p1 == "agent":
                agent_opponent = p2
            elif p2 == "agent":
                agent_opponent = p1
            else:
                bot_pairs.append((p1, p2))

        if n % 2 == 1:
            unpaired = participants[-1]
            if unpaired == "agent":
                agent_opponent = self.rng.choice(alive_bots)
                is_ghost = True
            else:
                ghost_bot = unpaired

        return {
            "agent_opponent": agent_opponent,
            "is_ghost": is_ghost,
            "bot_pairs": bot_pairs,
            "ghost_bot": ghost_bot,
        }

    def _bot_strength(self, bot: BotPlayer, round_num: int, rng_override: Optional[random.Random] = None) -> float:
        base = 0.0
        for u in bot.board:
            udef = self.unit_map[u.unit_id]
            u_mod = 1.0
            hm = bot.hero_card_modifiers.get(u.unit_id)
            if isinstance(hm, dict):
                u_mod += (
                    0.5 * (float(hm.get("hp_pct", 0.0)) + (float(hm.get("hp_pct_3star", 0.0)) if u.star >= 3 else 0.0))
                    + 0.5
                    * (
                        float(hm.get("atk_pct", 0.0))
                        + (float(hm.get("atk_pct_2star", 0.0)) if u.star >= 2 else 0.0)
                        + (float(hm.get("atk_pct_3star", 0.0)) if u.star >= 3 else 0.0)
                    )
                    + 0.35 * (float(hm.get("shield_pct", 0.0)) + (float(hm.get("shield_pct_3star", 0.0)) if u.star >= 3 else 0.0))
                )
            if bot.synergy_card_modifiers:
                u_syns = set(udef.synergies) | set(self.match_bonus_synergies.get(u.unit_id, [])) | set(u.bonus_synergies)
                for sid in u_syns:
                    sm = bot.synergy_card_modifiers.get(sid)
                    if isinstance(sm, dict):
                        u_mod += (
                            0.5 * float(sm.get("hp_pct", 0.0))
                            + 0.5 * float(sm.get("atk_pct", 0.0))
                            + 0.25 * float(sm.get("aspd_pct", 0.0))
                            + 0.35 * float(sm.get("shield_pct", 0.0))
                        )
            base += (u.star ** 1.95) * (1.0 + 0.5 * udef.cost) * (1.0 + 0.15 * len(u.items)) * max(0.25, u_mod)
        syn_counts = compute_active_synergies(
            bot.board,
            self.config,
            self.match_bonus_synergies,
            extra_synergy_counts=get_commander_extra_synergies(bot.commander_state),
        )
        active_synergy_tiers = sum(
            sum(1 for t in s.thresholds if syn_counts.get(s.id, 0) >= t)
            for s in self.config.synergies
        )
        stack_mult = (
            1.0
            + 0.08 * sum(int(u.alice_stacks) + int(u.ling_duel_stacks) for u in bot.board)
            + 0.15 * sum(1 for u in bot.board if u.shadow_empowered)
        )
        syn_mult = 1.0 + 0.08 * active_synergy_tiers
        hp_b, atk_b, aspd_b = self.get_bot_combat_buffs(bot, round_num)
        ls_b = float(getattr(bot, "team_lifesteal_bonus_pct", 0.0))
        sh_b = float(getattr(bot, "team_shield_bonus_pct", 0.0))
        emb = self.get_bot_emblem_cfg(bot)
        emb_mult = 1.0
        if emb:
            emb_mult += (
                float(emb.get("dmg_inc_pct", 0.0))
                + float(emb.get("dmg_red_pct", 0.0))
                + float(emb.get("hp_pct", 0.0))
                + float(emb.get("aspd_pct", 0.0)) * 0.5
                + float(emb.get("crit_chance", 0.0)) * 0.5
                + float(emb.get("lifesteal_pct", 0.0)) * 0.5
                + (0.02 if float(emb.get("hp_regen_per_sec", 0.0)) > 0.0 else 0.0)
            )
        fc = self.config.raw.get("lobby_bots", {}).get("fast_combat", {})
        sh_w = float(fc.get("shield_weight", 0.6))
        aspd_w = float(fc.get("aspd_weight", 0.5))
        ls_w = float(fc.get("lifesteal_weight", 0.4))
        noise_lo = float(fc.get("strength_noise_low", 0.9))
        noise_hi = float(fc.get("strength_noise_high", 1.1))
        buff = (1.0 + atk_b) * (1.0 + hp_b + sh_b * sh_w) * (1.0 + aspd_b * aspd_w + ls_b * ls_w) * emb_mult
        use_rng = rng_override if rng_override is not None else self.rng
        return base * syn_mult * stack_mult * buff * use_rng.uniform(noise_lo, noise_hi)

    def resolve_bot_pairs_outcome(
        self,
        bot_pairs: List[Tuple[BotPlayer, BotPlayer]],
        ghost_bot: Optional[BotPlayer],
        round_num: int,
        pool_remaining: Dict[str, int],
    ) -> None:
        """Resolve paired bot-vs-bot (and optional ghost) PvP matches (skipping PvE Creep & Go Go Box rounds)."""
        if round_num < 2 or round_num in self._creep_round_indices or round_num in self._box_round_indices:
            return
        base_dmg = _round_base_damage(round_num, self.config)
        fast_mode = get_fast_bot_combat(self.config)
        use_spatial_bvb = (not fast_mode) and bool(self.config.feature_flags.use_spatial_combat)
        fc = self.config.raw.get("lobby_bots", {}).get("fast_combat", {})
        surv_min = float(fc.get("survivor_frac_min", 0.40))
        surv_max = float(fc.get("survivor_frac_max", 0.80))
        surv_base = float(fc.get("survivor_frac_base", 0.42))
        surv_factor = float(fc.get("survivor_damage_factor", 0.45))

        def _resolve_bvb_fight(b1: BotPlayer, b2: BotPlayer) -> Tuple[bool, int, int, int, float, float, int, int]:
            """Return (b1_won, b1_dmg, b2_dmg, b1_cast_res, b1_cmd_dmg, b2_cmd_dmg, b1_kills, b2_kills)."""
            local_rng = random.Random(self.rng.randint(0, 10**9))
            if use_spatial_bvb:
                hp1, atk1, aspd1 = self.get_bot_combat_buffs(b1, round_num)
                hp2, atk2, aspd2 = self.get_bot_combat_buffs(b2, round_num)
                c1 = build_commander_combat_cfg(self._commander_map.get(b1.commander_id, {}), b1) if self.config.feature_flags.use_commanders else {}
                c2 = build_commander_combat_cfg(self._commander_map.get(b2.commander_id, {}), b2) if self.config.feature_flags.use_commanders else {}
                res = resolve_spatial_combat_detailed(
                    player_board=b1.board,
                    opponent_board=b2.board,
                    round_num=round_num,
                    config=self.config,
                    rng=local_rng,
                    match_bonus_synergies=self.match_bonus_synergies,
                    player_hp_buff=hp1,
                    player_atk_buff=atk1,
                    player_aspd_buff=aspd1,
                    opponent_hp_buff=hp2,
                    opponent_atk_buff=atk2,
                    opponent_aspd_buff=aspd2,
                    player_echo_energy=b1.echo_energy,
                    opponent_echo_energy=b2.echo_energy,
                    player_cmd_cfg=c1,
                    opponent_cmd_cfg=c2,
                    player_emblem_cfg=self.get_bot_emblem_cfg(b1),
                    opponent_emblem_cfg=self.get_bot_emblem_cfg(b2),
                    player_lifesteal_buff=float(getattr(b1, "team_lifesteal_bonus_pct", 0.0)),
                    player_shield_buff=float(getattr(b1, "team_shield_bonus_pct", 0.0)),
                    opponent_lifesteal_buff=float(getattr(b2, "team_lifesteal_bonus_pct", 0.0)),
                    opponent_shield_buff=float(getattr(b2, "team_shield_bonus_pct", 0.0)),
                    player_hero_card_mods=b1.hero_card_modifiers,
                    opponent_hero_card_mods=b2.hero_card_modifiers,
                    player_synergy_card_mods=b1.synergy_card_modifiers,
                    opponent_synergy_card_mods=b2.synergy_card_modifiers,
                )
                return (
                    bool(res["player_won"]),
                    int(res["player_damage"]),
                    int(res["opponent_damage"]),
                    int(res.get("player_cast_resource", 0)),
                    float(res.get("player_commander_dmg", 0.0)),
                    float(res.get("opponent_commander_dmg", 0.0)),
                    int(res.get("player_enemy_kills", 0)),
                    int(res.get("opponent_enemy_kills", 0)),
                )
            p1 = self._bot_strength(b1, round_num, rng_override=local_rng)
            p2 = self._bot_strength(b2, round_num, rng_override=local_rng)
            b1_won = p1 >= p2
            winner, loser = (b1, b2) if b1_won else (b2, b1)
            win_p, lose_p = (p1, p2) if b1_won else (p2, p1)
            margin = max(0.0, min(1.0, (win_p - lose_p) / max(1.0, win_p)))
            surv_frac = min(surv_max, max(surv_min, surv_base + surv_factor * margin))
            surv_stars = max(1, int(round(sum(u.star for u in winner.board) * surv_frac)))
            dmg_val = base_dmg + surv_stars
            w_cmd = self._commander_map.get(winner.commander_id, {}) if self.config.feature_flags.use_commanders else {}
            l_cmd = self._commander_map.get(loser.commander_id, {}) if self.config.feature_flags.use_commanders else {}
            w_cdmg = 420.0 * round_num if str(w_cmd.get("skill_type", "")) == "combat_hologram_laser" else 0.0
            l_cdmg = 280.0 * round_num if str(l_cmd.get("skill_type", "")) == "combat_hologram_laser" else 0.0
            if b1_won:
                return True, 0, dmg_val, max(2, len(b1.board) * 2), w_cdmg, l_cdmg, len(b2.board), max(0, len(b1.board) // 2)
            return False, dmg_val, 0, max(1, len(b1.board)), l_cdmg, w_cdmg, max(0, len(b2.board) // 2), len(b1.board)

        for b1, b2 in bot_pairs:
            if not b1.alive or not b2.alive:
                continue
            b1_won, b1_dmg, b2_dmg, b1_cr, b1_cdmg, b2_cdmg, b1_k, b2_k = _resolve_bvb_fight(b1, b2)
            winner, loser = (b1, b2) if b1_won else (b2, b1)
            w_cdmg, l_cdmg = (b1_cdmg, b2_cdmg) if b1_won else (b2_cdmg, b1_cdmg)
            w_k, l_k = (b1_k, b2_k) if b1_won else (b2_k, b1_k)
            loser_dmg = b2_dmg if b1_won else b1_dmg
            self.record_bot_pvp_result(winner, won=True, round_num=round_num)
            self.record_bot_pvp_result(loser, won=False, round_num=round_num)
            # Bot-vs-bot post-combat commander & synergy economy parity
            self.apply_bot_post_combat_synergies(winner, cast_resource=b1_cr if b1_won else max(2, len(winner.board) * 2))
            self.apply_bot_post_combat_synergies(loser, cast_resource=max(1, len(loser.board)))
            if self.config.feature_flags.use_commanders:
                w_cmd = self._commander_map.get(winner.commander_id, {})
                l_cmd = self._commander_map.get(loser.commander_id, {})
                on_commander_post_combat(
                    w_cmd, winner, round_num, loser.board, w_cdmg, w_k, self.config, self.rng,
                    won=True, is_creep_round=False,
                )
                on_commander_post_combat(
                    l_cmd, loser, round_num, winner.board, l_cdmg, l_k, self.config, self.rng,
                    won=False, is_creep_round=False,
                )
            self.damage_bot(loser, loser_dmg, pool_remaining)

        if ghost_bot is not None and ghost_bot.alive:
            other_alive = [b for b in self.bots if b.alive and b is not ghost_bot]
            if other_alive:
                ghost_ref = self.rng.choice(other_alive)
                ghost_won, g_dmg, _, g_cr, g_cdmg, _, g_k, _ = _resolve_bvb_fight(ghost_bot, ghost_ref)
                self.record_bot_pvp_result(ghost_bot, won=ghost_won, round_num=round_num)
                self.apply_bot_post_combat_synergies(ghost_bot, cast_resource=g_cr)
                if self.config.feature_flags.use_commanders:
                    g_cmd = self._commander_map.get(ghost_bot.commander_id, {})
                    on_commander_post_combat(
                        g_cmd, ghost_bot, round_num, ghost_ref.board, g_cdmg, g_k, self.config, self.rng,
                        won=ghost_won, is_creep_round=False,
                    )
                if not ghost_won and g_dmg > 0:
                    self.damage_bot(ghost_bot, g_dmg, pool_remaining)

    def apply_bot_round_outcome(self, round_num: int, pool_remaining: Dict[str, int]) -> None:
        """Legacy helper: pair remaining alive bots and resolve bot-vs-bot attrition."""
        alive_list = [b for b in self.bots if b.alive]
        if len(alive_list) <= 1 or round_num < 2:
            return
        self.rng.shuffle(alive_list)
        pairs = [(alive_list[i], alive_list[i + 1]) for i in range(0, len(alive_list) - 1, 2)]
        ghost = alive_list[-1] if len(alive_list) % 2 == 1 else None
        self.resolve_bot_pairs_outcome(pairs, ghost, round_num, pool_remaining)

    def resolve_gogo_box_round(
        self,
        round_num: int,
        player_hp: int,
        pool_remaining: Dict[str, int],
    ) -> Dict[str, Any]:
        """Run lowest-HP-first exclusive Go Go Box draft for a stage-end box round."""
        box_cfg = self.config.board.get("gogo_box_rounds", {}).get("stages", {})
        stage_spec = next(
            (v for v in box_cfg.values() if isinstance(v, dict) and int(v.get("round_index", -1)) == round_num),
            None,
        )
        if stage_spec is None:
            return {"active": False}

        options: List[Dict[str, Any]] = []
        for _ in range(int(stage_spec.get("random_equipment", 0))):
            options.append({"kind": "equipment"})
        for _ in range(int(stage_spec.get("random_crystals", 0))):
            options.append({"kind": "crystal"})
        for _ in range(int(stage_spec.get("capacity_plus_1", 0))):
            options.append({"kind": "capacity"})
        hero_spec = stage_spec.get("heroes", {})
        hero_costs = hero_spec.get("costs", [3, 4])
        for _ in range(int(hero_spec.get("count", 0))):
            cands = [
                u.id
                for u in self.config.units
                if u.shop_rollable and u.cost in hero_costs and pool_remaining.get(u.id, 0) > 0
            ]
            if cands:
                uid = self.rng.choice(cands)
                pool_remaining[uid] -= 1
                options.append({"kind": "hero", "unit_id": uid})

        self.rng.shuffle(options)
        participants: List[Tuple[int, str]] = [(player_hp, "agent")] + [
            (b.hp, b.bot_id) for b in self.bots if b.alive
        ]
        participants.sort(key=lambda x: x[0])

        agent_pick: Optional[Dict[str, Any]] = None
        for _, pid in participants:
            if not options:
                break
            if pid == "agent":
                pref_order = {"capacity": 0, "crystal": 1, "equipment": 2, "hero": 3}
                best_idx = min(range(len(options)), key=lambda i: pref_order.get(options[i]["kind"], 9))
                agent_pick = options.pop(best_idx)
            else:
                bot = next((b for b in self.bots if b.bot_id == pid), None)
                pref_order = {"capacity": 0, "crystal": 1, "equipment": 2, "hero": 3}
                best_idx = min(range(len(options)), key=lambda i: pref_order.get(options[i]["kind"], 9))
                picked = options.pop(best_idx)
                if picked["kind"] == "hero":
                    uid = picked["unit_id"]
                    if bot is not None and len(bot.board) < (bot.level + bot.bonus_capacity):
                        bot.board.append(UnitInstance(unit_id=uid, star=1))
                        self._try_merge_bot(bot, pool_remaining=pool_remaining)
                    else:
                        pool_remaining[uid] = pool_remaining.get(uid, 0) + 1
                elif picked["kind"] == "capacity":
                    if bot is not None:
                        bot.bonus_capacity += 1
                elif picked["kind"] == "equipment":
                    if bot is not None:
                        use_bag = (self.bot_policy_fn is not None or self.bot_policy_batch_fn is not None) or (bot.bot_style in ("smart_reroll", "meta_comp"))
                        self._grant_bot_items(bot, 1, use_bag=use_bag)
                elif picked["kind"] == "crystal":
                    if bot is not None:
                        self._grant_bot_crystals(bot, 1)

        for rem in options:
            if rem["kind"] == "hero":
                uid = rem["unit_id"]
                pool_remaining[uid] = pool_remaining.get(uid, 0) + 1

        return {
            "active": True,
            "draft_order": [p[1] for p in participants],
            "agent_pick": agent_pick,
        }

    def sample_opponent_board(self, round_num: int) -> List[UnitInstance]:
        """Return an alive bot's board (or fallback unit list) for combat."""
        alive_bots = [b for b in self.bots if b.alive and len(b.board) > 0]
        if alive_bots:
            return list(self.rng.choice(alive_bots).board)
        return [UnitInstance(unit_id=self.config.units[0].id, star=1)]
