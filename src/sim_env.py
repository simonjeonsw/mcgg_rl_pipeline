"""Config-driven MCGG simulation environment v2 (Gymnasium-compatible).

All economy, pool, role, synergy, combat, and reward parameters are read
from `MCGGConfig` loaded from `configs/mcgg_config.json`.
"""

from __future__ import annotations

import math
import random
from typing import Any, Dict, List, Optional, Set, Tuple

try:
    import numpy as np  # type: ignore
except ImportError:  # pragma: no cover
    np = None

try:
    import gymnasium as gym  # type: ignore
    from gymnasium import spaces  # type: ignore
except ImportError:  # pragma: no cover
    gym = None
    spaces = None

from src.card_engine import (
    apply_card_effect,
    consume_reroll_payment,
    get_effective_max_interest,
    on_card_round_start,
    roll_card_offers,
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
    update_commander_progress,
)
from src.config_loader import MCGGConfig, UnitDef, load_config
from src.rl_utils import resolve_commander_pool
from src.lobby_bots import BotPlayer, LobbyManager
from src.state_schema import (
    GameState,
    UnitInstance,
    apply_team_formation,
    can_buy_and_merge,
    compute_active_synergies,
    encode_observation,
    encode_observation_np,
    get_action_layout,
    get_action_space_size,
    get_commander_extra_synergies,
    get_merge_count_for_unit,
    get_observation_layout,
    get_observation_size,
    legal_action_mask,
    release_unit_to_pool,
    select_optimal_item_target,
)


_BaseEnv = gym.Env if gym is not None else object


class MCGGSimEnv(_BaseEnv):
    """Auto-chess economy, board, 8-player lobby, and spatial combat simulator."""

    metadata = {"render_modes": ["human"]}

    def __init__(
        self,
        config: Optional[MCGGConfig] = None,
        config_path: Optional[str] = None,
        seed: Optional[int] = None,
        obs_noise_dropout_prob: Optional[float] = None,
        structured_obs_dropout: Optional[float] = None,
        aux_reward_scale: float = 1.0,
        commander_sampling_weights: Optional[Dict[str, float]] = None,
        cv_episode_dropout_prob: Optional[float] = None,
    ) -> None:
        if gym is not None:
            super().__init__()
        self.config = config if config is not None else load_config(config_path)
        self._rng = random.Random(seed)
        self.unit_map: Dict[str, UnitDef] = self.config.unit_by_id
        self.action_n = get_action_space_size(self.config)
        self.obs_n = get_observation_size(self.config)
        tr_cfg = self.config.raw.get("training", {})
        cfg_noise = float(tr_cfg.get("obs_noise_dropout_prob", 0.0))
        self.obs_noise_dropout_prob: float = (
            max(0.0, min(0.5, float(obs_noise_dropout_prob)))
            if obs_noise_dropout_prob is not None
            else max(0.0, min(0.5, cfg_noise))
        )
        cfg_struct_drop = float(tr_cfg.get("structured_obs_dropout", 0.0))
        self.structured_obs_dropout: float = (
            max(0.0, min(1.0, float(structured_obs_dropout)))
            if structured_obs_dropout is not None
            else max(0.0, min(1.0, cfg_struct_drop))
        )
        self.aux_reward_scale: float = max(0.0, min(1.0, float(aux_reward_scale)))
        self.commander_sampling_weights: Optional[Dict[str, float]] = (
            dict(commander_sampling_weights) if commander_sampling_weights else None
        )
        cfg_cv_ep_drop = float(tr_cfg.get("cv_episode_dropout_prob", 0.0))
        self.cv_episode_dropout_prob: float = (
            max(0.0, min(1.0, float(cv_episode_dropout_prob)))
            if cv_episode_dropout_prob is not None
            else max(0.0, min(1.0, cfg_cv_ep_drop))
        )
        self._episode_cv_occluded: bool = False
        self._obs_buf: Any = np.zeros(self.obs_n, dtype=np.float32) if np is not None else None
        self._obs_layout_cache: Dict[str, Any] = get_observation_layout(self.config)

        if spaces is not None and np is not None:
            self.action_space = spaces.Discrete(self.action_n)
            self.observation_space = spaces.Box(
                low=0.0, high=1.0, shape=(self.obs_n,), dtype=np.float32
            )

        self.state: Optional[GameState] = None
        self._raw_units_by_id: Dict[str, Dict[str, Any]] = {
            str(u["id"]): u for u in self.config.raw.get("units", [])
        }
        self._item_archetypes: Dict[str, Dict[str, Any]] = {
            str(it["id"]): it for it in self.config.raw.get("item_archetypes", [])
        }
        for ex_it in self.config.raw.get("exclusive_items", []):
            self._item_archetypes[str(ex_it["id"])] = ex_it
        self._random_item_ids: List[str] = [str(it["id"]) for it in self.config.raw.get("item_archetypes", [])]
        self._battle_spells_by_elem: Dict[str, List[str]] = {}
        for ex_it in self.config.raw.get("exclusive_items", []):
            if ex_it.get("special_tag") == "battle_spell":
                elem = str(ex_it.get("element", "fire"))
                self._battle_spells_by_elem.setdefault(elem, []).append(str(ex_it["id"]))
        self._match_element: str = "fire"
        self._crystal_excluded: set[str] = set(
            str(s) for s in self.config.board.get("crystal_excluded_synergies", ["mistbender", "shadeweaver", "frostrider", "scavenger", "phasewarper"])
        )
        self._card_effects: Dict[str, Dict[str, Any]] = dict(
            self.config.raw.get("card_effect_archetypes", {})
        )
        self._creep_round_indices: Dict[int, Dict[str, Any]] = {
            int(v["round_index"]): v
            for v in self.config.board.get("creep_rounds", {}).values()
            if isinstance(v, dict) and "round_index" in v
        }
        self._box_round_indices: set[int] = {
            int(v["round_index"])
            for v in self.config.board.get("gogo_box_rounds", {}).get("stages", {}).values()
            if isinstance(v, dict) and "round_index" in v
        }
        self._card_round_indices: set[int] = {
            int(r["round_index"])
            for r in self.config.board.get("gogo_card_rounds", {}).get("rounds", [])
            if isinstance(r, dict) and "round_index" in r
        }
        self._card_round_rarities: Dict[int, str] = {}
        self._crystal_grant_rounds: set[int] = {
            int(x) for x in self.config.board.get("choice_crystal_grant_rounds", [5, 12, 19])
        }
        self._commander_map: Dict[str, Dict[str, Any]] = {
            str(c["id"]): c for c in self.config.raw.get("commander_archetypes", [])
        }
        emblem_list = self.config.raw.get("emblem_archetypes") or self.config.raw.get("commander_emblems", [])
        self._emblem_map: Dict[str, Dict[str, Any]] = {
            str(e["id"]): e for e in emblem_list if isinstance(e, dict) and e.get("id")
        }
        self.lobby = LobbyManager(self.config, self._rng) if self.config.feature_flags.use_lobby_bots else None
        self._next_pairing: Optional[Dict[str, Any]] = None

    def current_action_mask(self) -> List[int]:
        """Return current legal action mask (used by MaskablePPO ActionMasker)."""
        if self.state is None:
            return [1] + [0] * (self.action_n - 1)
        return legal_action_mask(self.state, self.config)

    def set_aux_reward_scale(self, scale: float) -> None:
        """Dynamically adjust non-terminal auxiliary shaping weight (for Stage-2 reward annealing)."""
        self.aux_reward_scale = max(0.0, min(1.0, float(scale)))

    def set_commander_sampling_weights(self, weights: Optional[Dict[str, float]]) -> None:
        """Dynamically update adaptive commander sampling weights across vectorized environments."""
        self.commander_sampling_weights = dict(weights) if weights else None

    def set_self_play_policy(
        self,
        policy_fn: Optional[Callable[[List[float], List[int]], int]],
        ratio: float = 1.0,
        batch_policy_fn: Optional[Callable[[Any, Any], List[int]]] = None,
    ) -> None:
        """Bind single and/or batched self-play policy functions onto the active lobby manager."""
        if self.lobby is None:
            raise RuntimeError("Cannot set self-play policy when feature_flags.use_lobby_bots is disabled.")
        self.lobby.bot_policy_fn = policy_fn
        self.lobby.bot_policy_batch_fn = batch_policy_fn
        self.lobby.self_play_bot_ratio = max(0.0, min(1.0, float(ratio)))

    def _apply_obs_noise(self, vec: List[float]) -> List[float]:
        """Optionally drop/perturb minor slot & structured CV-occluded channels for Sim-to-Real robustness."""
        p = self.obs_noise_dropout_prob
        s_drop = self.structured_obs_dropout
        if p <= 0.0 and s_drop <= 0.0:
            return vec
        noisy = list(vec)
        obs_layout = self._obs_layout_cache
        if p > 0.0:
            # Lightly perturb base continuous HUD scalars (gold/hp/xp) with small probability
            for idx in (1, 2, 4):
                if self._rng.random() < p:
                    noisy[idx] = max(0.0, min(1.0, noisy[idx] + self._rng.uniform(-0.02, 0.02)))
            # Randomly perturb minor slot auxiliary features (pool_remaining_norm) simulating OCR jitter
            for off, n_slots, s_dim in (
                (obs_layout["shop_offset"], obs_layout["shop_slots"], obs_layout["shop_slot_dim"]),
                (obs_layout["bench_offset"], obs_layout["bench_size"], obs_layout["bench_slot_dim"]),
                (obs_layout["board_offset"], obs_layout["max_board_slots"], obs_layout["board_slot_dim"]),
            ):
                for s in range(n_slots):
                    base = off + s * s_dim
                    if noisy[base] > 0.5 and self._rng.random() < p:
                        noisy[base + 4] = max(0.0, min(1.0, noisy[base + 4] + self._rng.uniform(-0.08, 0.08)))
        if s_drop > 0.0:
            # Structured Sim-to-Real CV dropout: mask exact hidden pool counts and opponent scouting channels
            if self._rng.random() < s_drop:
                for off, n_slots, s_dim in (
                    (obs_layout["shop_offset"], obs_layout["shop_slots"], obs_layout["shop_slot_dim"]),
                    (obs_layout["bench_offset"], obs_layout["bench_size"], obs_layout["bench_slot_dim"]),
                    (obs_layout["board_offset"], obs_layout["max_board_slots"], obs_layout["board_slot_dim"]),
                ):
                    for s in range(n_slots):
                        base = off + s * s_dim
                        if noisy[base] > 0.5:
                            noisy[base + 4] = 0.5
            lobby_off = int(obs_layout.get("lobby_offset", -1))
            lobby_dim = int(obs_layout.get("lobby_dim", 0))
            if lobby_off >= 0 and lobby_dim >= 5 and self._rng.random() < s_drop:
                # Keep alive_norm (lobby_off + 0); neutralize scouting channels (threat/assn/star/size)
                noisy[lobby_off + 1] = 0.0
                noisy[lobby_off + 2] = 0.0
                noisy[lobby_off + 3] = 0.5
                noisy[lobby_off + 4] = 0.5
        return noisy

    def _apply_cv_occlusion_mask(self, arr: Any) -> None:
        """Deterministically mask hidden pool counts and opponent scouting channels in-place."""
        obs_layout = self._obs_layout_cache
        for off, n_slots, s_dim in (
            (obs_layout["shop_offset"], obs_layout["shop_slots"], obs_layout["shop_slot_dim"]),
            (obs_layout["bench_offset"], obs_layout["bench_size"], obs_layout["bench_slot_dim"]),
            (obs_layout["board_offset"], obs_layout["max_board_slots"], obs_layout["board_slot_dim"]),
        ):
            for s in range(n_slots):
                base = off + s * s_dim
                if arr[base] > 0.5:
                    arr[base + 4] = 0.5
        lobby_off = int(obs_layout.get("lobby_offset", -1))
        lobby_dim = int(obs_layout.get("lobby_dim", 0))
        if lobby_off >= 0 and lobby_dim >= 5:
            arr[lobby_off + 1] = 0.0
            arr[lobby_off + 2] = 0.0
            arr[lobby_off + 3] = 0.5
            arr[lobby_off + 4] = 0.5

    def _to_obs_array(self, vec: List[float]) -> Any:
        out = self._apply_obs_noise(vec)
        if self._episode_cv_occluded:
            out = list(out)
            self._apply_cv_occlusion_mask(out)
        if np is not None:
            return np.asarray(out, dtype=np.float32)
        return out

    def _encode_state_obs(self, state: GameState) -> Any:
        """Zero-drift fast observation encoding reusing self._obs_buf (returns isolated copy)."""
        if np is not None and self._obs_buf is not None:
            arr = encode_observation_np(state, self.config, out=self._obs_buf)
            p = self.obs_noise_dropout_prob
            s_drop = self.structured_obs_dropout
            if p > 0.0 or s_drop > 0.0:
                noisy = self._apply_obs_noise(arr.tolist())
                arr = np.asarray(noisy, dtype=np.float32)
                if self._episode_cv_occluded:
                    self._apply_cv_occlusion_mask(arr)
                return arr
            if self._episode_cv_occluded:
                self._apply_cv_occlusion_mask(arr)
            return arr.copy()
        return self._to_obs_array(encode_observation(state, self.config))

    def _init_pool(self) -> Dict[str, int]:
        pool: Dict[str, int] = {}
        for u in self.config.units:
            pool[u.id] = int(self.config.pool_sizes_by_cost.get(u.cost, 10))
        return pool

    def _get_owned_3star_ids(self, state: GameState) -> Set[str]:
        return {u.unit_id for u in state.board if u.star >= 3} | {
            u.unit_id for u in state.bench if u is not None and u.star >= 3
        }

    def _roll_shop(
        self,
        level: int,
        pool: Dict[str, int],
        exclude_unit_ids: Optional[Set[str]] = None,
    ) -> List[Optional[str]]:
        shop_slots = int(self.config.economy["shop_slots"])
        odds = self.config.shop_odds_by_level.get(
            level, self.config.shop_odds_by_level[max(self.config.shop_odds_by_level.keys())]
        )
        costs = sorted(odds.keys())
        weights = [odds[c] for c in costs]
        excl = exclude_unit_ids or set()

        result: List[Optional[str]] = []
        for _ in range(shop_slots):
            chosen_cost = self._rng.choices(costs, weights=weights, k=1)[0]
            candidates = [
                u.id
                for u in self.config.units
                if u.shop_rollable and u.cost == chosen_cost and pool.get(u.id, 0) > 0 and u.id not in excl
            ]
            if not candidates:
                candidates = [
                    u.id
                    for u in self.config.units
                    if u.shop_rollable and pool.get(u.id, 0) > 0 and u.id not in excl
                ]
            if not candidates:
                result.append(None)
                continue
            cand_weights = [pool[uid] for uid in candidates]
            picked = self._rng.choices(candidates, weights=cand_weights, k=1)[0]
            pool[picked] -= 1
            result.append(picked)
        return result

    def _return_shop_to_pool(self, shop: List[Optional[str]], pool: Dict[str, int]) -> None:
        for uid in shop:
            if uid is not None and uid in pool:
                pool[uid] += 1

    def _merge_count_for_unit(self, unit_id: str) -> int:
        return get_merge_count_for_unit(unit_id, self.config)

    def _assign_board_slot_coord(self, state: GameState, inst: UnitInstance) -> None:
        """Assign an explicit unoccupied (row, col) on player's 7x3 half-board when deploying."""
        cols = int(self.config.board.get("cols", 7))
        occupied = {
            (u.row, u.col)
            for u in state.board
            if u is not inst and 0 <= u.row <= 2 and 0 <= u.col < cols
        }
        if 0 <= inst.row <= 2 and 0 <= inst.col < cols and (inst.row, inst.col) not in occupied:
            return
        raw_u = self._raw_units_by_id.get(inst.unit_id, {})
        row_pref = {"Front Row": 2, "Mid Row": 1, "Back Row": 0}
        pref_r = row_pref.get(raw_u.get("row_position", "Front Row"), 2)
        row_order = [pref_r] + [r for r in (2, 1, 0) if r != pref_r]
        col_order = [3, 2, 4, 1, 5, 0, 6]
        for r in row_order:
            for c in col_order:
                if c < cols and (r, c) not in occupied:
                    inst.row = r
                    inst.col = c
                    return
        inst.row = pref_r
        inst.col = len(state.board) % max(1, cols)

    def _toggle_unit_board_row(self, state: GameState, board_idx: int) -> None:
        """Toggle a deployed unit between Front Row (2) and Back Row (0), keeping coordinates collision-free."""
        if board_idx < 0 or board_idx >= len(state.board):
            return
        inst = state.board[board_idx]
        cols = int(self.config.board.get("cols", 7))
        if not (0 <= inst.row <= 2 and 0 <= inst.col < cols):
            self._assign_board_slot_coord(state, inst)
        target_row = 0 if inst.row == 2 else 2
        occupied = {
            (u.row, u.col): u
            for u in state.board
            if u is not inst and 0 <= u.row <= 2 and 0 <= u.col < cols
        }
        col_order = sorted(range(cols), key=lambda c: (abs(c - inst.col), c))
        for c in col_order:
            if (target_row, c) not in occupied:
                inst.row = target_row
                inst.col = c
                return
        # If target_row is completely full, swap with the unit at (target_row, inst.col)
        other = occupied.get((target_row, inst.col))
        if other is not None:
            other.row, other.col = inst.row, inst.col
            inst.row = target_row

    def _select_role_aware_item_target(self, item_id: str, eligible_units: List[UnitInstance]) -> UnitInstance:
        """Select optimal board unit via shared unit-value carry-stacking selector."""
        return select_optimal_item_target(item_id, eligible_units, self.config, self._item_archetypes)

    def _refresh_scouting_state(self, state: GameState) -> None:
        """Pre-pair upcoming round and populate opponent/lobby scouting features on GameState."""
        if self.lobby is None:
            self._next_pairing = None
            state.next_opponent_id = ""
            state.lobby_assassin_threat_ratio = 0.0
            state.next_opp_assassin_count = 0
            state.next_opp_avg_star = 0.0
            state.next_opp_board_size = 0
            return
        self._next_pairing = self.lobby.pair_round()
        summary = self.lobby.compute_scouting_summary(self._next_pairing.get("agent_opponent"))
        state.next_opponent_id = str(summary["next_opponent_id"])
        state.lobby_assassin_threat_ratio = float(summary["lobby_assassin_threat_ratio"])
        state.next_opp_assassin_count = int(summary["next_opp_assassin_count"])
        state.next_opp_avg_star = float(summary["next_opp_avg_star"])
        state.next_opp_board_size = int(summary["next_opp_board_size"])

    def _apply_post_combat_synergy_economies(self, state: GameState, player_cast_resource: int) -> None:
        """Apply config-driven cast_resource_economy (e.g. Mistbender) and echo_milestones (e.g. Echomancer)."""
        if not self.config.feature_flags.use_synergies:
            return
        syn_counts = compute_active_synergies(state.board, self.config, state.match_bonus_synergies)
        for sdef in self.config.synergies:
            cnt = syn_counts.get(sdef.id, 0)
            reached = [t for t in sdef.thresholds if cnt >= t]
            if not reached:
                continue
            tm = sdef.tier_modifiers.get(str(max(reached)), {})
            cre = tm.get("cast_resource_economy")
            if isinstance(cre, dict) and player_cast_resource > 0:
                max_per = int(cre.get("max_per_round", 60))
                storage_lim = int(cre.get("storage_limit", 99))
                threshold = max(1, int(cre.get("gold_threshold", 15)))
                gold_rew = int(cre.get("gold_reward", 2))
                state.spirit_sand = min(storage_lim, state.spirit_sand + min(max_per, player_cast_resource))
                while state.spirit_sand >= threshold:
                    state.spirit_sand -= threshold
                    state.gold += gold_rew

            if "echo_gain_base" in tm:
                gain = int(tm.get("echo_gain_base", 0)) + int(tm.get("echo_gain_per_ally", 0)) * len(state.board)
                state.echo_energy = min(999, state.echo_energy + gain)
                if "tier10_instant_gold" in tm and not state.commander_state.get("echo_tier10_claimed", False):
                    state.commander_state["echo_tier10_claimed"] = True
                    state.gold += int(tm.get("tier10_instant_gold", 45))
                if "tier10_gold_per_round" in tm:
                    state.gold += int(tm.get("tier10_gold_per_round", 10))
                milestones = (sdef.special_mechanics or {}).get("echo_milestones", {})
                for m_str, m_cfg in sorted(milestones.items(), key=lambda kv: int(kv[0])):
                    m_val = int(m_str)
                    if state.echo_energy >= m_val and m_val not in state.echo_milestones_claimed and isinstance(m_cfg, dict):
                        state.echo_milestones_claimed.append(m_val)
                        state.gold += int(m_cfg.get("gold", 0))
                        free_items = int(m_cfg.get("free_items", 0))
                        if free_items > 0:
                            self._grant_random_items(state, free_items)

    def _return_items_to_bag(self, state: GameState, items: List[str]) -> None:
        bag_cap = int(self.config.board.get("item_bag_size", 6))
        for it in items:
            if len(state.item_bag) < bag_cap:
                state.item_bag.append(it)

    def _try_merge_units(
        self,
        state: GameState,
        extra_unit: Optional[UnitInstance] = None,
    ) -> float:
        """Merge matching units (supporting full-bench auto-merge via `extra_unit`). Return shaping reward."""
        merge_reward = 0.0
        rewards = self.config.rewards
        max_items = int(self.config.board.get("max_items_per_unit", 3))
        pending_extra: Optional[UnitInstance] = extra_unit

        merged = True
        while merged:
            merged = False
            by_key: Dict[Tuple[str, int], List[Tuple[str, int]]] = {}
            for idx, inst in enumerate(state.board):
                if inst.star < 3:
                    by_key.setdefault((inst.unit_id, inst.star), []).append(("board", idx))
            for idx, inst in enumerate(state.bench):
                if inst is not None and inst.star < 3:
                    by_key.setdefault((inst.unit_id, inst.star), []).append(("bench", idx))
            if pending_extra is not None and pending_extra.star < 3:
                by_key.setdefault((pending_extra.unit_id, pending_extra.star), []).append(("extra", 0))

            for (uid, star), locs in by_key.items():
                merge_count = self._merge_count_for_unit(uid)
                if len(locs) >= merge_count:
                    # Prefer keeping board unit first, then bench unit; always consume ("extra", 0) if present
                    extra_locs = [loc for loc in locs if loc[0] == "extra"]
                    non_extra = [loc for loc in locs if loc[0] != "extra"]
                    if not non_extra:
                        continue
                    keep_loc = non_extra[0]
                    consume_locs = extra_locs + non_extra[1 : merge_count - len(extra_locs)]
                    consume_locs = consume_locs[: merge_count - 1]

                    keep_unit = (
                        state.board[keep_loc[1]]
                        if keep_loc[0] == "board"
                        else state.bench[keep_loc[1]]
                    )
                    if keep_unit is None:
                        continue

                    new_star = star + 1
                    keep_unit.star = new_star

                    # Transfer items and bonus_synergies from consumed copies
                    overflow_items: List[str] = []
                    for loc_type, idx in consume_locs:
                        if loc_type == "board":
                            consumed = state.board[idx]
                        elif loc_type == "bench":
                            consumed = state.bench[idx]
                        else:
                            consumed = pending_extra
                            pending_extra = None
                        if consumed is not None:
                            for it in consumed.items:
                                if len(keep_unit.items) < max_items:
                                    keep_unit.items.append(it)
                                else:
                                    overflow_items.append(it)
                            for syn in consumed.bonus_synergies:
                                if syn not in keep_unit.bonus_synergies:
                                    keep_unit.bonus_synergies.append(syn)
                            keep_unit.enhanced_items = min(
                                len(keep_unit.items), keep_unit.enhanced_items + consumed.enhanced_items
                            )
                            keep_unit.alice_stacks += consumed.alice_stacks
                            max_ling_st = (
                                int(self._commander_map.get(state.commander_id, {}).get("max_win_stacks", 11))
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
                    if overflow_items:
                        self._return_items_to_bag(state, overflow_items)

                    # Remove consumed slots in reverse index order for board safety
                    board_remove = sorted(
                        [idx for loc_type, idx in consume_locs if loc_type == "board"],
                        reverse=True,
                    )
                    for b_idx in board_remove:
                        state.board.pop(b_idx)
                    for loc_type, idx in consume_locs:
                        if loc_type == "bench":
                            state.bench[idx] = None

                    # Config-driven merge reward shaping & upgrade counters
                    if new_star == 2:
                        state.star_2_upgrades += 1
                        merge_reward += float(rewards["star_2_upgrade_bonus"]) * self.aux_reward_scale
                    elif new_star >= 3:
                        state.star_3_upgrades += 1
                        cost = self.unit_map[uid].cost if uid in self.unit_map else 1
                        merge_reward += (
                            float(rewards["star_3_upgrade_bonus"])
                            + (float(rewards["star_3_high_cost_multiplier"]) * cost)
                        ) * self.aux_reward_scale
                        if cost >= 5:
                            merge_reward += float(rewards["star_3_five_cost_bonus"]) * self.aux_reward_scale

                    if star == 1 and self.config.feature_flags.use_commanders:
                        cmd_def = self._commander_map.get(state.commander_id, {})
                        state.gold += int(cmd_def.get("mirror_gold_bonus", 0))
                        on_commander_merge_2star(cmd_def, state)

                    # SPECTRE synergy: first-time 2-star SPECTRE hero grants higher-cost SPECTRE hero
                    if star == 1 and self.config.feature_flags.use_synergies:
                        udef = self.unit_map.get(uid)
                        if udef and "spectre" in udef.synergies:
                            syn_cnt = compute_active_synergies(
                                state.board, self.config, state.match_bonus_synergies
                            ).get("spectre", 0)
                            if syn_cnt >= 6 and 6 not in state.spectre_tiers_claimed and udef.cost == 5:
                                state.spectre_tiers_claimed.append(6)
                                if state.pool_remaining.get("alpha", 0) > 0 and any(b is None for b in state.bench):
                                    state.pool_remaining["alpha"] -= 1
                                    state.bench[state.bench.index(None)] = UnitInstance(unit_id="alpha", star=1)
                            elif syn_cnt >= 4 and 4 not in state.spectre_tiers_claimed and udef.cost in (3, 4):
                                state.spectre_tiers_claimed.append(4)
                                cands = [
                                    u.id
                                    for u in self.config.units
                                    if "spectre" in u.synergies
                                    and u.cost in (4, 5)
                                    and state.pool_remaining.get(u.id, 0) > 0
                                ]
                                if cands and any(b is None for b in state.bench):
                                    picked = self._rng.choice(cands)
                                    state.pool_remaining[picked] -= 1
                                    state.bench[state.bench.index(None)] = UnitInstance(unit_id=picked, star=1)
                            elif syn_cnt >= 2 and 2 not in state.spectre_tiers_claimed and udef.cost in (1, 2):
                                state.spectre_tiers_claimed.append(2)
                                cands = [
                                    u.id
                                    for u in self.config.units
                                    if "spectre" in u.synergies
                                    and u.cost in (2, 3)
                                    and state.pool_remaining.get(u.id, 0) > 0
                                ]
                                if cands and any(b is None for b in state.bench):
                                    picked = self._rng.choice(cands)
                                    state.pool_remaining[picked] -= 1
                                    state.bench[state.bench.index(None)] = UnitInstance(unit_id=picked, star=1)

                    merged = True
                    break

        # If extra_unit somehow wasn't consumed (defensive guard), place on bench or return to pool
        if pending_extra is not None:
            if any(b is None for b in state.bench):
                state.bench[state.bench.index(None)] = pending_extra
            else:
                release_unit_to_pool(pending_extra, state, state.pool_remaining, self.config)

        return merge_reward

    def _apply_xp_and_level(self, state: GameState, added_xp: int) -> None:
        max_level = int(self.config.economy["max_level"])
        thresholds = {
            int(k): int(v) for k, v in self.config.economy["level_xp_thresholds"].items()
        }
        state.xp += added_xp
        cmd_def = self._commander_map.get(state.commander_id, {}) if self.config.feature_flags.use_commanders else {}
        while state.level < max_level:
            next_lvl = state.level + 1
            if state.xp >= thresholds.get(next_lvl, 999999):
                state.level = next_lvl
                if self.config.feature_flags.use_commanders:
                    on_commander_level_up(cmd_def, state, next_lvl)
            else:
                break

    def _compute_board_power(self, state: GameState) -> float:
        """Evaluate aggregate combat power (fallback when use_spatial_combat=False)."""
        star_mults = {
            int(k): float(v) for k, v in self.config.combat.get("star_multipliers", {"1": 1.0}).items()
        }
        hp_mults_by_cost = self.config.combat.get("star_hp_multipliers_by_cost", {})
        atk_mults_by_cost = self.config.combat.get("star_atk_multipliers_by_cost", {})
        syn_counts = compute_active_synergies(state.board, self.config, state.match_bonus_synergies)
        syn_map = self.config.synergy_by_id

        total_power = 0.0
        def_const = float(self.config.combat.get("defense_constant", 120.0))
        for inst in state.board:
            udef = self.unit_map[inst.unit_id]
            raw_u = self._raw_units_by_id.get(inst.unit_id, {})
            star_key = f"{inst.star}_star"
            star_stats = raw_u.get("stats_by_star", {}).get(star_key)

            if star_stats and star_stats.get("hp") and star_stats.get("physical_atk"):
                hp = float(star_stats["hp"])
                atk = float(max(star_stats["physical_atk"], star_stats.get("magic_atk") or 0))
                aspd = float(star_stats.get("atk_speed") or udef.attack_speed)
            else:
                cost_key = str(udef.cost)
                hp_mult = float(hp_mults_by_cost.get(cost_key, {}).get(str(inst.star), star_mults.get(inst.star, 1.0)))
                atk_mult = float(atk_mults_by_cost.get(cost_key, {}).get(str(inst.star), star_mults.get(inst.star, 1.0)))
                hp = udef.base_hp * hp_mult
                atk = udef.base_atk * atk_mult
                aspd = udef.attack_speed

            row_pos = str(raw_u.get("row_position", "Front Row"))
            def_by_row = self.config.combat.get("default_def_by_row_position", {})
            base_def = float(
                raw_u.get(
                    "base_def",
                    def_by_row.get(
                        row_pos,
                        self.config.combat.get("default_def_by_cost", {}).get(str(udef.cost), 24.0),
                    ),
                )
            )

            if self.config.feature_flags.use_melee_ranged_roles:
                if udef.role == "ranged":
                    atk *= 1.0 + 0.05 * max(0, udef.attack_range - 1)
                elif udef.role == "melee":
                    hp *= 1.05

            if self.config.feature_flags.use_synergies:
                unit_syns = list(udef.synergies) + list(state.match_bonus_synergies.get(inst.unit_id, [])) + list(inst.bonus_synergies)
                for syn_id in set(unit_syns):
                    sdef = syn_map.get(syn_id)
                    if sdef is None:
                        continue
                    count = syn_counts.get(syn_id, 0)
                    active_tiers = sum(1 for t in sdef.thresholds if count >= t)
                    if active_tiers > 0:
                        hp += sdef.bonus_hp * active_tiers
                        atk += sdef.bonus_atk * active_tiers
                        base_def += sdef.bonus_def * active_tiers
                        aspd *= 1.0 + sdef.bonus_aspd_pct * active_tiers

            if self.config.feature_flags.use_items:
                enh_left = max(0, int(inst.enhanced_items))
                for item_id in inst.items:
                    it_def = self._item_archetypes.get(item_id)
                    if it_def:
                        mult = 1.5 if (enh_left > 0 and not it_def.get("special_tag")) else 1.0
                        if mult > 1.0:
                            enh_left -= 1
                        hp += float(it_def.get("hp_flat", 0.0)) * mult
                        it_atk_pct = (
                            float(it_def.get("atk_pct", 0.0))
                            + float(it_def.get("hybrid_atk_pct", 0.0))
                            + max(float(it_def.get("phys_atk_pct", 0.0)), float(it_def.get("mag_atk_pct", 0.0)))
                        )
                        atk *= 1.0 + it_atk_pct * mult
                        aspd *= 1.0 + float(it_def.get("aspd_pct", 0.0)) * mult
                        base_def += float(it_def.get("def_flat", 0.0)) * mult

            # Persistent unit-level commander empowerments (matching combat_sim.py)
            if inst.alice_stacks > 0:
                hp *= 1.0 + 0.10 * inst.alice_stacks
                atk *= 1.0 + 0.10 * inst.alice_stacks
            if inst.ling_duel_stacks > 0:
                atk *= 1.0 + 0.08 * inst.ling_duel_stacks
            if inst.shadow_empowered:
                hp *= 1.15
                atk *= 1.15

            if self.config.feature_flags.use_cards:
                c_hp = state.team_hp_bonus_pct
                c_atk = state.team_atk_bonus_pct
                c_aspd = state.team_aspd_bonus_pct
                hm = state.hero_card_modifiers.get(inst.unit_id)
                if isinstance(hm, dict):
                    c_hp += float(hm.get("hp_pct", 0.0)) + (float(hm.get("hp_pct_3star", 0.0)) if inst.star >= 3 else 0.0)
                    c_atk += (
                        float(hm.get("atk_pct", 0.0))
                        + (float(hm.get("atk_pct_2star", 0.0)) if inst.star >= 2 else 0.0)
                        + (float(hm.get("atk_pct_3star", 0.0)) if inst.star >= 3 else 0.0)
                    )
                if state.synergy_card_modifiers:
                    u_syns = set(udef.synergies) | set(state.match_bonus_synergies.get(inst.unit_id, [])) | set(inst.bonus_synergies)
                    for sid in u_syns:
                        sm = state.synergy_card_modifiers.get(sid)
                        if isinstance(sm, dict):
                            c_hp += float(sm.get("hp_pct", 0.0))
                            c_atk += float(sm.get("atk_pct", 0.0))
                            c_aspd += float(sm.get("aspd_pct", 0.0))
                hp *= max(0.25, 1.0 + c_hp)
                atk *= max(0.25, 1.0 + c_atk)
                aspd *= max(0.25, 1.0 + c_aspd)

            effective_hp = hp * (1.0 + max(0.0, base_def) / max(1.0, def_const))
            dps = atk * aspd
            total_power += math.sqrt(max(1.0, effective_hp) * max(1.0, dps))

        return total_power

    def _grant_random_items(self, state: GameState, count: int) -> None:
        if not self.config.feature_flags.use_items or not self._random_item_ids:
            return
        bag_cap = int(self.config.board.get("item_bag_size", 6))
        for _ in range(count):
            if len(state.item_bag) < bag_cap:
                state.item_bag.append(self._rng.choice(self._random_item_ids))

    def _grant_crystals(self, state: GameState, count: int) -> None:
        if not self.config.feature_flags.use_items:
            return
        cap = int(self.config.board.get("crystal_bag_size", 3))
        state.crystal_bag = min(cap, state.crystal_bag + count)

    def _roll_card_offers(
        self,
        count: int = 2,
        rarity: str = "blue",
        exclude_ids: Optional[List[str]] = None,
        commander_id: str = "",
        round_num: int = 99,
    ) -> List[str]:
        return roll_card_offers(
            self.config,
            rarity=rarity,
            rng=self._rng,
            count=count,
            exclude_ids=exclude_ids,
            commander_id=commander_id,
            round_num=round_num,
        )

    def _grant_battle_spell_pick(self, state: GameState) -> None:
        """I-1 Creep reward: offer 3 random Battle Spells from the match element (Fire or Water) and pick 1."""
        if not self.config.feature_flags.use_items:
            return
        pool_sp = self._battle_spells_by_elem.get(self._match_element, [])
        if not pool_sp:
            self._grant_random_items(state, 1)
            return
        bag_cap = int(self.config.board.get("item_bag_size", 6))
        if len(state.item_bag) < bag_cap:
            offers = self._rng.sample(pool_sp, k=min(3, len(pool_sp)))
            state.item_bag.append(self._rng.choice(offers))

    def _trigger_round_start_events(self, state: GameState) -> float:
        extra_reward = 0.0
        if self.config.feature_flags.use_items:
            if state.round_num in self._crystal_grant_rounds:
                self._grant_crystals(state, 1)
            creep = self._creep_round_indices.get(state.round_num)
            if creep:
                rtype = creep.get("reward_type", "")
                if rtype == "choose_1_of_3_basic_equipment":
                    self._grant_battle_spell_pick(state)
                elif rtype == "choose_1_of_3_random_equipment":
                    self._grant_random_items(state, 1)
                elif rtype == "random_equipment":
                    self._grant_random_items(state, int(creep.get("count", 2)))
                elif rtype == "random_equipment_and_crystal":
                    self._grant_random_items(state, int(creep.get("equipment_count", 2)))
                    self._grant_crystals(state, int(creep.get("crystal_count", 1)))

        if self.config.feature_flags.use_synergies:
            syn_counts_now = compute_active_synergies(state.board, self.config, state.match_bonus_synergies)
            # Scavenger: free hero from pool at round start (2=1-cost, 3=any+1 gold)
            scav_cnt = syn_counts_now.get("scavenger", 0)
            if scav_cnt >= 2 and any(b is None for b in state.bench):
                if scav_cnt >= 3:
                    state.gold += 1
                    cands = [
                        u.id for u in self.config.units if u.shop_rollable and state.pool_remaining.get(u.id, 0) > 0
                    ]
                else:
                    cands = [
                        u.id
                        for u in self.config.units
                        if u.shop_rollable and u.cost == 1 and state.pool_remaining.get(u.id, 0) > 0
                    ]
                if cands:
                    picked = self._rng.choice(cands)
                    state.pool_remaining[picked] -= 1
                    state.bench[state.bench.index(None)] = UnitInstance(unit_id=picked, star=1)
                    extra_reward += self._try_merge_units(state)

            # Dawnbringer: grant 1 equipment at tiers 2, 4, 6
            dawn_cnt = syn_counts_now.get("dawnbringer", 0)
            for tier in (2, 4, 6):
                if dawn_cnt >= tier and tier not in state.dawnbringer_tiers_claimed:
                    state.dawnbringer_tiers_claimed.append(tier)
                    self._grant_random_items(state, 1)

        if self.config.feature_flags.use_commanders:
            cmd_def = self._commander_map.get(state.commander_id, {})
            if state.round_num == int(cmd_def.get("bonus_crystal_round", -1)):
                self._grant_crystals(state, 1)
            if state.round_num == int(cmd_def.get("bonus_item_round", -1)):
                self._grant_random_items(state, 1)
            extra_reward += on_commander_round_start(
                cmd_def=cmd_def,
                entity=state,
                round_num=state.round_num,
                shop=state.shop,
                pool_remaining=state.pool_remaining,
                config=self.config,
                rng=self._rng,
                match_bonus_synergies=state.match_bonus_synergies,
                merge_fn=lambda ex: self._try_merge_units(state, extra_unit=ex),
            )

        if self.config.feature_flags.use_cards and state.round_num >= 2:
            on_card_round_start(state)

        if self.config.feature_flags.use_cards and state.round_num in self._card_round_indices:
            card_cfg = self.config.board.get("gogo_card_rounds", {})
            state.card_phase_active = True
            state.current_card_rarity = self._card_round_rarities.get(state.round_num, "blue")
            if self.config.feature_flags.use_commanders:
                cmd_def = self._commander_map.get(state.commander_id, {})
                if str(cmd_def.get("skill_type", "")) == "passive_card_tier_upgrade":
                    upg_all = bool(cmd_def.get("upgrade_all_card_rounds", True))
                    upg_rounds = {int(r) for r in cmd_def.get("upgrade_rounds", [])}
                    if upg_all or (state.round_num in upg_rounds):
                        if state.current_card_rarity == "blue":
                            state.current_card_rarity = "purple"
                        elif state.current_card_rarity == "purple":
                            state.current_card_rarity = "orange"
                        else:
                            # Already Orange -> Black Dragon Treasure bonus
                            state.gold += int(cmd_def.get("orange_treasure_gold", 6))
                            self._grant_random_items(state, 1)
            state.card_offers = self._roll_card_offers(
                int(card_cfg.get("offers_per_player", 2)),
                rarity=state.current_card_rarity,
                commander_id=state.commander_id,
                round_num=state.round_num,
            )
            state.card_rerolls_left = int(card_cfg.get("rerolls_per_player", 2))
            if self.config.feature_flags.use_commanders:
                cmd_def = self._commander_map.get(state.commander_id, {})
                if (
                    str(cmd_def.get("skill_type", "")) == "double_gogo_card_and_exp"
                    and state.round_num == int(cmd_def.get("double_card_round", 7))
                ):
                    state.extra_card_picks_pending = 1
                    exp_map = cmd_def.get("exp_by_card_rarity", {})
                    exp_bonus = int(exp_map.get(state.current_card_rarity, 0))
                    if exp_bonus > 0:
                        self._apply_xp_and_level(state, exp_bonus)

        return extra_reward

    def _resolve_combat_round(self, state: GameState) -> Tuple[bool, int, int]:
        """Simulate aggregate combat against a round-scaled synthetic opponent."""
        player_power = self._compute_board_power(state)
        avg_unit_hp = sum(u.base_hp for u in self.config.units) / len(self.config.units)
        avg_unit_dps = sum(u.base_atk * u.attack_speed for u in self.config.units) / len(self.config.units)
        base_unit_power = math.sqrt(avg_unit_hp * avg_unit_dps)
        expected_enemy_units = min(int(self.config.economy["max_level"]), 1 + (state.round_num // 3))
        round_scale = 0.85 + 0.04 * state.round_num + self._rng.uniform(-0.08, 0.08)
        enemy_power = base_unit_power * expected_enemy_units * round_scale

        base_dmg = _round_base_damage(state.round_num, self.config)
        won = player_power >= enemy_power
        if won:
            opp_dmg = base_dmg + max(1, sum(u.star for u in state.board) // 2)
            return True, 0, opp_dmg

        per_unit = int(self.config.combat.get("survivor_damage_per_unit", 2))
        est_survivors = max(1, round(expected_enemy_units * max(0.2, 1.0 - (player_power / max(1.0, enemy_power)))))
        return False, base_dmg + est_survivors * per_unit, 0

    def _build_creep_wave(self, round_num: int) -> List[UnitInstance]:
        """Build a scaled PvE creep wave for Creep rounds (I-1, II-3, III-3, IV-3, V-3)."""
        cost_tier = 1 if round_num <= 2 else (2 if round_num <= 10 else (3 if round_num <= 18 else 4))
        cands = [u.id for u in self.config.units if u.shop_rollable and u.cost == cost_tier]
        if not cands:
            cands = [u.id for u in self.config.units if u.shop_rollable]
        count = 2 if round_num <= 2 else (3 if round_num <= 10 else (4 if round_num <= 18 else 5))
        star = 1 if round_num <= 14 else 2
        return [UnitInstance(unit_id=cands[i % len(cands)], star=star) for i in range(count)]

    def _resolve_combat_with_hooks(
        self,
        state: GameState,
        paired_bot: Optional[BotPlayer],
        cmd_hp_buff: float,
        cmd_atk_buff: float,
        cmd_aspd_buff: float,
        is_creep_round: bool = False,
    ) -> Tuple[bool, int, int, int, int, float, float, int, int, List[UnitInstance]]:
        if self.config.feature_flags.use_spatial_combat:
            p_cmd_cfg = (
                build_commander_combat_cfg(self._commander_map.get(state.commander_id, {}), state)
                if self.config.feature_flags.use_commanders
                else {}
            )
            p_emblem_cfg = (
                dict(self._emblem_map.get(state.emblem_id, {}))
                if (self.config.feature_flags.use_emblems and state.emblem_id in self._emblem_map)
                else None
            )
            o_cmd_cfg: Dict[str, Any] = {}
            o_emblem_cfg: Optional[Dict[str, Any]] = None
            opp_ls_buff = 0.0
            opp_sh_buff = 0.0
            if is_creep_round:
                opp_board = self._build_creep_wave(state.round_num)
                opp_hp_buff, opp_atk_buff, opp_aspd_buff = -0.35, -0.30, 0.0
                opp_echo = 0
            elif paired_bot is not None:
                opp_board = list(paired_bot.board)
                opp_hp_buff, opp_atk_buff, opp_aspd_buff = (
                    self.lobby.get_bot_combat_buffs(paired_bot, state.round_num)
                    if self.lobby is not None
                    else (paired_bot.team_hp_bonus_pct, paired_bot.team_atk_bonus_pct, paired_bot.team_aspd_bonus_pct)
                )
                opp_ls_buff = float(getattr(paired_bot, "team_lifesteal_bonus_pct", 0.0))
                opp_sh_buff = float(getattr(paired_bot, "team_shield_bonus_pct", 0.0))
                opp_echo = paired_bot.echo_energy
                if self.config.feature_flags.use_commanders:
                    o_cmd_cfg = build_commander_combat_cfg(self._commander_map.get(paired_bot.commander_id, {}), paired_bot)
                if self.config.feature_flags.use_emblems and self.lobby is not None:
                    o_emblem_cfg = self.lobby.get_bot_emblem_cfg(paired_bot)
            elif self.lobby is not None:
                return True, 0, 0, 0, 0, 0.0, 0.0, 0, 0, []
            else:
                opp_board = [UnitInstance(unit_id=self.config.units[0].id, star=1)]
                opp_hp_buff, opp_atk_buff, opp_aspd_buff = 0.0, 0.0, 0.0
                opp_echo = 0

            res = resolve_spatial_combat_detailed(
                player_board=state.board,
                opponent_board=opp_board,
                round_num=state.round_num,
                config=self.config,
                rng=self._rng,
                match_bonus_synergies=state.match_bonus_synergies,
                player_hp_buff=state.team_hp_bonus_pct + cmd_hp_buff,
                player_atk_buff=state.team_atk_bonus_pct + cmd_atk_buff,
                player_aspd_buff=state.team_aspd_bonus_pct + cmd_aspd_buff,
                opponent_hp_buff=opp_hp_buff,
                opponent_atk_buff=opp_atk_buff,
                opponent_aspd_buff=opp_aspd_buff,
                player_echo_energy=state.echo_energy,
                opponent_echo_energy=opp_echo,
                player_cmd_cfg=p_cmd_cfg,
                opponent_cmd_cfg=o_cmd_cfg,
                player_emblem_cfg=p_emblem_cfg,
                opponent_emblem_cfg=o_emblem_cfg,
                player_lifesteal_buff=state.team_lifesteal_bonus_pct,
                player_shield_buff=state.team_shield_bonus_pct,
                opponent_lifesteal_buff=opp_ls_buff,
                opponent_shield_buff=opp_sh_buff,
                player_hero_card_mods=state.hero_card_modifiers,
                opponent_hero_card_mods=(paired_bot.hero_card_modifiers if paired_bot is not None else None),
                player_synergy_card_mods=state.synergy_card_modifiers,
                opponent_synergy_card_mods=(paired_bot.synergy_card_modifiers if paired_bot is not None else None),
            )
            return (
                bool(res["player_won"]),
                int(res["player_damage"]),
                (0 if is_creep_round else int(res["opponent_damage"])),
                int(res.get("player_cast_resource", 0)),
                int(res.get("opponent_cast_resource", 0)),
                float(res.get("player_commander_dmg", 0.0)),
                float(res.get("opponent_commander_dmg", 0.0)),
                int(res.get("player_enemy_kills", 0)),
                int(res.get("opponent_enemy_kills", 0)),
                opp_board,
            )
        won, dmg, opp_dmg = self._resolve_combat_round(state)
        return won, dmg, opp_dmg, 0, 0, 0.0, 0.0, 0, 0, []

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[Any, Dict[str, Any]]:
        if seed is not None:
            self._rng.seed(seed)

        if isinstance(options, dict) and "cv_occluded" in options:
            self._episode_cv_occluded = bool(options["cv_occluded"])
        elif self.cv_episode_dropout_prob > 0.0:
            self._episode_cv_occluded = (self._rng.random() < self.cv_episode_dropout_prob)
        else:
            self._episode_cv_occluded = False

        pool = self._init_pool()
        bench_size = int(self.config.board["bench_size"])
        start_lvl = int(self.config.economy.get("starting_level", 1))

        starting_board: List[UnitInstance] = []
        start_spec = self.config.economy.get("starting_units", {})
        for key, count in start_spec.items():
            if not key.endswith("_cost_count"):
                continue
            cost_val = int(key.split("_")[0])
            candidates = [
                u.id for u in self.config.units if u.shop_rollable and u.cost == cost_val and pool.get(u.id, 0) > 0
            ]
            for _ in range(int(count)):
                candidates = [u for u in candidates if pool.get(u, 0) > 0]
                if not candidates or len(starting_board) >= start_lvl:
                    break
                picked = self._rng.choice(candidates)
                pool[picked] -= 1
                starting_board.append(UnitInstance(unit_id=picked, star=1))

        shop = self._roll_shop(start_lvl, pool)

        match_bonus: Dict[str, List[str]] = {}
        random_syn_rules = self.config.raw.get("match_random_synergy_rules", {})
        for syn_id, rule in random_syn_rules.items():
            for cost_val in rule.get("random_one_per_cost", []):
                eligible = [
                    u.id for u in self.config.units
                    if u.shop_rollable and u.cost == int(cost_val) and syn_id not in u.synergies
                ]
                if eligible:
                    picked_uid = self._rng.choice(eligible)
                    match_bonus.setdefault(picked_uid, []).append(syn_id)

        # Roll shared Blue/Purple/Orange Go Go Card rarities for I-2, II-3, III-3 (identical across all 8 players)
        self._card_round_rarities = {}
        for r_spec in self.config.board.get("gogo_card_rounds", {}).get("rounds", []):
            if isinstance(r_spec, dict) and "round_index" in r_spec:
                r_pool = list(r_spec.get("rarity_pool", ["blue", "purple", "orange"]))
                self._card_round_rarities[int(r_spec["round_index"])] = self._rng.choice(r_pool)

        # Roll shared match Battle Spell element (Fire or Water) for I-1 -> Stage II upgrade
        elems = list(self.config.board.get("battle_spell_elements", ["fire", "water"]))
        self._match_element = self._rng.choice(elems) if elems else "fire"

        if self.lobby is not None:
            self.lobby.init_lobby(
                pool,
                match_bonus_synergies=match_bonus,
                card_round_rarities=self._card_round_rarities,
                match_element=self._match_element,
            )

        cmd_id = ""
        start_gold = int(self.config.economy["starting_gold"])
        if self.config.feature_flags.use_commanders and self._commander_map:
            override_cmd = options.get("commander_id") if isinstance(options, dict) else None
            if override_cmd is not None and str(override_cmd).strip() != "":
                cmd_id = str(override_cmd).strip()
                if cmd_id not in self._commander_map:
                    valid_ids = sorted(self._commander_map.keys())
                    raise ValueError(f"Unknown commander_id '{cmd_id}'. Valid commander IDs: {valid_ids}")
            else:
                cmd_keys = resolve_commander_pool(self.config) or list(self._commander_map.keys())
                if self.commander_sampling_weights:
                    c_weights = [max(0.05, float(self.commander_sampling_weights.get(cid, 1.0))) for cid in cmd_keys]
                    cmd_id = self._rng.choices(cmd_keys, weights=c_weights, k=1)[0]
                else:
                    cmd_id = self._rng.choice(cmd_keys)
            start_gold += int(self._commander_map[cmd_id].get("starting_gold_bonus", 0))

        emblem_id = ""
        if self.config.feature_flags.use_emblems and self._emblem_map:
            override_emb = options.get("emblem_id") if isinstance(options, dict) else None
            if override_emb is not None and str(override_emb).strip() != "":
                emblem_id = str(override_emb).strip()
                if emblem_id not in self._emblem_map:
                    valid_embs = sorted(self._emblem_map.keys())
                    raise ValueError(f"Unknown emblem_id '{emblem_id}'. Valid emblem IDs: {valid_embs}")
            else:
                emblem_id = self._rng.choice(list(self._emblem_map.keys()))

        thresholds = {int(k): int(v) for k, v in self.config.economy["level_xp_thresholds"].items()}
        start_xp = thresholds.get(start_lvl, 0)

        self.state = GameState(
            round_num=1,
            hp=int(self.config.board["starting_hp"]),
            gold=start_gold,
            level=start_lvl,
            xp=start_xp,
            shop=shop,
            bench=[None] * bench_size,
            board=starting_board,
            pool_remaining=pool,
            match_bonus_synergies=match_bonus,
            shop_free_slots=[False] * int(self.config.economy["shop_slots"]),
            commander_id=cmd_id,
            emblem_id=emblem_id,
            alive_bots_count=sum(1 for b in self.lobby.bots if b.alive) if self.lobby else 0,
            formation_id=0,
        )
        if self.config.feature_flags.use_commanders and cmd_id:
            init_commander_runtime(
                self._commander_map.get(cmd_id, {}),
                self.state,
                self.config,
                lambda n: self._grant_random_items(self.state, n),
            )
        apply_team_formation(self.state.board, self.state.formation_id, self.config)
        self._trigger_round_start_events(self.state)
        self._refresh_scouting_state(self.state)
        self.state.active_synergies = compute_active_synergies(
            self.state.board, self.config, self.state.match_bonus_synergies
        )
        obs = self._encode_state_obs(self.state)
        info = {
            "action_mask": legal_action_mask(self.state, self.config),
            "round": self.state.round_num,
            "hp": self.state.hp,
            "gold": self.state.gold,
            "level": self.state.level,
            "wins": self.state.wins,
            "losses": self.state.losses,
            "placement": self.state.placement,
            "commander_id": self.state.commander_id,
            "star_2_upgrades": self.state.star_2_upgrades,
            "star_3_upgrades": self.state.star_3_upgrades,
            "alive_bots": self.state.alive_bots_count,
            "cv_occluded": bool(self._episode_cv_occluded),
        }
        return obs, info

    def step(self, action: int) -> Tuple[Any, float, bool, bool, Dict[str, Any]]:
        if self.state is None:
            raise RuntimeError("Call reset() before step().")

        state = self.state
        if state.done:
            obs = self._encode_state_obs(state)
            return obs, 0.0, True, False, {
                "action_mask": legal_action_mask(state, self.config),
                "round": state.round_num,
                "placement": state.placement,
                "star_2_upgrades": state.star_2_upgrades,
                "star_3_upgrades": state.star_3_upgrades,
            }

        round_advanced_this_step = False
        mask = legal_action_mask(state, self.config)
        rewards = self.config.rewards

        if action < 0 or action >= self.action_n or mask[action] == 0:
            obs = self._encode_state_obs(state)
            return (
                obs,
                float(rewards["illegal_action_penalty"]),
                False,
                False,
                {"action_mask": mask, "illegal_action": True},
            )

        reward = 0.0
        terminated = False
        truncated = False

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

        if card_offset >= 0 and card_offset <= action < card_offset + 3:
            c_act = action - card_offset
            if c_act in (0, 1) and c_act < len(state.card_offers):
                picked_card = state.card_offers[c_act]
                reward += apply_card_effect(
                    entity=state,
                    card_id=picked_card,
                    rarity=state.current_card_rarity,
                    config=self.config,
                    rng=self._rng,
                    pool_remaining=state.pool_remaining,
                    apply_xp_fn=lambda dxp: self._apply_xp_and_level(state, dxp),
                    grant_items_fn=lambda n: self._grant_random_items(state, n),
                    grant_crystals_fn=lambda n: self._grant_crystals(state, n),
                    merge_fn=lambda ex: self._try_merge_units(state, extra_unit=ex),
                )
                if state.extra_card_picks_pending > 0:
                    state.extra_card_picks_pending -= 1
                    card_cfg = self.config.board.get("gogo_card_rounds", {})
                    state.card_offers = self._roll_card_offers(
                        int(card_cfg.get("offers_per_player", 2)),
                        rarity=state.current_card_rarity,
                        exclude_ids=[picked_card],
                        commander_id=state.commander_id,
                        round_num=state.round_num,
                    )
                    state.card_rerolls_left = int(card_cfg.get("rerolls_per_player", 2))
                else:
                    state.card_phase_active = False
                    state.card_offers = []
                    state.card_rerolls_left = 0
            elif c_act == 2 and state.card_rerolls_left > 0:
                state.card_rerolls_left -= 1
                state.card_offers = self._roll_card_offers(
                    len(state.card_offers) or 2,
                    rarity=state.current_card_rarity,
                    exclude_ids=list(state.card_offers),
                    commander_id=state.commander_id,
                    round_num=state.round_num,
                )

        elif 1 <= action <= shop_slots:
            slot = action - 1
            uid = state.shop[slot]
            if uid is not None:
                used_free_slot = slot < len(state.shop_free_slots) and bool(state.shop_free_slots[slot])
                if used_free_slot:
                    state.shop_free_slots[slot] = False
                elif state.free_shop_buys_left > 0:
                    state.free_shop_buys_left -= 1
                else:
                    state.gold -= self.unit_map[uid].cost
                state.shop[slot] = None

                # Alice stat-stacking rule: buying identical copy of Alice's blessed 2★+ unit directly stacks +10% ATK/HP
                cmd_def_cur = self._commander_map.get(state.commander_id, {}) if self.config.feature_flags.use_commanders else {}
                alice_fav = str(state.commander_state.get("alice_fav_uid", ""))
                alice_target = (
                    next((u for u in state.board if u.unit_id == uid and u.star >= 2), None)
                    if (alice_fav and uid == alice_fav)
                    else None
                )
                if (
                    str(cmd_def_cur.get("skill_type", "")) == "alice_stat_stacking"
                    and alice_target is not None
                    and alice_target.star >= 2
                    and alice_target.alice_stacks < int(cmd_def_cur.get("max_stacks", 12))
                ):
                    alice_target.alice_stacks += 1
                else:
                    new_inst = UnitInstance(unit_id=uid, star=1)
                    if any(b is None for b in state.bench):
                        empty_idx = state.bench.index(None)
                        state.bench[empty_idx] = new_inst
                        reward += self._try_merge_units(state)
                    elif can_buy_and_merge(state, uid, self.config):
                        reward += self._try_merge_units(state, extra_unit=new_inst)

        elif action == reroll_idx:
            consume_reroll_payment(state, self.config)
            self._return_shop_to_pool(state.shop, state.pool_remaining)
            state.shop = self._roll_shop(
                state.level,
                state.pool_remaining,
                exclude_unit_ids=self._get_owned_3star_ids(state),
            )
            state.shop_free_slots = [False] * shop_slots

        elif action == xp_idx:
            state.gold -= int(self.config.economy["xp_buy_cost"])
            self._apply_xp_and_level(state, int(self.config.economy["xp_per_buy"]))

        elif deploy_offset <= action < sell_offset:
            b_idx = action - deploy_offset
            inst = state.bench[b_idx]
            if inst is not None:
                state.bench[b_idx] = None
                state.board.append(inst)
                apply_team_formation(state.board, state.formation_id, self.config)

        elif sell_offset <= action < recall_board_offset:
            b_idx = action - sell_offset
            inst = state.bench[b_idx]
            if inst is not None:
                cost = self.unit_map[inst.unit_id].cost
                copies = release_unit_to_pool(inst, state, state.pool_remaining, self.config)
                full_refund = bool(self.config.economy.get("sell_refund_full_cost", True))
                refund = (cost * copies) if (full_refund or (inst.star == 1 and inst.alice_stacks == 0)) else max(1, cost * copies - 1)
                state.gold += refund
                if inst.items:
                    self._return_items_to_bag(state, inst.items)
                if self.config.feature_flags.use_commanders and state.commander_id:
                    cmd_s = self._commander_map.get(state.commander_id, {})
                    if str(cmd_s.get("skill_type", "")) == "combat_dueling_ring":
                        state.commander_state["ling_duel_wins"] = max(
                            (int(u.ling_duel_stacks) for u in state.board), default=0
                        )
                        update_commander_progress(cmd_s, state)
                state.bench[b_idx] = None
                fav_uid = str(state.commander_state.get("alice_fav_uid", ""))
                if fav_uid and not any(u.unit_id == fav_uid for u in state.board) and not any(
                    b is not None and b.unit_id == fav_uid for b in state.bench
                ):
                    state.commander_state.pop("alice_fav_uid", None)

        elif recall_board_offset <= action < sell_board_offset:
            k = action - recall_board_offset
            if k < len(state.board) and any(b is None for b in state.bench):
                inst = state.board.pop(k)
                inst.row = -1
                inst.col = -1
                state.bench[state.bench.index(None)] = inst

        elif sell_board_offset <= action < formation_offset:
            k = action - sell_board_offset
            if k < len(state.board):
                inst = state.board.pop(k)
                cost = self.unit_map[inst.unit_id].cost
                copies = release_unit_to_pool(inst, state, state.pool_remaining, self.config)
                full_refund = bool(self.config.economy.get("sell_refund_full_cost", True))
                refund = (cost * copies) if (full_refund or (inst.star == 1 and inst.alice_stacks == 0)) else max(1, cost * copies - 1)
                state.gold += refund
                if inst.items:
                    self._return_items_to_bag(state, inst.items)
                if self.config.feature_flags.use_commanders and state.commander_id:
                    cmd_s = self._commander_map.get(state.commander_id, {})
                    if str(cmd_s.get("skill_type", "")) == "combat_dueling_ring":
                        state.commander_state["ling_duel_wins"] = max(
                            (int(u.ling_duel_stacks) for u in state.board), default=0
                        )
                        update_commander_progress(cmd_s, state)
                fav_uid = str(state.commander_state.get("alice_fav_uid", ""))
                if fav_uid and not any(u.unit_id == fav_uid for u in state.board) and not any(
                    b is not None and b.unit_id == fav_uid for b in state.bench
                ):
                    state.commander_state.pop("alice_fav_uid", None)

        elif formation_offset <= action < equip_offset:
            state.formation_id = action - formation_offset
            state.formation_changed_this_round = True
            apply_team_formation(state.board, state.formation_id, self.config)

        elif layout["item_bag_size"] > 0 and equip_offset <= action < equip_offset + layout["item_bag_size"]:
            item_idx = action - equip_offset
            max_items = int(self.config.board.get("max_items_per_unit", 3))
            eligible_units = [u for u in state.board if len(u.items) < max_items]
            if item_idx < len(state.item_bag) and eligible_units:
                item_id = state.item_bag.pop(item_idx)
                target = self._select_role_aware_item_target(item_id, eligible_units)
                target.items.append(item_id)

        elif crystal_idx >= 0 and action == crystal_idx:
            eligible_units = [u for u in state.board if len(u.bonus_synergies) == 0]
            if state.crystal_bag > 0 and eligible_units:
                syn_counts = compute_active_synergies(state.board, self.config, state.match_bonus_synergies)
                eligible_syns = [s.id for s in self.config.synergies if s.id not in self._crystal_excluded]
                offer_count = max(1, int(self.config.board.get("crystal_offer_count", 3)))
                own_k = max(0, min(offer_count, int(self.config.board.get("crystal_own_synergy_offers", 2))))
                offer_source = str(self.config.board.get("crystal_offer_source", "target_unit"))

                if offer_source == "target_unit":
                    ref_unit = max(eligible_units, key=lambda u: (u.star, self.unit_map[u.unit_id].cost))
                    raw_ref_syns = list(self.unit_map[ref_unit.unit_id].synergies) + list(
                        state.match_bonus_synergies.get(ref_unit.unit_id, [])
                    )
                    dedup_ref: List[str] = []
                    for sid in raw_ref_syns:
                        if sid in eligible_syns and sid not in dedup_ref:
                            dedup_ref.append(sid)
                    own_offers = dedup_ref[:own_k]
                else:
                    active_elig = sorted(
                        [sid for sid in eligible_syns if syn_counts.get(sid, 0) > 0],
                        key=lambda sid: syn_counts.get(sid, 0),
                        reverse=True,
                    )
                    own_offers = active_elig[:own_k]

                rem_pool = [sid for sid in eligible_syns if sid not in own_offers]
                rand_need = max(0, offer_count - len(own_offers))
                rand_offers = self._rng.sample(rem_pool, k=min(rand_need, len(rem_pool))) if rem_pool else []
                crystal_offers = own_offers + rand_offers

                def _unit_has_syn(u: UnitInstance, sid: str) -> bool:
                    return (sid in self.unit_map[u.unit_id].synergies) or (
                        sid in state.match_bonus_synergies.get(u.unit_id, [])
                    )

                syn_by_id = self.config.synergy_by_id

                def _offer_score(sid: str) -> Tuple[int, int, int]:
                    has_non_dup = 1 if any(not _unit_has_syn(u, sid) for u in eligible_units) else 0
                    cur_cnt = syn_counts.get(sid, 0)
                    sdef = syn_by_id.get(sid)
                    crosses_tier = 1 if (has_non_dup and sdef is not None and (cur_cnt + 1) in sdef.thresholds) else 0
                    return (has_non_dup, crosses_tier, cur_cnt)

                best_syn = max(crystal_offers, key=_offer_score) if crystal_offers else eligible_syns[0]
                non_dup_units = [u for u in eligible_units if not _unit_has_syn(u, best_syn)]
                target = max(non_dup_units or eligible_units, key=lambda u: (u.star, self.unit_map[u.unit_id].cost))
                target.bonus_synergies.append(best_syn)
                state.crystal_bag -= 1

        elif cmd_skill_idx >= 0 and action == cmd_skill_idx:
            cmd_def = self._commander_map.get(state.commander_id, {})
            new_shop, skill_rew = execute_commander_active_skill(
                cmd_def=cmd_def,
                entity=state,
                shop=state.shop,
                pool_remaining=state.pool_remaining,
                config=self.config,
                rng=self._rng,
                return_shop_fn=self._return_shop_to_pool,
                apply_xp_fn=lambda dxp: self._apply_xp_and_level(state, dxp),
                return_items_fn=lambda its: self._return_items_to_bag(state, its),
                merge_fn=lambda ex: self._try_merge_units(state, extra_unit=ex),
            )
            state.shop = new_shop
            reward += skill_rew

        elif action == 0:
            round_advanced_this_step = True
            # Auto-fill empty board slots from bench if player didn't manually deploy
            board_cap = min(layout["max_board_slots"], state.level + state.bonus_capacity)
            auto_filled = False
            while len(state.board) < board_cap:
                first_bench = next((i for i, b in enumerate(state.bench) if b is not None), None)
                if first_bench is None:
                    break
                inst = state.bench[first_bench]
                state.bench[first_bench] = None
                if inst is not None:
                    state.board.append(inst)
                    auto_filled = True
            if auto_filled:
                apply_team_formation(state.board, state.formation_id, self.config)

            pairing: Dict[str, Any] = {
                "agent_opponent": None,
                "is_ghost": False,
                "bot_pairs": [],
                "ghost_bot": None,
            }
            if self.lobby is not None:
                self.lobby.step_bots_prep(state.round_num, state.pool_remaining)
                if (
                    self._next_pairing is not None
                    and self._next_pairing.get("agent_opponent") is not None
                    and self._next_pairing["agent_opponent"].alive
                ):
                    pairing = self._next_pairing
                else:
                    pairing = self.lobby.pair_round()
                self._next_pairing = None

            cmd_def = self._commander_map.get(state.commander_id, {}) if self.config.feature_flags.use_commanders else {}
            cmd_hp_buff = 0.0
            cmd_atk_buff = 0.0
            cmd_aspd_buff = 0.0

            paired_bot: Optional[BotPlayer] = pairing.get("agent_opponent")
            is_ghost = bool(pairing.get("is_ghost", False))
            is_creep_round = state.round_num in self._creep_round_indices
            is_box_round = state.round_num in self._box_round_indices

            if not is_box_round:
                won, dmg, opp_dmg, p_cast_res, opp_cast_res, p_cmd_dmg, opp_cmd_dmg, p_kills, opp_kills, opp_board_fought = (
                    self._resolve_combat_with_hooks(
                        state, paired_bot, cmd_hp_buff, cmd_atk_buff, cmd_aspd_buff, is_creep_round=is_creep_round
                    )
                )
                self._apply_post_combat_synergy_economies(state, p_cast_res)
                if self.config.feature_flags.use_commanders:
                    on_commander_post_combat(
                        cmd_def,
                        state,
                        state.round_num,
                        opp_board_fought,
                        p_cmd_dmg,
                        p_kills,
                        self.config,
                        self._rng,
                        won=won,
                        is_creep_round=is_creep_round,
                    )
                if self.lobby is not None and paired_bot is not None and not is_ghost and not is_creep_round:
                    self.lobby.apply_bot_post_combat_synergies(paired_bot, opp_cast_res)
                    if self.config.feature_flags.use_commanders:
                        b_cmd_def = self._commander_map.get(paired_bot.commander_id, {})
                        on_commander_post_combat(
                            b_cmd_def,
                            paired_bot,
                            state.round_num,
                            state.board,
                            opp_cmd_dmg,
                            opp_kills,
                            self.config,
                            self._rng,
                            won=(not won),
                            is_creep_round=False,
                        )
                if won:
                    state.wins += 1
                    if not is_creep_round:
                        state.win_streak += 1
                        state.loss_streak = 0
                    state.gold += int(self.config.economy.get("victory_gold_reward", 0))
                    state.gold += int(cmd_def.get("gold_on_win_bonus", 0))
                    reward += float(rewards["win_round"])
                    if self.lobby is not None and paired_bot is not None and not is_ghost and not is_creep_round:
                        self.lobby.record_bot_pvp_result(paired_bot, won=False, round_num=state.round_num)
                        if opp_dmg > 0:
                            self.lobby.damage_bot(paired_bot, opp_dmg, state.pool_remaining)
                else:
                    state.losses += 1
                    if not is_creep_round:
                        state.loss_streak += 1
                        state.win_streak = 0
                    state.gold += int(cmd_def.get("gold_on_loss_bonus", 0))
                    actual_hp_lost = apply_commander_hp_damage(
                        cmd_def, state, dmg, lambda n: self._grant_random_items(state, n)
                    )
                    reward += float(rewards["lose_round"])
                    reward -= float(rewards["hp_delta_weight"]) * actual_hp_lost
                    if self.lobby is not None and paired_bot is not None and not is_ghost and not is_creep_round:
                        self.lobby.record_bot_pvp_result(paired_bot, won=True, round_num=state.round_num)

                if self.lobby is not None:
                    self.lobby.resolve_bot_pairs_outcome(
                        pairing.get("bot_pairs", []),
                        pairing.get("ghost_bot"),
                        state.round_num,
                        state.pool_remaining,
                    )
                    state.alive_bots_count = sum(1 for b in self.lobby.bots if b.alive)

            max_rounds = int(self.config.board["max_rounds"])
            placement_rewards = rewards["placement_rewards"]

            if state.hp <= 0:
                rank = min(8, max(1, 1 + state.alive_bots_count)) if self.lobby is not None else 8
                state.placement = rank
                state.done = True
                terminated = True
                reward += float(placement_rewards.get(str(rank), rewards["lose_match"]))
            elif self.lobby is not None and state.alive_bots_count == 0:
                state.placement = 1
                state.done = True
                terminated = True
                reward += float(placement_rewards.get("1", rewards["win_match"]))
            elif state.round_num >= max_rounds:
                if self.lobby is not None:
                    tie_mode = str(self.config.combat.get("max_round_tiebreak", "optimistic")).strip().lower()
                    if tie_mode == "pessimistic":
                        ahead_bots = sum(1 for b in self.lobby.bots if b.alive and b.hp >= state.hp)
                    else:
                        ahead_bots = sum(1 for b in self.lobby.bots if b.alive and b.hp > state.hp)
                    rank = min(8, max(1, 1 + ahead_bots))
                else:
                    rank = 1
                state.placement = rank
                state.done = True
                terminated = True
                reward += float(placement_rewards.get(str(rank), rewards["win_match"]))
            else:
                interest_step = max(1, int(self.config.economy["interest_step"]))
                interest_per_step = int(self.config.economy.get("interest_per_step", 1))
                max_interest = get_effective_max_interest(state, self.config)
                if bool(cmd_def.get("no_interest", False)):
                    interest = 0
                else:
                    interest = min(max_interest, (state.gold // interest_step) * interest_per_step)
                reward += float(rewards["interest_earned_weight"]) * interest * self.aux_reward_scale
                base_income = int(self.config.economy["base_round_income"])

                streak_bonus = 0
                streak_table = {int(k): int(v) for k, v in self.config.economy.get("streak_bonus_by_length", {}).items()}
                if streak_table:
                    active_streak = state.win_streak
                    if self.config.economy.get("streak_applies_to_losses", True):
                        active_streak = max(state.win_streak, state.loss_streak)
                    eligible = [v for k, v in streak_table.items() if active_streak >= k]
                    if eligible:
                        streak_bonus = max(eligible)

                cmd_gold, cmd_exp = compute_commander_round_end_bonuses(cmd_def, state, state.round_num)

                if self.lobby is not None:
                    box_res = self.lobby.resolve_gogo_box_round(state.round_num, state.hp, state.pool_remaining)
                    pick = box_res.get("agent_pick")
                    if isinstance(pick, dict):
                        if pick.get("kind") == "equipment":
                            self._grant_random_items(state, 1)
                        elif pick.get("kind") == "crystal":
                            self._grant_crystals(state, 1)
                        elif pick.get("kind") == "capacity":
                            state.bonus_capacity += 1
                        elif pick.get("kind") == "hero" and pick.get("unit_id"):
                            uid = pick["unit_id"]
                            if any(b is None for b in state.bench):
                                state.bench[state.bench.index(None)] = UnitInstance(unit_id=uid, star=1)
                                reward += self._try_merge_units(state)
                            elif can_buy_and_merge(state, uid, self.config):
                                reward += self._try_merge_units(state, extra_unit=UnitInstance(unit_id=uid, star=1))
                            else:
                                state.pool_remaining[uid] = state.pool_remaining.get(uid, 0) + 1
                        # Vexana passive: first 3 Go Go Boxes grant +2 Gold and an extra reward pick
                        if (
                            self.config.feature_flags.use_commanders
                            and str(cmd_def.get("skill_type", "")) == "passive_gogo_box_double"
                            and int(state.commander_state.get("vexana_boxes_doubled", 0))
                            < int(cmd_def.get("bonus_box_picks_stages", 3))
                        ):
                            state.commander_state["vexana_boxes_doubled"] = (
                                int(state.commander_state.get("vexana_boxes_doubled", 0)) + 1
                            )
                            state.gold += int(cmd_def.get("gold_per_box_stage", 2))
                            self._grant_random_items(state, 1)
                    state.alive_bots_count = sum(1 for b in self.lobby.bots if b.alive)

                state.gold += base_income + interest + streak_bonus + cmd_gold + int(state.gold_per_round_bonus)
                state.round_num += 1
                state.prep_actions_this_round = 0
                state.formation_changed_this_round = False
                self._apply_xp_and_level(
                    state,
                    int(self.config.economy.get("round_auto_xp", 2)) + cmd_exp,
                )
                self._return_shop_to_pool(state.shop, state.pool_remaining)
                state.shop = self._roll_shop(
                    state.level,
                    state.pool_remaining,
                    exclude_unit_ids=self._get_owned_3star_ids(state),
                )
                reward += self._trigger_round_start_events(state)
                self._refresh_scouting_state(state)

        # Track per-round prep actions (excluding END_PREP and Go Go Card selection actions)
        is_card_act = card_offset >= 0 and card_offset <= action < card_offset + 3
        if action != 0 and not is_card_act and not state.done:
            state.prep_actions_this_round += 1

        syn_now = compute_active_synergies(
            state.board,
            self.config,
            state.match_bonus_synergies,
            extra_synergy_counts=get_commander_extra_synergies(state.commander_state),
        )
        new_synergy_tiers = sum(
            sum(1 for t in s.thresholds if syn_now.get(s.id, 0) >= t)
            for s in self.config.synergies
        )
        if new_synergy_tiers > state.max_synergy_tiers_achieved:
            reward += (
                float(rewards["synergy_step_bonus"])
                * (new_synergy_tiers - state.max_synergy_tiers_achieved)
                * self.aux_reward_scale
            )
            state.max_synergy_tiers_achieved = new_synergy_tiers

        # One-time Ultra-Synergy (10/11-tier) milestone reward
        if self.config.feature_flags.use_synergies and not state.commander_state.get("ultra_synergy_rewarded", False):
            has_ultra = any(
                syn_now.get(s.id, 0) >= max(s.thresholds) and max(s.thresholds) >= 10
                for s in self.config.synergies
                if s.thresholds
            )
            if has_ultra:
                state.commander_state["ultra_synergy_rewarded"] = True
                reward += float(rewards["ultra_synergy_bonus"]) * self.aux_reward_scale

        state.active_synergies = syn_now
        obs = self._encode_state_obs(state)
        info = {
            "action_mask": legal_action_mask(state, self.config),
            "round": state.round_num,
            "hp": state.hp,
            "gold": state.gold,
            "level": state.level,
            "wins": state.wins,
            "losses": state.losses,
            "placement": state.placement,
            "commander_id": state.commander_id,
            "star_2_upgrades": state.star_2_upgrades,
            "star_3_upgrades": state.star_3_upgrades,
            "alive_bots": state.alive_bots_count,
            "round_ended": bool(round_advanced_this_step and not terminated),
            "cv_occluded": bool(self._episode_cv_occluded),
        }
        return obs, reward, terminated, truncated, info
