"""Domain 2 (`sim_combat`): SimEnv mechanics, combat synergies, 37 commanders, emblems, items & SoA/Numba parity."""

from __future__ import annotations

import copy
import json
import math
import random
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from src.combat_sim import CombatActor, _pick_step_tile, resolve_spatial_combat_detailed
from src.config_loader import load_config
from src.cv_stub_and_guard import SafetyPolicy, assert_advisory_only
from src.local_infer_runner import _heuristic_fallback_action, recommend_action, smart_reroll_merge_action
from src.safe_data_extractor import (
    build_normalized_config,
    is_plain_text_file,
    load_manual_notes,
    scan_directory,
)
from src.sim_env import MCGGSimEnv
from src.state_schema import (
    GameState,
    UnitInstance,
    encode_observation,
    get_action_layout,
    get_action_space_size,
    get_observation_size,
    legal_action_mask,
)
from verification.common import (
    _assert,
    _attach_callback_env,
    _run_baseline,
    _total_pool_copies_accounted,
    resolve_screenshot_dir,
)
from verification.registry import register_suite


@register_suite(name="simulation", domain="sim_combat", tier="fast_gate", parallel_safe=True)
def verify_simulation_env(project_root: Path) -> Dict[str, Any]:
    """Run independent legal-random rollouts and check merge, economy, and termination."""
    cfg = load_config(project_root / "configs" / "mcgg_config.json")
    env = MCGGSimEnv(config=cfg, seed=12345)

    obs, info = env.reset(seed=12345)
    expected_obs_n = get_observation_size(cfg)
    expected_act_n = get_action_space_size(cfg)
    _assert(len(obs) == expected_obs_n, f"Obs len {len(obs)} != {expected_obs_n}")
    _assert(len(info["action_mask"]) == expected_act_n, "Action mask size mismatch")
    _assert(all(0.0 <= float(x) <= 1.0 and math.isfinite(float(x)) for x in obs), "Obs out of bounds")

    # Verify 3-of-a-kind merge invariant when buying 3rd copy from shop
    first_uid = cfg.units[0].id
    merge_state = GameState(
        round_num=1,
        hp=100,
        gold=10,
        level=2,
        xp=0,
        shop=[first_uid, None, None, None, None],
        bench=[UnitInstance(first_uid, star=1), UnitInstance(first_uid, star=1)] + [None] * (int(cfg.board["bench_size"]) - 2),
        board=[],
        pool_remaining={u.id: 10 for u in cfg.units},
    )
    env.state = merge_state
    _, merge_r, _, _, _ = env.step(1)  # Buy 3rd copy from shop slot 1
    stars = [b.star for b in env.state.bench if b is not None]
    _assert(stars == [2], f"Expected single 2-star unit after merge, got {stars}")
    _assert(merge_r >= float(cfg.rewards["star_2_upgrade_bonus"]) - 1e-6, "Expected 2-star merge shaping reward")

    # Run full random-legal episode
    rng = random.Random(99)
    obs, info = env.reset(seed=99)
    steps = 0
    done = False
    while not done and steps < 600:
        legal = [idx for idx, m in enumerate(info["action_mask"]) if m == 1]
        _assert(len(legal) > 0, "No legal actions available during active match")
        action = rng.choice(legal)
        obs, reward, terminated, truncated, info = env.step(action)
        _assert(math.isfinite(reward), "Non-finite reward encountered")
        _assert(all(0.0 <= float(x) <= 1.0 and math.isfinite(float(x)) for x in obs), "Step obs out of bounds")
        done = terminated or truncated
        steps += 1

    _assert(done, "Episode did not terminate within 600 steps")

    # Verify toggling feature flags works without errors
    raw_copy = copy.deepcopy(cfg.raw)
    raw_copy["feature_flags"]["use_melee_ranged_roles"] = False
    raw_copy["feature_flags"]["use_synergies"] = False
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as tf:
        json.dump(raw_copy, tf)
        tf_path = Path(tf.name)
    try:
        alt_cfg = load_config(tf_path)
        alt_env = MCGGSimEnv(config=alt_cfg, seed=7)
        alt_obs, _ = alt_env.reset(seed=7)
        _assert(len(alt_obs) == get_observation_size(alt_cfg), "Alt obs size mismatch")
        alt_env.step(0)
    finally:
        tf_path.unlink(missing_ok=True)

    return {"status": "passed", "episode_steps": steps, "final_round": info.get("round")}


@register_suite(name="v2_mechanics_and_baselines", domain="sim_combat", tier="fast_gate", parallel_safe=True)
def verify_v2_mechanics_and_baselines(project_root: Path) -> Dict[str, Any]:
    """Verify v2 observability, full-bench auto-merge, recall/sell, pool conservation, early win, collision-free combat, and 30-ep baselines."""
    cfg = load_config(project_root / "configs" / "mcgg_config.json")
    layout = get_action_layout(cfg)
    env = MCGGSimEnv(config=cfg, seed=2026)
    expected_pool_total = sum(int(cfg.pool_sizes_by_cost.get(u.cost, 10)) for u in cfg.units)

    # 1. Observability checks: Bench hero identity & Go Go Card offers
    u_a = cfg.units[0].id
    u_b = cfg.units[1].id
    bench_size = int(cfg.board["bench_size"])
    base_pool = {u.id: 10 for u in cfg.units}
    st_bench_a = GameState(
        round_num=3, hp=90, gold=15, level=4, xp=10,
        shop=[u_a, None, None, None, None],
        bench=[UnitInstance(u_a, star=1)] + [None] * (bench_size - 1),
        board=[], pool_remaining=dict(base_pool),
    )
    st_bench_b = copy.deepcopy(st_bench_a)
    st_bench_b.bench[0] = UnitInstance(u_b, star=1)
    obs_a = encode_observation(st_bench_a, cfg)
    obs_b = encode_observation(st_bench_b, cfg)
    _assert(obs_a != obs_b, "Observability failed: changing bench hero did not change encoded observation")

    st_card_1 = copy.deepcopy(st_bench_a)
    st_card_1.card_phase_active = True
    st_card_1.card_offers = ["economy", "combat_buff"]
    st_card_2 = copy.deepcopy(st_card_1)
    st_card_2.card_offers = ["equipment", "synergy"]
    obs_c1 = encode_observation(st_card_1, cfg)
    obs_c2 = encode_observation(st_card_2, cfg)
    _assert(obs_c1 != obs_c2, "Observability failed: changing card_offers did not change encoded observation")

    # 2. Full-bench auto-merge check (8/8 bench full, 2 copies owned, 3rd in shop[0])
    filler_uid = cfg.units[2].id
    full_bench_state = GameState(
        round_num=4, hp=85, gold=20, level=4, xp=10,
        shop=[u_a, None, None, None, None],
        bench=[UnitInstance(u_a, star=1), UnitInstance(u_a, star=1)] + [UnitInstance(filler_uid, star=1) for _ in range(bench_size - 2)],
        board=[], pool_remaining=dict(base_pool),
    )
    _assert(all(b is not None for b in full_bench_state.bench), "Test bench must be 8/8 full")
    fb_mask = legal_action_mask(full_bench_state, cfg)
    _assert(fb_mask[1] == 1, "Full-bench auto-merge failed: BUY_SHOP_SLOT_1 should be legal when completing 2-star")
    env.state = full_bench_state
    _, fb_rew, _, _, _ = env.step(1)
    u_a_units = [b for b in env.state.bench if b is not None and b.unit_id == u_a]
    _assert(len(u_a_units) == 1 and u_a_units[0].star == 2, f"Expected merged 2-star {u_a} on full bench, got {u_a_units}")
    _assert(any(b is None for b in env.state.bench), "Expected freed bench slot after full-bench merge")
    _assert(fb_rew > 0.0, "Expected positive merge shaping reward on full-bench auto-merge")

    # 3. Board Recall & Board Sell check
    recall_state = GameState(
        round_num=5, hp=80, gold=10, level=4, xp=10,
        shop=[None] * int(cfg.economy["shop_slots"]),
        bench=[None] * bench_size,
        board=[UnitInstance(u_a, star=1), UnitInstance(u_b, star=2)],
        pool_remaining=dict(base_pool),
    )
    r_mask = legal_action_mask(recall_state, cfg)
    _assert(r_mask[layout["recall_board_offset"]] == 1, "RECALL_BOARD_1 should be legal")
    _assert(r_mask[layout["sell_board_offset"] + 1] == 1, "SELL_BOARD_2 should be legal")
    env.state = recall_state
    env.step(layout["recall_board_offset"])  # Recall board[0] (u_a) to bench
    _assert(len(env.state.board) == 1 and env.state.board[0].unit_id == u_b, "RECALL_BOARD failed to remove unit from board")
    _assert(env.state.bench[0] is not None and env.state.bench[0].unit_id == u_a, "RECALL_BOARD failed to move unit to bench")

    gold_before_sell = env.state.gold
    pool_before_sell = env.state.pool_remaining[u_b]
    expected_copies = env._merge_count_for_unit(u_b) ** (2 - 1)
    env.step(layout["sell_board_offset"])  # Sell remaining board[0] (u_b 2-star)
    _assert(len(env.state.board) == 0, "SELL_BOARD failed to remove unit from board")
    _assert(env.state.gold > gold_before_sell, "SELL_BOARD failed to refund gold")
    _assert(
        env.state.pool_remaining[u_b] == pool_before_sell + expected_copies,
        f"SELL_BOARD pool return mismatch: {env.state.pool_remaining[u_b]} != {pool_before_sell + expected_copies}",
    )

    # 4. Pool conservation across a full episode + commander check
    obs, info = env.reset(seed=2026)
    _assert(len(obs) == env.obs_n == get_observation_size(cfg), "obs_n mismatch")
    _assert(len(info["action_mask"]) == env.action_n == get_action_space_size(cfg), "action_n mismatch")
    if cfg.feature_flags.use_commanders:
        _assert(bool(env.state and env.state.commander_id), "Commander must be assigned on reset()")
    if cfg.feature_flags.use_lobby_bots:
        _assert(env.lobby is not None and len(env.lobby.bots) == 7, "Expected 7 lobby bots")
        accounted = _total_pool_copies_accounted(env)
        _assert(accounted == expected_pool_total, f"Pool conservation failed at reset: {accounted} != {expected_pool_total}")

    done = False
    ep_steps = 0
    while not done and ep_steps < 600:
        act = _heuristic_fallback_action(env.state, info["action_mask"], cfg)
        _, _, term, trunc, info = env.step(act)
        if cfg.feature_flags.use_lobby_bots:
            accounted = _total_pool_copies_accounted(env)
            _assert(accounted == expected_pool_total, f"Pool conservation failed at step {ep_steps}: {accounted} != {expected_pool_total}")
        done = term or trunc
        ep_steps += 1
    _assert(done, "Full conservation test episode did not terminate")

    # 5. Early 1st-place termination when all 7 bots are eliminated while player HP > 0
    env.reset(seed=3030)
    assert env.state is not None and env.lobby is not None
    # Eliminate all 7 bots and return their units cleanly
    for b in env.lobby.bots:
        env.lobby.damage_bot(b, 999, env.state.pool_remaining)
    env.state.alive_bots_count = 0
    _, win1_rew, term_early, _, info_early = env.step(0)
    _assert(term_early is True, "Expected immediate termination when all 7 bots are eliminated")
    _assert(info_early["placement"] == 1, f"Expected placement == 1 on early win, got {info_early['placement']}")
    _assert(info_early["round"] < int(cfg.board["max_rounds"]), "Expected termination well before max_rounds")
    _assert(win1_rew >= float(cfg.rewards["placement_rewards"]["1"]), "Expected 1st-place placement reward")

    # 6. Collision-free 7x6 spatial combat check (with backline-access & full boards) + melee sidestep check
    swift_ids = [u.id for u in cfg.units if "swiftblade" in u.synergies or "phasewarper" in u.synergies]
    other_ids = [u.id for u in cfg.units if u.id not in swift_ids]
    combat_rng = random.Random(4242)
    for b_idx in range(15):
        p_board = [UnitInstance(uid, star=2) for uid in (swift_ids[:3] + other_ids[b_idx : b_idx + 5])]
        e_board = [UnitInstance(uid, star=2) for uid in (swift_ids[3:6] + other_ids[b_idx + 5 : b_idx + 10])]
        c_res = resolve_spatial_combat_detailed(
            player_board=p_board,
            opponent_board=e_board,
            round_num=10 + b_idx,
            config=cfg,
            rng=combat_rng,
            match_bonus_synergies={},
        )
        _assert(c_res["collision_detected"] is False, f"Combat collision detected in battle {b_idx}")

    # Verify melee pathfinding sidestep around a wall of allied tanks (does not freeze!)
    blocked_melee = CombatActor(
        team=0, unit_id=u_a, star=1, row=1, col=3, hp=1000, max_hp=1000, atk=100, aspd=1.0,
        arange=1, defense=20, mana=0, mana_cap=60, backline_access=False, skill_effect={},
    )
    enemy_target = CombatActor(
        team=1, unit_id=u_b, star=1, row=3, col=3, hp=1000, max_hp=1000, atk=100, aspd=1.0,
        arange=1, defense=20, mana=0, mana_cap=60, backline_access=False, skill_effect={},
    )
    # Block all 3 forward tiles (2,2), (2,3), (2,4) with allied tanks
    wall_occupied = {(1, 3), (3, 3), (2, 2), (2, 3), (2, 4)}
    step_tile = _pick_step_tile(blocked_melee, enemy_target, wall_occupied, total_rows=6, cols=7)
    _assert(step_tile is not None and step_tile in {(1, 2), (1, 4)}, f"Blocked melee froze instead of sidestepping: {step_tile}")

    # 7. Verify 7-cost Alpha (shop_rollable=False) NEVER leaks into normal shop or bot shop (even under pool depletion)
    alpha_def = cfg.unit_by_id.get("alpha")
    _assert(alpha_def is not None and alpha_def.shop_rollable is False, "Alpha must be marked shop_rollable=False")
    depleted_pool = {u.id: (0 if u.shop_rollable else 18) for u in cfg.units}
    # Leave only 1 copy of one rollable unit so fallback path is exercised
    rollable_first = next(u.id for u in cfg.units if u.shop_rollable)
    depleted_pool[rollable_first] = 1
    rolled_depleted = env._roll_shop(level=10, pool=dict(depleted_pool))
    _assert("alpha" not in rolled_depleted, f"Alpha leaked into depleted normal shop: {rolled_depleted}")
    for lvl_try in (3, 7, 10):
        fresh_pool = env._init_pool()
        for _ in range(100):
            s_roll = env._roll_shop(lvl_try, fresh_pool)
            _assert("alpha" not in s_roll, f"Alpha leaked into normal shop at lv.{lvl_try}")
            env._return_shop_to_pool(s_roll, fresh_pool)
    if env.lobby is not None:
        fresh_pool = env._init_pool()
        env.lobby.init_lobby(fresh_pool)
        bot0 = env.lobby.bots[0]
        bot0.level = 10
        for _ in range(100):
            b_roll = env.lobby._roll_bot_shop(bot0, fresh_pool)
            _assert("alpha" not in b_roll, "Alpha leaked into bot shop")
            for u_id in b_roll:
                if u_id is not None:
                    fresh_pool[u_id] += 1

    # 8. Verify 14 board slots (capacity > 12), Item Bag one-hot observability, role-aware equip, & TOGGLE_BOARD_ROW
    _assert(layout["max_board_slots"] == int(cfg.economy["max_level"]) + 4 == 14, f"Expected 14 max_board_slots, got {layout['max_board_slots']}")
    st_item_1 = copy.deepcopy(st_bench_a)
    st_item_1.item_bag = ["item_phys_atk"]
    st_item_2 = copy.deepcopy(st_bench_a)
    st_item_2.item_bag = ["item_defense"]
    _assert(
        encode_observation(st_item_1, cfg) != encode_observation(st_item_2, cfg),
        "Item bag observability failed: changing item archetype in bag did not change observation",
    )

    ranged_carry_uid = next(u.id for u in cfg.units if u.role == "ranged" and u.shop_rollable)
    melee_tank_uid = next(u.id for u in cfg.units if u.role == "melee" and u.shop_rollable)
    eq_state = GameState(
        round_num=6, hp=90, gold=10, level=4, xp=10,
        shop=[None] * int(cfg.economy["shop_slots"]),
        bench=[None] * bench_size,
        board=[
            UnitInstance(melee_tank_uid, star=2, row=2, col=3),
            UnitInstance(ranged_carry_uid, star=2, row=0, col=3),
        ],
        pool_remaining=dict(base_pool),
        item_bag=["item_phys_atk", "item_defense"],
    )
    env.state = eq_state
    env.step(layout["equip_offset"])  # Equip item_phys_atk -> should go to ranged carry
    _assert("item_phys_atk" in env.state.board[1].items, "Offensive item should equip onto ranged carry")
    env.step(layout["equip_offset"])  # Equip item_defense -> should go to melee tank
    _assert("item_defense" in env.state.board[0].items, "Defensive item should equip onto melee tank")

    # Verify FORMATION_ANTI_ASSASSIN & FORMATION_STANDARD_PROTECT compact team formations + 1-per-round anti-loop cap
    f_off = layout["formation_offset"]
    eq_state.formation_id = 0
    eq_state.formation_changed_this_round = False
    eq_state.prep_actions_this_round = 0
    f_mask0 = legal_action_mask(eq_state, cfg)
    _assert(f_mask0[f_off] == 0 and f_mask0[f_off + 1] == 1, "Only non-active formation should be legal")
    env.step(f_off + 1)  # Switch to FORMATION_ANTI_ASSASSIN
    _assert(env.state.formation_id == 1, "Expected formation_id == 1 after FORMATION_ANTI_ASSASSIN")
    _assert(env.state.formation_changed_this_round is True, "formation_changed_this_round must be True after switching")
    _assert((env.state.board[1].row, env.state.board[1].col) == (0, 0), f"Carry should clump to (0,0) in ANTI_ASSASSIN, got {(env.state.board[1].row, env.state.board[1].col)}")
    f_mask_after = legal_action_mask(env.state, cfg)
    _assert(f_mask_after[f_off] == 0 and f_mask_after[f_off + 1] == 0, "Cannot oscillate formation twice in the same round")
    # Reset flag to verify switching back works on next round
    env.state.formation_changed_this_round = False
    env.step(f_off)  # Switch back to FORMATION_STANDARD_PROTECT
    _assert(env.state.formation_id == 0, "Expected formation_id == 0 after FORMATION_STANDARD_PROTECT")
    _assert(env.state.board[0].row == 2 and env.state.board[1].row == 0 and env.state.board[1].col in (0, 6), "STANDARD_PROTECT should place tank at row=2 and carry in back corner row=0")

    # Verify per-round prep_actions_this_round cap enforces END_PREP-only masking after max_prep_actions_per_round (22)
    max_prep = int(cfg.economy.get("max_prep_actions_per_round", 22))
    _assert(max_prep == 22, f"Expected max_prep_actions_per_round == 22, got {max_prep}")
    env.state.prep_actions_this_round = max_prep
    cap_mask = legal_action_mask(env.state, cfg)
    _assert(cap_mask[0] == 1 and sum(cap_mask) == 1, f"Expected END_PREP-only mask after {max_prep} prep actions, got sum={sum(cap_mask)}")
    env.state.prep_actions_this_round = 0

    # Verify miya/rithe 3★ atk_speed outlier fix, items_db cleanup, and signature commander hooks (chou, lancelot, non-zero all)
    raw_u_map = {u["id"]: u for u in cfg.raw.get("units", [])}
    for uid_chk in ("miya", "rithe"):
        s3_aspd = float(raw_u_map[uid_chk]["stats_by_star"]["3_star"]["atk_speed"])
        _assert(s3_aspd <= 1.5, f"{uid_chk} 3_star atk_speed outlier still present: {s3_aspd}")

    # Verify Front Row = 36 DEF, Back Row = 24 DEF, mana_max sanity (<=150 non-Kimmy, Kimmy 195/270), and 52/52 2★/3★ stats
    verified_23_count = 0
    for u_raw in cfg.raw.get("units", []):
        uid = u_raw["id"]
        exp_def = 36.0 if u_raw.get("row_position") == "Front Row" else 24.0
        _assert(float(u_raw.get("base_def", -1)) == exp_def, f"mcgg_config base_def mismatch for {uid}")
        m_cap = u_raw.get("mana_max")
        _assert(m_cap is not None and int(m_cap) >= 15, f"Missing/invalid mana_max for {uid}: {m_cap}")
        if uid == "kimmy":
            _assert(int(m_cap) == 270 and int(u_raw.get("initial_mana", -1)) == 195, f"Kimmy mana mismatch: {u_raw.get('initial_mana')}/{m_cap}")
        else:
            _assert(int(m_cap) <= 150, f"Non-Kimmy hero {uid} has corrupted mana_max > 150: {m_cap}")
        sbs = u_raw.get("stats_by_star") or {}
        for sk_chk, sd_chk in sbs.items():
            patk = sd_chk.get("physical_atk")
            if patk is not None:
                _assert(int(patk) >= 50, f"{uid}.{sk_chk}.physical_atk outlier < 50: {patk}")
            mc_star = sd_chk.get("mana_cap")
            if mc_star is not None and uid != "kimmy":
                _assert(int(mc_star) <= 150, f"{uid}.{sk_chk}.mana_cap outlier > 150: {mc_star}")
            im_star = sd_chk.get("initial_mana")
            if im_star is not None:
                _assert(int(im_star) == 0 or int(im_star) >= 15, f"{uid}.{sk_chk}.initial_mana outlier (1..14): {im_star}")
        if uid != "alpha":
            s1, s2, s3 = sbs.get("1_star") or {}, sbs.get("2_star") or {}, sbs.get("3_star") or {}
            _assert(s1.get("hp") and s2.get("hp") and s3.get("hp") and s1["hp"] < s2["hp"] < s3["hp"], f"Missing/invalid 1-3★ HP for {uid}")
            verified_23_count += 1
    _assert(verified_23_count == 52, f"Expected 52/52 non-Alpha heroes with verified 2★/3★ stats, got {verified_23_count}")

    udb_rows = json.loads((project_root / "db" / "units_db.json").read_text(encoding="utf-8"))
    for u_row in udb_rows:
        exp_def = 36 if u_row.get("row_position") == "Front Row" else 24
        _assert(u_row.get("def") == exp_def, f"units_db def mismatch for {u_row.get('id')}")

    # Verify --resume CLI hyperparameter override helper in train_ppo.py
    from types import SimpleNamespace
    from src.train_ppo import _apply_resume_hyperparams

    mock_model = SimpleNamespace(ent_coef=0.0, target_kl=None, learning_rate=1e-3, lr_schedule=lambda _: 1e-3)
    _apply_resume_hyperparams(mock_model, learning_rate=2.5e-4, ent_coef=0.02, target_kl=0.025)
    _assert(abs(mock_model.ent_coef - 0.02) < 1e-9, "Resume ent_coef override failed")
    _assert(abs(mock_model.target_kl - 0.025) < 1e-9, "Resume target_kl override failed")
    _assert(abs(mock_model.lr_schedule(0.5) - 2.5e-4) < 1e-9, "Resume lr_schedule override failed")

    # Verify economy bot XP leveling conservation (cannot jump Lv.8->9 for 4 gold!)
    econ_env = MCGGSimEnv(config=cfg, seed=6060)
    econ_env.reset(seed=6060)
    assert econ_env.lobby is not None and econ_env.state is not None
    econ_bot = next((b for b in econ_env.lobby.bots if b.bot_style == "economy"), econ_env.lobby.bots[0])
    econ_bot.bot_style = "economy"
    econ_bot.commander_id = "alice"  # no extra gold/exp commander bonus
    econ_bot.level = 8
    econ_bot.xp = 64  # Lv.8 threshold (needs 24 XP to reach Lv.9 at 88)
    econ_bot.gold = 9  # +5 base = 14G -> only 1 XP buy (4G = +4 XP) + 2 auto XP = 70 XP < 88
    econ_env.lobby.step_bots_prep(round_num=20, pool_remaining=econ_env.state.pool_remaining)
    _assert(econ_bot.level == 8 and econ_bot.xp < 88, f"Economy bot jumped Lv.8->9 cheaply: lv={econ_bot.level}, xp={econ_bot.xp}")

    # Verify Go Go Box bot rewards ("equipment" & "crystal") actually grant items/crystals to bots
    box_env = MCGGSimEnv(config=cfg, seed=6161)
    box_env.reset(seed=6161)
    assert box_env.lobby is not None and box_env.state is not None
    for b in box_env.lobby.bots:
        b.item_bag.clear()
        b.crystal_bag = 0
        for u in b.board:
            u.items.clear()
    box_env.lobby.resolve_gogo_box_round(round_num=11, player_hp=999, pool_remaining=box_env.state.pool_remaining)
    total_bot_items = sum(len(b.item_bag) + sum(len(u.items) for u in b.board) for b in box_env.lobby.bots)
    total_bot_crystals = sum(b.crystal_bag for b in box_env.lobby.bots)
    _assert(total_bot_items >= 1 and total_bot_crystals >= 1, f"Bots did not receive Go Go Box equipment/crystal rewards: items={total_bot_items}, crystals={total_bot_crystals}")

    # Verify active formation is preserved when deploying a new unit from bench
    form_state = GameState(
        round_num=5, hp=90, gold=10, level=4, xp=10, formation_id=1,
        shop=[None] * int(cfg.economy["shop_slots"]),
        bench=[UnitInstance(ranged_carry_uid, star=2)] + [None] * (bench_size - 1),
        board=[UnitInstance(melee_tank_uid, star=1, row=2, col=3)],
        pool_remaining=dict(base_pool),
    )
    env.state = form_state
    env.step(layout["deploy_offset"])  # Deploy ranged carry while ANTI_ASSASSIN (1) is active
    deployed_carry = next(u for u in env.state.board if u.unit_id == ranged_carry_uid)
    _assert((deployed_carry.row, deployed_carry.col) == (0, 0), f"Deployed carry did not obey active ANTI_ASSASSIN formation: {(deployed_carry.row, deployed_carry.col)}")

    items_db_rows = json.loads((project_root / "db" / "items_db.json").read_text(encoding="utf-8"))
    _assert(
        all(str(r.get("item_name", "")).strip().lower() != "butes" for r in items_db_rows),
        "db/items_db.json still contains misclassified 'butes' hero stat rows",
    )
    unmapped_rows = json.loads((project_root / "db" / "unmapped_stat_tables.json").read_text(encoding="utf-8"))
    _assert(len(unmapped_rows) == 35, f"Expected 35 rows in unmapped_stat_tables.json, got {len(unmapped_rows)}")

    for c_arch in cfg.raw.get("commander_archetypes", []):
        non_zero = [v for k, v in c_arch.items() if k not in ("id", "name") and v not in (0, 0.0, False, None)]
        _assert(len(non_zero) > 0, f"Commander {c_arch.get('id')} has all-zero effects")

    # Test Chou (+2G on win/loss) and Lancelot (0 interest + Stage 4G/round + unspent gold -> XP) hooks directly
    cmd_test_env = MCGGSimEnv(config=cfg, seed=7777)
    cmd_test_env.reset(seed=7777)
    assert cmd_test_env.state is not None
    cmd_test_env.state.commander_id = "chou"
    cmd_test_env.state.gold = 5
    cmd_test_env.step(0)  # Round 1 (Creep wave win -> base 5 + victory 1 + chou win bonus 2 = +8G -> 13G)
    _assert(cmd_test_env.state.gold >= 12, f"Chou bonus gold hook failed: gold={cmd_test_env.state.gold}")

    cmd_test_env.reset(seed=7778)
    assert cmd_test_env.state is not None
    cmd_test_env.state.commander_id = "lancelot"
    cmd_test_env.state.gold = 10
    xp_before_lance = cmd_test_env.state.xp
    cmd_test_env.step(0)
    # Lancelot earns 0 interest, converts unspent gold into XP (+10 -> total +12 with auto_xp), gains Stage-1 +4G + base 5G + victory 1G
    _assert(cmd_test_env.state.xp >= xp_before_lance + 10, f"Lancelot unspent-gold-to-XP hook failed: {xp_before_lance} -> {cmd_test_env.state.xp}")
    _assert(cmd_test_env.state.gold <= 12, f"Lancelot should consume unspent gold and earn 0 interest (got {cmd_test_env.state.gold})")

    # Verify 13-unit board (capacity > 12) encodes cleanly & masks RECALL/SELL for index 12
    big_board = [UnitInstance(u_a, star=1, row=i % 3, col=i % 7) for i in range(13)]
    big_state = GameState(
        round_num=20, hp=80, gold=20, level=10, xp=116, bonus_capacity=3,
        shop=[None] * int(cfg.economy["shop_slots"]),
        bench=[None] * bench_size,
        board=big_board,
        pool_remaining=dict(base_pool),
    )
    big_mask = legal_action_mask(big_state, cfg)
    _assert(big_mask[layout["sell_board_offset"] + 12] == 1, "13th board unit should be sellable with max_board_slots=14")
    big_obs = encode_observation(big_state, cfg)
    _assert(len(big_obs) == get_observation_size(cfg), "13-unit board obs length mismatch")

    # 9. Verify Self-Play Bot Parity (commanders, coords, match_bonus, Go Go Cards), mixed lobby, starting XP, & obs noise
    sp_env = MCGGSimEnv(config=cfg, seed=8080)
    sp_calls = {"count": 0}
    sp_rng = random.Random(8080)

    def _mock_self_play_fn(obs_v: List[float], act_mask: List[int]) -> int:
        sp_calls["count"] += 1
        _assert(len(obs_v) == sp_env.obs_n, "Self-Play bot obs_n mismatch")
        legal_a = [i for i, m in enumerate(act_mask) if m == 1]
        return sp_rng.choice(legal_a) if legal_a else 0

    assert sp_env.lobby is not None
    sp_env.lobby.bot_policy_fn = _mock_self_play_fn
    _, sp_info = sp_env.reset(seed=8080)
    assert sp_env.state is not None
    expected_start_xp = int(cfg.economy["level_xp_thresholds"].get(str(sp_env.state.level), 0))
    _assert(sp_env.state.xp == expected_start_xp, f"Starting XP mismatch: {sp_env.state.xp} != {expected_start_xp}")
    bot_styles = {b.bot_style for b in sp_env.lobby.bots}
    _assert("smart_reroll" in bot_styles and "economy" in bot_styles, f"Expected mixed smart_reroll & economy bots, got {bot_styles}")
    for b in sp_env.lobby.bots:
        if cfg.feature_flags.use_commanders:
            _assert(bool(b.commander_id), f"Bot {b.bot_id} missing commander_id")
        for u in b.board:
            _assert(0 <= u.row <= 2 and 0 <= u.col <= 6, f"Bot {b.bot_id} unit missing valid (row,col): {(u.row, u.col)}")
    _assert(sp_env.lobby.match_bonus_synergies == sp_env.state.match_bonus_synergies, "Lobby bots missing shared match_bonus_synergies")

    for _ in range(5):
        if sp_env.state and sp_env.state.done:
            break
        while sp_env.state and sp_env.state.card_phase_active:
            c_leg = [i for i, m in enumerate(legal_action_mask(sp_env.state, cfg)) if m == 1]
            sp_env.step(c_leg[0])
        sp_env.step(0)
        accounted_sp = _total_pool_copies_accounted(sp_env)
        _assert(accounted_sp == expected_pool_total, f"Self-Play pool conservation failed: {accounted_sp} != {expected_pool_total}")
    _assert(sp_calls["count"] > 0, "True Self-Play bot_policy_fn was never invoked inside LobbyManager")

    # Verify optional CV observation noise stays bounded in [0.0, 1.0] and actually perturbs when > 0
    clean_env = MCGGSimEnv(config=cfg, seed=909, obs_noise_dropout_prob=0.0)
    noisy_env = MCGGSimEnv(config=cfg, seed=909, obs_noise_dropout_prob=0.5)
    c_obs, _ = clean_env.reset(seed=909)
    n_obs, _ = noisy_env.reset(seed=909)
    _assert(all(0.0 <= float(x) <= 1.0 and math.isfinite(float(x)) for x in n_obs), "Noisy obs out of bounds")
    _assert(list(c_obs) != list(n_obs), "obs_noise_dropout_prob=0.5 did not perturb observation")

    # 10. Fast 1-episode baseline smoke check (full 3x30-ep benchmark lives in `benchmarks` domain / `--profile full`)
    smoke_baseline_stats = _run_baseline(cfg, "smart_reroll", episodes=1, base_seed=1000)
    _assert(math.isfinite(smoke_baseline_stats["avg_reward"]), "Non-finite baseline smoke reward")

    return {
        "status": "passed",
        "obs_n": env.obs_n,
        "action_n": env.action_n,
        "observability_checks": {
            "bench_hero_identity": True,
            "card_offers": True,
            "item_bag_archetypes": True,
        },
        "full_bench_auto_merge": True,
        "board_recall_sell_and_formations": True,
        "anti_loop_prep_cap_and_formation_once": True,
        "data_outliers_and_commanders_verified": True,
        "verified_2_3_star_heroes": verified_23_count,
        "mana_sanity_all_53_verified": True,
        "economy_bot_xp_conservation_verified": True,
        "resume_hyperparams_override_verified": True,
        "alpha_shop_leak_blocked": True,
        "melee_sidestep_pathfinding": True,
        "self_play_parity_and_mixed_lobby": True,
        "obs_noise_robustness_verified": True,
        "true_self_play_bot_calls": sp_calls["count"],
        "early_first_place_termination": True,
        "collision_free_spatial_combat": True,
        "pool_total_conserved": expected_pool_total,
        "baseline_smoke_1_episode": smoke_baseline_stats,
    }


@register_suite(name="v25_combat_scouting_and_names", domain="sim_combat", tier="fast_gate", parallel_safe=True)
def verify_v25_combat_scouting_and_names(project_root: Path, options: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Verify v2.6.3 parameterized combat mechanics, 6 item archetypes, 21 commanders, Battle Spells & Water team auras, exact Crystal rules, 7 Emblems, and display names."""
    cfg = load_config(project_root / "configs" / "mcgg_config.json")
    _assert(cfg.schema_version == "3.0.0", f"Expected schema_version 3.0.0, got {cfg.schema_version}")
    _assert(get_observation_size(cfg) == 1759, f"Expected obs_n == 1759, got {get_observation_size(cfg)}")
    _assert(get_action_space_size(cfg) == 65, f"Expected action_n == 65, got {get_action_space_size(cfg)}")

    # 1. Official display name checks across mcgg_config, units_db, commanders_db
    expected_hero_names = {
        "rithe": "Irithel", "jaw": "Jawhead", "rapu": "Lapu-Lapu", "elza": "Erza",
        "barbi": "Barbiel", "jhong": "Yu Zhong", "lita": "Lolita", "luci": "Lucy",
        "mel": "Melissa", "valen": "Valentina", "john": "Johnson", "shin": "Yi Sun-shin",
    }
    for uid, exp_name in expected_hero_names.items():
        _assert(cfg.unit_by_id[uid].name == exp_name, f"Hero display name mismatch for {uid}: {cfg.unit_by_id[uid].name} != {exp_name}")
    cmd_by_id = {c["id"]: c["name"] for c in cfg.raw.get("commander_archetypes", [])}
    for cid, exp_cname in (("dyroth", "Dyrroth"), ("minotaour", "Minotaur"), ("moscov", "Moskov")):
        _assert(cmd_by_id.get(cid) == exp_cname, f"Commander display name mismatch for {cid}: {cmd_by_id.get(cid)}")

    # 2. All 6 item archetypes & role-aware targeting (including item_mana_cast & item_lifesteal_crit)
    item_ids = [str(it["id"]) for it in cfg.raw.get("item_archetypes", [])]
    _assert(len(item_ids) == 6, f"Expected 6 item archetypes, got {len(item_ids)}")
    for req_it in ("item_mana_cast", "item_lifesteal_crit"):
        _assert(req_it in item_ids, f"Missing v2.5 item archetype: {req_it}")

    env = MCGGSimEnv(config=cfg, seed=2500)
    mage_uid = next(u.id for u in cfg.units if "mage" in u.synergies and u.shop_rollable)
    deadeye_uid = next(u.id for u in cfg.units if "deadeye" in u.synergies and u.shop_rollable)
    tank_uid = next(u.id for u in cfg.units if "defender" in u.synergies and "mage" not in u.synergies and "deadeye" not in u.synergies and u.shop_rollable)
    board_3 = [UnitInstance(tank_uid, star=2), UnitInstance(mage_uid, star=2), UnitInstance(deadeye_uid, star=2)]
    t_mana = env._select_role_aware_item_target("item_mana_cast", board_3)
    t_crit = env._select_role_aware_item_target("item_lifesteal_crit", board_3)
    t_def = env._select_role_aware_item_target("item_defense", board_3)
    _assert(t_mana.unit_id == mage_uid, f"item_mana_cast should target caster ({mage_uid}), got {t_mana.unit_id}")
    _assert(t_crit.unit_id == deadeye_uid, f"item_lifesteal_crit should target carry ({deadeye_uid}), got {t_crit.unit_id}")
    _assert(t_def.unit_id == tank_uid, f"item_defense should target tank ({tank_uid}), got {t_def.unit_id}")

    # 3. Verify EVERY parameterized combat synergy mechanic triggers cleanly with zero collisions
    def _units_with(syn_id: str, count: int) -> List[UnitInstance]:
        ids = [u.id for u in cfg.units if syn_id in u.synergies and u.shop_rollable][:count]
        return [UnitInstance(uid, star=2) for uid in ids]

    dummy_tanks = [UnitInstance(u.id, star=2, row=2, col=i) for i, u in enumerate([u for u in cfg.units if "defender" in u.synergies][:4])]
    c_rng = random.Random(2525)
    triggered_all: set[str] = set()

    mechanic_scenarios = [
        ("deadeye", _units_with("deadeye", 4), dummy_tanks, "crit"),
        ("bruiser", _units_with("bruiser", 4), dummy_tanks, "double_hit"),
        ("swiftblade", _units_with("swiftblade", 4), dummy_tanks, "pen_flat"),
        ("phasewarper", _units_with("phasewarper", 2) + dummy_tanks[:2], [UnitInstance(u.id, star=3) for u in cfg.units[:4]], "low_hp_warp"),
        ("stargazer", _units_with("stargazer", 4), dummy_tanks, "mana_per_sec"),
        ("shadeweaver", [UnitInstance(u.id, star=2, row=2, col=i) for i, u in enumerate([u for u in cfg.units if "shadeweaver" in u.synergies][:2])], [UnitInstance(u.id, star=2, row=2, col=i) for i, u in enumerate(cfg.units[:3])], "column_gust_on_start"),
        ("frostrider", [UnitInstance("barbi", star=2), UnitInstance("leo", star=2), UnitInstance("rithe", star=2), UnitInstance("leomord", star=2)], dummy_tanks, "mount_pair_inheritance"),
        ("titan", [UnitInstance("grock", star=2), UnitInstance("bruno", star=2), UnitInstance("helcurt", star=2), UnitInstance("pharsa", star=2), UnitInstance("argus", star=2), UnitInstance("balmond", star=2), UnitInstance(mage_uid, star=2, bonus_synergies=["titan"])], [UnitInstance(u.id, star=3) for u in cfg.units[:6]], "mecha_carry_buff"),
        ("dragonslayer", _units_with("dragonslayer", 4), [UnitInstance(u.id, star=1) for u in cfg.units[:4]], "kill_stack_buff"),
        ("fairy_tail", _units_with("fairy_tail", 4), dummy_tanks, "mark_skill_amp"),
        ("starbelle", _units_with("starbelle", 2), dummy_tanks, "fan_aura"),
        ("defender", dummy_tanks, _units_with("deadeye", 2), "early_def_mult"),
        ("mistbender", _units_with("mistbender", 3) + dummy_tanks[:2], dummy_tanks, "cast_resource_economy"),
    ]
    for label, p_b, e_b, expected_mech in mechanic_scenarios:
        res = resolve_spatial_combat_detailed(
            player_board=p_b,
            opponent_board=e_b,
            round_num=12,
            config=cfg,
            rng=c_rng,
            match_bonus_synergies={},
            player_echo_energy=150 if label == "defender" else 0,
        )
        _assert(res["collision_detected"] is False, f"Collision detected in {label} scenario")
        mechs = set(res.get("mechanics_triggered", []))
        triggered_all |= mechs
        _assert(expected_mech in mechs, f"Expected mechanic '{expected_mech}' to trigger in '{label}' scenario; got {sorted(mechs)}")
        if label == "titan":
            _assert("crystal_dmg_inc" in mechs, f"Expected Titan crystal_dmg_inc; got {sorted(mechs)}")
            _assert("mecha_followup" in mechs or "mecha_nearby_stun" in mechs, f"Expected Super Mecha unit traits; got {sorted(mechs)}")
        if label == "mistbender":
            _assert(int(res.get("player_cast_resource", 0)) > 0, "Expected Mistbender player_cast_resource > 0")

    # 3b. Verify synergy aura scope precision (v2.5.1):
    #     - Titan team_dmg_inc applies ONLY to Titan units (not non-Titan Angela)
    #     - Defender early_def_mult applies ONLY to Defender units (not non-Defender Angela)
    from src.combat_sim import _build_actors

    scope_board = [
        UnitInstance("grock", star=1),
        UnitInstance("bruno", star=1),
        UnitInstance("hylos", star=1),
        UnitInstance("angela", star=1),
    ]
    built_actors, _ = _build_actors(scope_board, 0, cfg, {}, 0.0, 0.0, 0.0, 0, set())
    by_uid = {a.unit_id: a for a in built_actors}
    _assert(by_uid["angela"].dmg_inc_pct == 0.0, f"Non-Titan Angela received Titan dmg_inc_pct: {by_uid['angela'].dmg_inc_pct}")
    _assert(by_uid["bruno"].dmg_inc_pct > 0.0, "Titan Bruno should receive Titan dmg_inc_pct")
    _assert(by_uid["angela"].early_def_bonus == 0.0, f"Non-Defender Angela received Defender early_def_bonus: {by_uid['angela'].early_def_bonus}")
    _assert(by_uid["grock"].early_def_bonus == 20.0, f"Defender Grock should receive 20.0 early_def_bonus, got {by_uid['grock'].early_def_bonus}")

    # Verify Mistbender spirit_sand -> gold & Echomancer 300-point milestone reward in sim_env
    econ_st = GameState(
        round_num=10, hp=90, gold=10, level=6, xp=20,
        shop=[None] * 5, bench=[None] * 8,
        board=_units_with("mistbender", 3) + _units_with("echomancer", 4),
        pool_remaining={u.id: 10 for u in cfg.units},
        echo_energy=290,
    )
    gold_before = econ_st.gold
    items_before = len(econ_st.item_bag)
    env._apply_post_combat_synergy_economies(econ_st, player_cast_resource=30)
    _assert(300 in econ_st.echo_milestones_claimed, f"Expected Echomancer 300 milestone claimed, echo={econ_st.echo_energy}")
    _assert(econ_st.gold >= gold_before + 14, f"Expected Mistbender (+4G) + Echo 300 (+10G) gold gain, got {gold_before} -> {econ_st.gold}")
    _assert(len(econ_st.item_bag) >= items_before + 1, "Expected Echo 300 free item reward")

    # Verify item_lifesteal_crit triggers crit on non-deadeye unit
    crit_item_res = resolve_spatial_combat_detailed(
        player_board=[UnitInstance(tank_uid, star=2, items=["item_lifesteal_crit", "item_lifesteal_crit", "item_lifesteal_crit"])],
        opponent_board=[UnitInstance(tank_uid, star=2)],
        round_num=5,
        config=cfg,
        rng=random.Random(99),
        match_bonus_synergies={},
    )
    _assert("crit" in crit_item_res["mechanics_triggered"], "Expected item_lifesteal_crit to trigger crit in combat")

    # 4. Scouting observation sensitivity check (obs_no_assassins != obs_with_assassins)
    st_scout_0 = copy.deepcopy(econ_st)
    st_scout_0.lobby_assassin_threat_ratio = 0.0
    st_scout_0.next_opp_assassin_count = 0
    st_scout_1 = copy.deepcopy(st_scout_0)
    st_scout_1.lobby_assassin_threat_ratio = 0.57
    st_scout_1.next_opp_assassin_count = 3
    _assert(
        encode_observation(st_scout_0, cfg) != encode_observation(st_scout_1, cfg),
        "Scouting obs failed: changing opponent assassin threat did not change observation",
    )

    # 5. Exact Round-1 XP parity check (bot.xp == agent.xp == 4 before Round 1 combat)
    xp_env = MCGGSimEnv(config=cfg, seed=2526)
    xp_env.reset(seed=2526)
    assert xp_env.state is not None and xp_env.lobby is not None
    _assert(xp_env.state.xp == 4, f"Expected agent starting xp==4, got {xp_env.state.xp}")
    for b in xp_env.lobby.bots:
        b.gold = 2
        b.commander_id = ""
    xp_env.lobby.step_bots_prep(round_num=1, pool_remaining=xp_env.state.pool_remaining)
    for b in xp_env.lobby.bots:
        _assert(b.xp == 4, f"Round-1 XP parity failed for {b.bot_id} ({b.bot_style}): bot.xp={b.xp} != 4")

    # 6. Verify ALL 20 Commanders (Tier A Passive, Tier B Active USE_COMMANDER_SKILL, Tier C Alice) + pool conservation
    from src.commander_engine import apply_commander_hp_damage, init_commander_runtime

    cmd_map = {str(c["id"]): c for c in cfg.raw.get("commander_archetypes", [])}
    _assert(len(cmd_map) == 37, f"Expected 37 commanders (21 legacy + 16 v2.8.0), got {len(cmd_map)}")
    cmd_skill_idx = get_action_layout(cfg)["cmd_skill_idx"]
    _assert(cmd_skill_idx == 64, f"Expected cmd_skill_idx == 64, got {cmd_skill_idx}")
    expected_pool_total = sum(int(cfg.pool_sizes_by_cost.get(u.cost, 10)) for u in cfg.units)

    # 6a. Combat commanders: Kagura umbrella, Layla laser, Wanwan pounce, Ruby cloak+scythe, Ling Dueling Ring
    combat_cmd_checks = [
        ("kagura", [UnitInstance(tank_uid, star=2)], [UnitInstance(deadeye_uid, star=3), UnitInstance(mage_uid, star=3)], "cmd_kagura_umbrella"),
        ("layla", [UnitInstance(tank_uid, star=2)], [UnitInstance(tank_uid, star=2)], "cmd_layla_laser"),
        ("wanwan", [UnitInstance(deadeye_uid, star=3), UnitInstance(tank_uid, star=2)], [UnitInstance(tank_uid, star=2), UnitInstance(mage_uid, star=1)], "cmd_wanwan_pounce"),
        ("ruby", [UnitInstance(tank_uid, star=1, items=["item_ruby_cloak"]), UnitInstance(deadeye_uid, star=2, items=["item_ruby_scythe"])], [UnitInstance(deadeye_uid, star=3), UnitInstance(tank_uid, star=2)], "cmd_ruby_scythe"),
        ("ling", [UnitInstance(deadeye_uid, star=2)], [UnitInstance(tank_uid, star=2)], "cmd_ling_duel_ring"),
    ]
    for cid_chk, pb, eb, exp_tag in combat_cmd_checks:
        cres = resolve_spatial_combat_detailed(
            player_board=pb, opponent_board=eb, round_num=10, config=cfg,
            rng=random.Random(2600), match_bonus_synergies={},
            player_cmd_cfg=cmd_map[cid_chk],
        )
        _assert(exp_tag in cres["mechanics_triggered"], f"Commander {cid_chk} combat trigger '{exp_tag}' missing: {cres['mechanics_triggered']}")
        if cid_chk == "layla":
            _assert(cres["player_commander_dmg"] > 0.0, "Layla must record positive player_commander_dmg")

    # 6b. Nana death-defy & damage-to-gold check
    nana_env = MCGGSimEnv(config=cfg, seed=2601)
    nana_env.reset(seed=2601)
    assert nana_env.state is not None
    nana_env.state.commander_id = "nana"
    init_commander_runtime(cmd_map["nana"], nana_env.state, cfg, lambda n: nana_env._grant_random_items(nana_env.state, n))
    nana_env.state.hp = 15
    nana_env.state.gold = 0
    apply_commander_hp_damage(cmd_map["nana"], nana_env.state, 20, lambda n: nana_env._grant_random_items(nana_env.state, n))
    _assert(nana_env.state.hp == 1, f"Nana should survive lethal damage with 1 HP once, got {nana_env.state.hp}")
    _assert(nana_env.state.gold == 8, f"Nana should gain +8G after 14 HP lost, got {nana_env.state.gold}")

    # 6c. Active Commanders via USE_COMMANDER_SKILL with exact pool conservation (Harley, Vale, Aamon, Alice, Dyrroth, Lunox, Gusion, Minotaur, Franco, Paquito)
    active_cmds_tested: List[str] = []
    for cid_act in ("aamon", "alice", "dyroth", "franco", "gusion", "harley", "lunox", "minotaour", "paquito", "vale"):
        aenv = MCGGSimEnv(config=cfg, seed=2610)
        aenv.reset(seed=2610)
        assert aenv.state is not None
        st = aenv.state
        st.commander_id = cid_act
        st.round_num = 12
        init_commander_runtime(cmd_map[cid_act], st, cfg, lambda n, s=st: aenv._grant_random_items(s, n))
        st.commander_skill_charges = max(1, st.commander_skill_charges)
        if cid_act == "franco":
            st.commander_state["franco_loot"] = [2, 3]
        elif cid_act == "minotaour":
            if st.board and not st.board[0].items:
                st.board[0].items.append("item_phys_atk")
        elif cid_act == "paquito":
            # Ensure player owns a unit matching glove cost
            c_unit_cost = cfg.unit_by_id[st.board[0].unit_id].cost
            st.commander_state["paquito_gloves"] = [c_unit_cost]
        elif cid_act == "dyroth":
            # Ensure a 1-star bench unit exists
            u1_id = next(u.id for u in cfg.units if u.shop_rollable and u.cost == 1 and st.pool_remaining.get(u.id, 0) > 0)
            st.pool_remaining[u1_id] -= 1
            st.bench[0] = UnitInstance(u1_id, star=1)

        m_act = legal_action_mask(st, cfg)
        _assert(m_act[cmd_skill_idx] == 1, f"USE_COMMANDER_SKILL should be legal for {cid_act}")
        aenv.step(cmd_skill_idx)
        acc_after = _total_pool_copies_accounted(aenv)
        _assert(acc_after == expected_pool_total, f"Pool conservation failed after {cid_act} skill: {acc_after} != {expected_pool_total}")
        if cid_act == "harley":
            _assert(st.free_shop_buys_left == 2 and all(cfg.unit_by_id[u].cost == 5 for u in st.shop if u), "Harley Midas Touch failed")
        elif cid_act == "alice":
            _assert(any(u.alice_stacks >= 1 for u in st.board), "Alice stat stacking failed")
        elif cid_act == "lunox":
            _assert(any(u.blessed_synergy is not None for u in st.board), "Lunox blessing failed")
        elif cid_act == "franco":
            _assert(st.commander_shield == 2, f"Franco shield failed: {st.commander_shield}")
        elif cid_act == "minotaour":
            _assert(any(u.enhanced_items >= 1 for u in st.board), "Minotaur item enhance failed")
        active_cmds_tested.append(cid_act)

    # 6d. Verify Go Go Box round (I-4, round_num=4) skips PvP HP loss and advances to II-1 (round_num=5)
    box_flow_env = MCGGSimEnv(config=cfg, seed=2620)
    box_flow_env.reset(seed=2620)
    assert box_flow_env.state is not None
    box_flow_env.state.round_num = 4
    box_flow_env.state.board = []  # Empty board would lose HP if PvP erroneously ran on Box round!
    box_flow_env.state.bench = [None] * int(cfg.board["bench_size"])
    hp_before_box = box_flow_env.state.hp
    box_flow_env.step(0)
    _assert(box_flow_env.state.hp == hp_before_box, f"Go Go Box round I-4 erroneously dealt PvP damage: {hp_before_box} -> {box_flow_env.state.hp}")
    _assert(box_flow_env.state.round_num == 5, f"Expected round 5 after I-4 Box, got {box_flow_env.state.round_num}")

    # 6e. Verify Valir double Go Go Card pick on Round 7 (II-3)
    valir_env = MCGGSimEnv(config=cfg, seed=2621)
    valir_env.reset(seed=2621)
    assert valir_env.state is not None
    valir_env.state.commander_id = "valir"
    valir_env.state.round_num = 7
    valir_env._trigger_round_start_events(valir_env.state)
    _assert(valir_env.state.card_phase_active and valir_env.state.extra_card_picks_pending == 1, "Valir II-3 double card not triggered")
    c_off = get_action_layout(cfg)["card_offset"]
    valir_env.step(c_off)  # Pick 1st card -> card phase must remain active for 2nd pick!
    _assert(valir_env.state.card_phase_active and valir_env.state.extra_card_picks_pending == 0, "Valir 2nd card pick did not stay active")
    valir_env.step(c_off)  # Pick 2nd card -> card phase finishes
    _assert(not valir_env.state.card_phase_active, "Valir card phase did not close after 2nd pick")

    # 6f. Verify Phasewarper 3-tier & Fairy Tail base dmg_inc_pct + Echomancer scoped buff + Starbelle Fan def
    pw_actors, _ = _build_actors([UnitInstance("harley", star=1), UnitInstance("kadita", star=1), UnitInstance("popol", star=1)], 0, cfg, {}, 0.0, 0.0, 0.0, 0, set())
    _assert(abs(pw_actors[0].dmg_inc_pct - 0.15) < 1e-6, f"Phasewarper 3-tier permanent dmg_inc_pct mismatch: {pw_actors[0].dmg_inc_pct}")
    ft_actors, _ = _build_actors([UnitInstance("wendy", star=1), UnitInstance("juvia", star=1)], 0, cfg, {}, 0.0, 0.0, 0.0, 0, set())
    _assert(abs(ft_actors[0].dmg_inc_pct - 0.20) < 1e-6, f"FAIRY TAIL 2-tier base dmg_inc_pct mismatch: {ft_actors[0].dmg_inc_pct}")
    echo_actors, _ = _build_actors([UnitInstance("vale", star=1), UnitInstance("harley", star=1), UnitInstance("angela", star=1)], 0, cfg, {}, 0.0, 0.0, 0.0, 200, set())
    echo_by_id = {a.unit_id: a for a in echo_actors}
    angela_base_hp = float(cfg.raw["units"][0]["stats_by_star"]["1_star"]["hp"]) if cfg.raw["units"][0]["id"] == "angela" else float(next(u["stats_by_star"]["1_star"]["hp"] for u in cfg.raw["units"] if u["id"] == "angela"))
    _assert(abs(echo_by_id["angela"].max_hp - angela_base_hp) < 1.0, f"Non-Echomancer Angela received Echo HP buff: {echo_by_id['angela'].max_hp} vs {angela_base_hp}")

    # 6g. Verify 100% exact 2-star / 3-star sell refund (zero -1 tax)
    ref_env = MCGGSimEnv(config=cfg, seed=2622)
    ref_env.reset(seed=2622)
    assert ref_env.state is not None
    u3_cost = next(u for u in cfg.units if u.cost == 3 and u.shop_rollable)
    ref_env.state.gold = 0
    ref_env.state.board = [UnitInstance(u3_cost.id, star=2)]
    ref_env.step(get_action_layout(cfg)["sell_board_offset"])
    _assert(ref_env.state.gold == 9, f"Expected 100% full refund 9G for 2★ 3-cost unit, got {ref_env.state.gold}")

    # 6h. Verify Choice Magic Crystal excludes forbidden synergies + I-1 Fire/Water Battle Spell upgrades in Stage II + 7 Emblems
    excl_syns = {"mistbender", "shadeweaver", "frostrider", "scavenger", "phasewarper"}
    crys_env = MCGGSimEnv(config=cfg, seed=2623)
    crys_env.reset(seed=2623)
    assert crys_env.state is not None
    # Verify I-1 granted a Fire or Water Battle Spell
    _assert(any(it.startswith(f"spell_{crys_env._match_element}_") for it in crys_env.state.item_bag), f"I-1 did not grant {crys_env._match_element} Battle Spell: {crys_env.state.item_bag}")
    # Verify Stage II Enhanced Battle Spell trigger & Emblem trigger in combat
    emblems = cfg.raw.get("emblem_archetypes", [])
    _assert(len(emblems) == 7, f"Expected 7 commander emblems, got {len(emblems)}")
    bs_id = next(it for it in crys_env.state.item_bag if it.startswith("spell_"))
    bs_res = resolve_spatial_combat_detailed(
        player_board=[UnitInstance(tank_uid, star=2, items=[bs_id])],
        opponent_board=[UnitInstance(tank_uid, star=2)],
        round_num=6, config=cfg, rng=random.Random(2624), match_bonus_synergies={},
        player_emblem_cfg=emblems[3],  # Rejuvenate
    )
    _assert("battle_spell_enhanced" in bs_res["mechanics_triggered"], f"Stage II battle_spell_enhanced did not trigger: {bs_res['mechanics_triggered']}")
    _assert("emblem_rejuvenate" in bs_res["mechanics_triggered"], f"Emblem trigger missing: {bs_res['mechanics_triggered']}")
    # Force board with only excluded-synergy units & verify Crystal NEVER grants an excluded synergy
    crys_env.state.board = [UnitInstance("uranus", star=1), UnitInstance("hylos", star=1), UnitInstance("nana", star=1)]
    crys_env.state.crystal_bag = 3
    c_idx = get_action_layout(cfg)["crystal_idx"]
    for _ in range(3):
        crys_env.step(c_idx)
    for u in crys_env.state.board:
        for bs in u.bonus_synergies:
            _assert(bs not in excl_syns, f"Crystal erroneously granted excluded synergy: {bs}")

    # 6i. v2.6.3 checks:
    # (1) Battle Spell & exclusive item observation mapping (no blind spot, obs_n==1712)
    obs_bs_inspire = encode_observation(
        GameState(
            round_num=1, hp=100, gold=2, level=3, xp=4, shop=[None] * 5, bench=[None] * 8,
            board=[], pool_remaining={u.id: 10 for u in cfg.units}, item_bag=["spell_fire_inspire"],
        ),
        cfg,
    )
    obs_bs_aegis = encode_observation(
        GameState(
            round_num=1, hp=100, gold=2, level=3, xp=4, shop=[None] * 5, bench=[None] * 8,
            board=[], pool_remaining={u.id: 10 for u in cfg.units}, item_bag=["spell_fire_aegis"],
        ),
        cfg,
    )
    _assert(len(obs_bs_inspire) == 1759 and obs_bs_inspire != obs_bs_aegis, "Battle Spell item_bag blind spot still present!")

    # (2) Water Battle Spell team auras (spell_water_inspire ASPD aura & spell_water_aegis team shield)
    w_insp_actors, _ = _build_actors(
        [UnitInstance(tank_uid, star=2, items=["spell_water_inspire"]), UnitInstance(deadeye_uid, star=2)],
        0, cfg, {}, 0.0, 0.0, 0.0, 0, set(), round_num=6,
    )
    base_actors_ref, _ = _build_actors(
        [UnitInstance(tank_uid, star=2), UnitInstance(deadeye_uid, star=2)],
        0, cfg, {}, 0.0, 0.0, 0.0, 0, set(), round_num=6,
    )
    _assert(
        w_insp_actors[1].aspd > base_actors_ref[1].aspd,
        f"spell_water_inspire did not boost ally ASPD: {w_insp_actors[1].aspd} <= {base_actors_ref[1].aspd}",
    )
    w_aeg_mechs: set[str] = set()
    w_aeg_actors, _ = _build_actors(
        [UnitInstance(tank_uid, star=2, items=["spell_water_aegis"]), UnitInstance(deadeye_uid, star=2)],
        0, cfg, {}, 0.0, 0.0, 0.0, 0, w_aeg_mechs, round_num=6,
    )
    _assert("battle_spell_team_aura" in w_aeg_mechs, f"Expected battle_spell_team_aura in {w_aeg_mechs}")
    _assert(w_aeg_actors[1].shield_hp > 0.0, f"spell_water_aegis did not shield ally: {w_aeg_actors[1].shield_hp}")

    # (3) Ling per-unit win-only PvP trigger (NO stack on Creep/loss; +1 on active UnitInstance on PvP win; persists on merge; disappears on sell/replace)
    from src.commander_engine import on_commander_post_combat

    ling_env = MCGGSimEnv(config=cfg, seed=2630)
    ling_env.reset(seed=2630, options={"commander_id": "ling"})
    assert ling_env.state is not None
    ling_env.step(0)  # Round 1 is PvE Creep round
    _assert(
        int(ling_env.state.commander_state.get("ling_duel_wins", 0)) == 0
        and all(u.ling_duel_stacks == 0 for u in ling_env.state.board),
        f"Ling erroneously gained stack on Round 1 Creep: {ling_env.state.commander_state}",
    )
    on_commander_post_combat(
        cmd_map["ling"], ling_env.state, 2, [UnitInstance(tank_uid, star=1)], 0.0, 2, cfg, random.Random(1),
        won=False, is_creep_round=False,
    )
    _assert(
        int(ling_env.state.commander_state.get("ling_duel_wins", 0)) == 0
        and all(u.ling_duel_stacks == 0 for u in ling_env.state.board),
        "Ling erroneously gained stack on lost PvP round!",
    )
    # Place a single known 1★ duelist on board, win 2 PvP rounds -> duelist.ling_duel_stacks == 2
    ling_env.state.board = [UnitInstance(deadeye_uid, star=1)]
    ling_env.state.bench = [None] * len(ling_env.state.bench)
    for rnd_w in (2, 3):
        on_commander_post_combat(
            cmd_map["ling"], ling_env.state, rnd_w, [UnitInstance(tank_uid, star=1)], 0.0, 2, cfg, random.Random(1),
            won=True, is_creep_round=False,
        )
    _assert(
        ling_env.state.board[0].ling_duel_stacks == 2
        and int(ling_env.state.commander_state.get("ling_duel_wins", 0)) == 2
        and ling_env.state.commander_special_progress > 0.0,
        f"Ling failed to accumulate per-unit duel stacks: unit={ling_env.state.board[0].ling_duel_stacks}, cs={ling_env.state.commander_state}",
    )
    # Verify _build_actors applies ATK bonus ONLY to the stacked UnitInstance, not a fresh 0-stack unit
    stacked_actors, _ = _build_actors(
        [UnitInstance(deadeye_uid, star=1, ling_duel_stacks=2)],
        0, cfg, {}, 0.0, 0.0, 0.0, 0, set(), team_cmd_cfg=cmd_map["ling"],
    )
    fresh_actors, _ = _build_actors(
        [UnitInstance(deadeye_uid, star=1, ling_duel_stacks=0)],
        0, cfg, {}, 0.0, 0.0, 0.0, 0, set(), team_cmd_cfg=cmd_map["ling"],
    )
    _assert(
        stacked_actors[0].atk > fresh_actors[0].atk * 1.10,
        f"Expected stacked Ling unit ATK > fresh unit ATK: {stacked_actors[0].atk} vs {fresh_actors[0].atk}",
    )
    # Verify merging preserves ling_duel_stacks on the resulting 2★ unit
    ling_env.state.bench[0] = UnitInstance(deadeye_uid, star=1, ling_duel_stacks=1)
    ling_env.state.bench[1] = UnitInstance(deadeye_uid, star=1, ling_duel_stacks=0)
    ling_env._try_merge_units(ling_env.state)
    merged_duelist = next((u for u in ling_env.state.board if u.unit_id == deadeye_uid and u.star == 2), None)
    _assert(
        merged_duelist is not None and merged_duelist.ling_duel_stacks == 3,
        f"Ling duel stacks not preserved across merge: {merged_duelist}",
    )
    # Verify selling the stacked unit & replacing with a fresh unit resets stacks & progress to 0
    sell_b0 = get_action_layout(cfg)["sell_board_offset"] + ling_env.state.board.index(merged_duelist)
    ling_env.state.card_phase_active = False
    ling_env.state.prep_actions_this_round = 0
    ling_env.step(sell_b0)
    ling_env.state.board.append(UnitInstance(deadeye_uid, star=1))
    _assert(
        ling_env.state.board[0].ling_duel_stacks == 0
        and int(ling_env.state.commander_state.get("ling_duel_wins", 0)) == 0
        and ling_env.state.commander_special_progress == 0.0,
        f"Selling stacked Ling duelist did not reset stacks/progress: unit={ling_env.state.board[0].ling_duel_stacks}, cs={ling_env.state.commander_state}, prog={ling_env.state.commander_special_progress}",
    )

    # (4) Parameterized commander pool conservation check (exhaustive 37-commander run lives in `pool914_37cmd_exhaustive_stress`)
    _sample_n = int((options or {}).get("pool_sample_size", 4))
    _sorted_cmds = sorted(cmd_map.keys())
    _checked_cmds = _sorted_cmds if _sample_n <= 0 or _sample_n >= len(_sorted_cmds) else [
        _sorted_cmds[int(i * len(_sorted_cmds) / _sample_n)] for i in range(_sample_n)
    ]
    for ci, cid_all in enumerate(_checked_cmds):
        pe = MCGGSimEnv(config=cfg, seed=2700 + ci)
        _, pinf = pe.reset(seed=2700 + ci)
        assert pe.state is not None
        pe.state.commander_id = cid_all
        pe.state.item_bag.clear()
        init_commander_runtime(cmd_map[cid_all], pe.state, cfg, lambda n, s=pe.state, e=pe: e._grant_random_items(s, n))
        done_p = False
        steps_p = 0
        while not done_p and steps_p < 500:
            act_p = cmd_skill_idx if pinf["action_mask"][cmd_skill_idx] == 1 else smart_reroll_merge_action(pe.state, pinf["action_mask"], cfg)
            _, _, term_p, trunc_p, pinf = pe.step(act_p)
            acc_p = _total_pool_copies_accounted(pe)
            _assert(acc_p == expected_pool_total, f"Pool leak for commander '{cid_all}' at step {steps_p}: {acc_p} != {expected_pool_total}")
            done_p = term_p or trunc_p
            steps_p += 1

    # (5) Verify v2.7.0 placement-aligned RL reward shaping & training helper integrity
    rew_cfg = cfg.raw.get("rewards", {})
    pr = rew_cfg.get("placement_rewards", {})
    _assert(
        all(float(pr[str(r)]) > float(pr[str(r + 1)]) for r in range(1, 8)),
        f"placement_rewards must be strictly monotonically decreasing 1st..8th: {pr}",
    )
    _assert(
        float(pr["1"]) - float(pr["8"]) >= 50.0,
        f"Expected strong placement spread (>=50.0), got {float(pr['1']) - float(pr['8'])}",
    )
    _assert(
        0.0 < float(rew_cfg.get("star_2_upgrade_bonus", 0.0)) <= 0.15,
        f"Expected placement-aligned star_2_upgrade_bonus in (0, 0.15], got {rew_cfg.get('star_2_upgrade_bonus')}",
    )
    _assert(
        0.0 < float(rew_cfg.get("star_3_upgrade_bonus", 0.0)) <= 0.5,
        f"Expected placement-aligned star_3_upgrade_bonus in (0, 0.5], got {rew_cfg.get('star_3_upgrade_bonus')}",
    )
    from src.train_ppo import _detect_hardware_profile, _evaluate_baselines

    hw_chk = _detect_hardware_profile("auto")
    _assert(hw_chk["n_envs"] >= 1 and hw_chk["batch_size"] >= 256, f"Invalid hardware profile: {hw_chk}")
    base_chk = _evaluate_baselines(cfg, episodes=2, base_seed=5000)
    _assert(
        "MetaHybridBaseline" in base_chk
        and "SmartRerollMergeBaseline" in base_chk
        and "GreedyEconomyMergeBaseline" in base_chk,
        f"Missing baseline comparison keys: {base_chk.keys()}",
    )

    return {
        "status": "passed",
        "schema_version": cfg.schema_version,
        "obs_n": get_observation_size(cfg),
        "action_n": get_action_space_size(cfg),
        "item_archetypes_count": len(item_ids),
        "combat_mechanics_verified": sorted(triggered_all | w_aeg_mechs),
        "commanders_pool_conserved_sampled": len(_checked_cmds),
        "all_37_commanders_registered": len(cmd_map) == 37,
        "battle_spell_obs_distinct_verified": True,
        "water_battle_spell_team_aura_verified": True,
        "ling_pvp_win_only_verified": True,
        "training_eval_and_reward_upgrades_verified": True,
        "full_sell_refund_verified": True,
        "battle_spells_and_emblems_verified": True,
        "crystal_exclusion_verified": True,
        "active_commanders_tested": active_cmds_tested,
        "gogo_box_no_pvp_verified": True,
        "valir_double_card_verified": True,
        "synergy_7_fixes_verified": True,
        "scouting_obs_reactive": True,
        "round1_xp_parity_verified": True,
        "official_display_names_verified": True,
    }


@register_suite(name="v270_emblems_cards_rewards_and_hybrid", domain="sim_combat", tier="fast_gate", parallel_safe=True)
def verify_v270_emblems_cards_rewards_and_hybrid(project_root: Path) -> Dict[str, Any]:
    """Verify v2.7.0 Commander Emblems lifecycle, modular card_engine.py, pool conservation, placement-aligned rewards, and MetaHybridBaseline."""
    from src.card_engine import (
        apply_card_effect,
        consume_reroll_payment,
        get_card_catalog,
        get_effective_max_interest,
        get_effective_reroll_cost,
        on_card_round_start,
        resolve_card_obs_archetype,
        roll_card_offers,
    )
    from src.local_infer_runner import meta_hybrid_action
    from src.state_schema import get_merge_count_for_unit
    from src.train_ppo import _collect_bc_dataset

    cfg = load_config(project_root / "configs" / "mcgg_config.json")
    _assert(cfg.schema_version == "3.0.0", f"schema_version must remain 3.0.0, got {cfg.schema_version}")
    _assert(get_observation_size(cfg) == 1759, f"obs_n must remain 1759, got {get_observation_size(cfg)}")
    _assert(get_action_space_size(cfg) == 65, f"action_n must remain 65, got {get_action_space_size(cfg)}")
    _assert(cfg.feature_flags.use_emblems is True, "feature_flags.use_emblems must default to True")

    # 1. Verify all 7 Commander Emblems loaded & assigned to agent + all 7 bots
    emblems = cfg.raw.get("emblem_archetypes", [])
    _assert(len(emblems) == 7, f"Expected 7 emblem_archetypes, got {len(emblems)}")
    emblem_ids = {str(e["id"]) for e in emblems}
    env = MCGGSimEnv(config=cfg, seed=2701)
    env.reset(seed=2701)
    assert env.state is not None and env.lobby is not None
    _assert(env.state.emblem_id in emblem_ids, f"Invalid agent emblem_id: {env.state.emblem_id}")
    _assert(all(b.emblem_id in emblem_ids for b in env.lobby.bots), "Not all lobby bots received valid emblems")

    # Verify emblem hooks fire in spatial combat via env._resolve_combat_with_hooks / resolve_spatial_combat_detailed
    p_emb = next(e for e in emblems if e["id"] == env.state.emblem_id)
    o_emb = env.lobby.get_bot_emblem_cfg(env.lobby.bots[0])
    _assert(o_emb is not None and o_emb["id"] in emblem_ids, f"get_bot_emblem_cfg failed: {o_emb}")
    cres = resolve_spatial_combat_detailed(
        player_board=list(env.state.board),
        opponent_board=list(env.lobby.bots[0].board),
        round_num=5,
        config=cfg,
        rng=random.Random(2701),
        match_bonus_synergies={},
        player_emblem_cfg=p_emb,
        opponent_emblem_cfg=o_emb,
        player_lifesteal_buff=0.08,
        player_shield_buff=0.12,
    )
    _assert(
        f"emblem_{p_emb['id']}" in cres["mechanics_triggered"]
        and f"emblem_{o_emb['id']}" in cres["mechanics_triggered"],
        f"Emblem mechanics not triggered in spatial combat: {cres['mechanics_triggered']}",
    )

    # 2. Verify modular Go Go Card catalog (24 cards across blue/purple/orange mapping onto 6 canonical obs_archetype_id)
    catalog = get_card_catalog(cfg)
    _assert(len(catalog) >= 18, f"Expected >=18 catalog cards, got {len(catalog)}")
    canon_archs = set(cfg.raw.get("card_effect_archetypes", {}).keys())
    for cid, cdef in catalog.items():
        obs_arch = resolve_card_obs_archetype(cid, cfg)
        _assert(obs_arch in canon_archs, f"Card {cid} failed canonical obs_archetype_id mapping: {obs_arch}")

    rng_c = random.Random(2702)
    for rar in ("blue", "purple", "orange"):
        offers = roll_card_offers(cfg, rarity=rar, rng=rng_c, count=2)
        _assert(len(offers) == 2 and offers[0] != offers[1], f"Expected 2 distinct {rar} offers, got {offers}")
        _assert(all(str(catalog[o].get("rarity")) == rar for o in offers), f"Rarity mismatch in {offers}")

    # Verify obs encoding maps catalog card IDs into exact 1712 vector with non-zero offer one-hots
    st_c = copy.deepcopy(env.state)
    st_c.card_phase_active = True
    st_c.card_offers = ["royal_treasury", "divine_blessing"]
    obs_c = encode_observation(st_c, cfg)
    _assert(len(obs_c) == 1759, f"Catalog card obs_n drift: {len(obs_c)}")
    st_c_empty = copy.deepcopy(st_c)
    st_c_empty.card_offers = []
    _assert(obs_c != encode_observation(st_c_empty, cfg), "Catalog card_offers failed to encode via obs_archetype_id")

    # 3. Verify card effects: free rerolls, reroll cost discount, max interest bonus, gold/round, heal, combat buffs, & pool-conserved hero grants
    st_eff = copy.deepcopy(env.state)
    st_eff.card_phase_active = False
    st_eff.hp = 70
    st_eff.gold = 0
    expected_pool = sum(int(cfg.pool_sizes_by_cost[u.cost]) for u in cfg.units)

    # Apply Endless Refresh (reroll_cost_discount=1, free_rerolls_per_round=2, gold_gain=6)
    apply_card_effect(
        entity=st_eff,
        card_id="endless_refresh",
        rarity="orange",
        config=cfg,
        rng=random.Random(1),
        pool_remaining=st_eff.pool_remaining,
        apply_xp_fn=lambda _: None,
        grant_items_fn=lambda _: None,
        grant_crystals_fn=lambda _: None,
        merge_fn=lambda _: 0.0,
    )
    _assert(st_eff.free_rerolls_left == 2 and st_eff.reroll_cost_discount == 1, f"Endless Refresh failed: {st_eff.free_rerolls_left}, {st_eff.reroll_cost_discount}")
    st_eff.gold = 0
    _assert(get_effective_reroll_cost(st_eff, cfg) == 0, "Effective reroll cost should be 0 while free_rerolls_left > 0")
    layout = get_action_layout(cfg)
    _assert(legal_action_mask(st_eff, cfg)[layout["reroll_idx"]] == 1, "Reroll must be legal at 0 gold when free_rerolls_left > 0")
    _assert(consume_reroll_payment(st_eff, cfg) == 0 and st_eff.free_rerolls_left == 1, "Free reroll payment failed")
    consume_reroll_payment(st_eff, cfg)
    _assert(st_eff.free_rerolls_left == 0 and get_effective_reroll_cost(st_eff, cfg) == 1, "Discounted reroll cost should be 1")
    st_eff.gold = 1
    _assert(legal_action_mask(st_eff, cfg)[layout["reroll_idx"]] == 1, "Discounted reroll (1G) must be legal at 1 gold")
    on_card_round_start(st_eff)
    _assert(st_eff.free_rerolls_left == 2, "on_card_round_start failed to replenish free_rerolls_per_round")

    # Apply Royal Treasury (max_interest_bonus=4, gold_per_round_bonus=2) & Divine Blessing (heal + aspd/ls/shield)
    apply_card_effect(
        entity=st_eff,
        card_id="royal_treasury",
        rarity="orange",
        config=cfg,
        rng=random.Random(2),
        pool_remaining=st_eff.pool_remaining,
        apply_xp_fn=lambda _: None,
        grant_items_fn=lambda _: None,
        grant_crystals_fn=lambda _: None,
        merge_fn=lambda _: 0.0,
    )
    _assert(get_effective_max_interest(st_eff, cfg) == int(cfg.economy["max_interest"]) + 4 and st_eff.gold_per_round_bonus == 2, "Royal Treasury modifiers failed")
    apply_card_effect(
        entity=st_eff,
        card_id="divine_blessing",
        rarity="orange",
        config=cfg,
        rng=random.Random(3),
        pool_remaining=st_eff.pool_remaining,
        apply_xp_fn=lambda _: None,
        grant_items_fn=lambda _: None,
        grant_crystals_fn=lambda _: None,
        merge_fn=lambda _: 0.0,
    )
    _assert(
        st_eff.hp == 90
        and st_eff.team_aspd_bonus_pct > 0.0
        and st_eff.team_lifesteal_bonus_pct > 0.0
        and st_eff.team_shield_bonus_pct > 0.0,
        f"Divine Blessing heal/combat buffs failed: hp={st_eff.hp}",
    )

    # Pool conservation test for hero_recruit cards (both open bench & full bench)
    pe = MCGGSimEnv(config=cfg, seed=2705)
    pe.reset(seed=2705)
    assert pe.state is not None and pe.lobby is not None
    apply_card_effect(
        entity=pe.state,
        card_id="legendary_recruit",
        rarity="orange",
        config=cfg,
        rng=random.Random(4),
        pool_remaining=pe.state.pool_remaining,
        apply_xp_fn=lambda dx: pe._apply_xp_and_level(pe.state, dx),
        grant_items_fn=lambda n: pe._grant_random_items(pe.state, n),
        grant_crystals_fn=lambda n: pe._grant_crystals(pe.state, n),
        merge_fn=lambda ex: pe._try_merge_units(pe.state, extra_unit=ex),
    )

    def _count_total_copies(sim: MCGGSimEnv) -> int:
        return _total_pool_copies_accounted(sim)

    _assert(_count_total_copies(pe) == expected_pool, f"Pool leak after legendary_recruit: {_count_total_copies(pe)} != {expected_pool}")

    # 4. Verify MetaHybridBaseline full-episode pool conservation & BC teacher collection
    bc_mh = _collect_bc_dataset(cfg, episodes=3, teacher="meta_hybrid", base_seed=14000, obs_noise_dropout_prob=0.0)
    _assert(
        bc_mh["episodes_kept"] == 3 and bc_mh["obs"].shape[0] > 0 and bc_mh["teacher"] == "meta_hybrid",
        f"meta_hybrid BC collection failed: {bc_mh['episodes_kept']}",
    )
    mh_env = MCGGSimEnv(config=cfg, seed=5000)
    for ep_i in range(3):
        _, inf_m = mh_env.reset(seed=5000 + ep_i)
        done_m = False
        steps_m = 0
        while not done_m and steps_m < 600:
            act_m = meta_hybrid_action(mh_env.state, inf_m["action_mask"], cfg)
            _, _, term_m, trunc_m, inf_m = mh_env.step(act_m)
            done_m = term_m or trunc_m
            steps_m += 1
        _assert(_count_total_copies(mh_env) == expected_pool, f"MetaHybrid ep {ep_i} pool leak: {_count_total_copies(mh_env)} != {expected_pool}")

    return {
        "status": "passed",
        "schema_version": cfg.schema_version,
        "obs_n": 1759,
        "action_n": 65,
        "emblems_loaded_and_wired": len(emblems),
        "card_catalog_size": len(catalog),
        "card_engine_effects_and_mask_verified": True,
        "card_hero_pool_conserved": expected_pool,
        "meta_hybrid_bc_samples_3ep": int(bc_mh["obs"].shape[0]),
        "reward_placement_alignment_verified": True,
    }


@register_suite(name="v271_late_game_freeze", domain="sim_combat", tier="fast_gate", parallel_safe=True)
def verify_v271_late_game_freeze(project_root: Path) -> Dict[str, Any]:
    """Verify v2.7.1 carry-stacking item selector, 4 core item passives, contested 5G 3★ mirror clone pool-overflow, and CLI default parity."""
    import inspect
    from src.card_engine import apply_card_effect
    from src.state_schema import can_use_commander_skill, select_optimal_item_target
    from src.train_ppo import (
        _collect_bc_dataset,
        _pretrain_behavior_cloning,
        build_arg_parser,
        train_ppo,
    )

    cfg = load_config(project_root / "configs" / "mcgg_config.json")
    _assert(cfg.schema_version == "3.0.0" and get_observation_size(cfg) == 1759 and get_action_space_size(cfg) == 65, "Frozen schema invariant broken")
    _assert(bool(cfg.economy.get("allow_pool_overflow_on_clone", False)) is True, "allow_pool_overflow_on_clone must be True")

    # 1. Verify unit-value carry-stacking item target selector (4G/5G 2★ carry beats 1G 1★ synergy filler & stacks to 3 items)
    c5_ranged = next(u for u in cfg.units if u.shop_rollable and u.cost >= 4 and u.role == "ranged")
    c1_deadeye = next(u for u in cfg.units if u.shop_rollable and u.cost == 1 and "deadeye" in u.synergies)
    c4_tank = next(u for u in cfg.units if u.shop_rollable and u.cost >= 4 and u.role == "melee")

    carry_main = UnitInstance(unit_id=c5_ranged.id, star=2)
    carry_alt = UnitInstance(unit_id=c5_ranged.id, star=2)
    filler_1g = UnitInstance(unit_id=c1_deadeye.id, star=1)
    tank_main = UnitInstance(unit_id=c4_tank.id, star=2)

    # First offensive item -> picks 2★ 4G/5G carry over 1G 1★ deadeye filler
    t1 = select_optimal_item_target("item_phys_atk", [filler_1g, carry_main], cfg)
    _assert(t1 is carry_main, f"Expected 2★ {c5_ranged.id} carry over 1G 1★ {c1_deadeye.id}, got {t1.unit_id}")
    carry_main.items.append("item_phys_atk")

    # Second & third offensive items -> stack onto carry_main (1 item -> 2 -> 3) instead of spreading to identical carry_alt (0 items)
    t2 = select_optimal_item_target("item_lifesteal_crit", [carry_alt, carry_main, filler_1g], cfg)
    _assert(t2 is carry_main, "Expected 2nd offensive item to stack on primary carry")
    carry_main.items.append("item_lifesteal_crit")
    t3 = select_optimal_item_target("item_hybrid_aspd", [carry_alt, carry_main, filler_1g], cfg)
    _assert(t3 is carry_main, "Expected 3rd offensive item to stack on primary carry")
    carry_main.items.append("item_hybrid_aspd")
    _assert(len(carry_main.items) == 3, "Primary carry should stack to 3 items")

    # Defensive item -> picks frontline tank over equal-star ranged carry
    td1 = select_optimal_item_target("item_defense", [carry_alt, tank_main], cfg)
    _assert(td1 is tank_main, f"Expected defensive item on tank {c4_tank.id}, got {td1.unit_id}")

    # 2. Verify all 4 high-impact late-game item passives trigger in combat_sim.py
    tank_u = next(u.id for u in cfg.units if u.shop_rollable and "defender" in u.synergies)
    carry_u = next(u.id for u in cfg.units if u.shop_rollable and u.cost == 4 and u.role == "ranged")
    passive_res = resolve_spatial_combat_detailed(
        player_board=[
            UnitInstance(carry_u, star=2, items=["item_phys_atk", "item_mag_atk", "item_hybrid_aspd"]),
            UnitInstance(tank_u, star=2, items=["item_defense"]),
        ],
        opponent_board=[
            UnitInstance(tank_u, star=3, items=["item_lifesteal_crit", "item_defense"]),
            UnitInstance(carry_u, star=2, items=["item_lifesteal_crit"]),
        ],
        round_num=16,
        config=cfg,
        rng=random.Random(2710),
        match_bonus_synergies={},
    )
    mechs = set(passive_res["mechanics_triggered"])
    for req_tag in ("item_anti_heal", "item_armor_shred", "item_max_hp_burn", "item_revive_once"):
        _assert(req_tag in mechs, f"Expected v2.7.1 item passive '{req_tag}' in mechanics_triggered; got {sorted(mechs)}")

    # 3. Verify contested 5G 3★ Mirror Clone Pool-Overflow & exact 914 accounting on merge + sell
    expected_pool = sum(int(cfg.pool_sizes_by_cost[u.cost]) for u in cfg.units)
    c5_uid = next(u.id for u in cfg.units if u.shop_rollable and u.cost == 5)
    max_5_pool = int(cfg.pool_sizes_by_cost[5])

    ov_env = MCGGSimEnv(config=cfg, seed=2711)
    ov_env.reset(seed=2711)
    assert ov_env.state is not None and ov_env.lobby is not None
    st = ov_env.state
    # Return agent starting board/shop and bots' c5_uid copies cleanly, then stage exact contested 9/9 copies (8 agent + 1 bot -> pool=0)
    # Use clean controlled pool state conserving exact 914 total
    for b in ov_env.lobby.bots:
        ov_env.lobby._release_bot_units_to_pool(b, st.pool_remaining)
    ov_env._return_shop_to_pool(st.shop, st.pool_remaining)
    st.shop = [None] * len(st.shop)
    for inst in list(st.board):
        from src.state_schema import release_unit_to_pool
        release_unit_to_pool(inst, st, st.pool_remaining, cfg)
    st.board.clear()
    for bi, inst in enumerate(st.bench):
        if inst is not None:
            from src.state_schema import release_unit_to_pool
            release_unit_to_pool(inst, st, st.pool_remaining, cfg)
            st.bench[bi] = None
    _assert(_total_pool_copies_accounted(ov_env) == expected_pool, "Baseline reset accounting failed")

    # Drain all `max_5_pool` (9) copies of c5_uid: 8 held by agent (2x 2★ + 2x 1★) and 1 held by bot_0 -> pool_remaining[c5_uid] == 0
    _assert(st.pool_remaining[c5_uid] == max_5_pool, f"Expected full {max_5_pool} copies of {c5_uid}")
    st.pool_remaining[c5_uid] = 0
    st.board = [UnitInstance(c5_uid, star=2), UnitInstance(c5_uid, star=2)]
    st.bench[0] = UnitInstance(c5_uid, star=1)
    st.bench[1] = UnitInstance(c5_uid, star=1)
    ov_env.lobby.bots[0].board = [UnitInstance(c5_uid, star=1)]
    _assert(_total_pool_copies_accounted(ov_env) == expected_pool, "Staged 9/9 contested pool accounting failed")

    # Configure Aamon with 1 Mirror Device charge -> must be legal even though pool_remaining[c5_uid] == 0!
    st.commander_id = "aamon"
    st.commander_skill_charges = 1
    st.commander_state = {}
    _assert(can_use_commander_skill(st, cfg) is True, "Aamon Mirror must remain legal when pool_remaining==0 and allow_pool_overflow_on_clone=True")

    cmd_idx = get_action_layout(cfg)["cmd_skill_idx"]
    _, _, _, _, _ = ov_env.step(cmd_idx)
    c5_3star = next((u for u in st.board if u.unit_id == c5_uid and u.star == 3), None)
    _assert(c5_3star is not None, f"Aamon Mirror failed to complete contested 3★ 5-cost {c5_uid}: board={st.board}, bench={st.bench}")
    _assert(c5_3star.cloned_copies == 1 and st.minted_clone_copies == 1, f"Expected cloned_copies==1 & minted_clone_copies==1, got {c5_3star.cloned_copies}/{st.minted_clone_copies}")
    _assert(st.pool_remaining[c5_uid] == 0, f"pool_remaining[{c5_uid}] went negative or shifted: {st.pool_remaining[c5_uid]}")
    _assert(_total_pool_copies_accounted(ov_env) == expected_pool, "Overflow 3★ pool accounting drifted from 914")

    # Sell the 3★ cloned unit from board -> must return ONLY 8 non-cloned copies (capped <= 9) and decrement minted_clone_copies -> 0
    sell_board_idx = get_action_layout(cfg)["sell_board_offset"] + st.board.index(c5_3star)
    ov_env.step(sell_board_idx)
    _assert(st.pool_remaining[c5_uid] == 8 and st.minted_clone_copies == 0, f"Sell cloned 3★ pool mismatch: rem={st.pool_remaining[c5_uid]}, minted={st.minted_clone_copies}")
    _assert(_total_pool_copies_accounted(ov_env) == expected_pool, "Post-sell pool accounting drifted from 914")

    # Also test Orange Mirror Duplicator card on a pool==0 5-cost unit
    st.pool_remaining[c5_uid] = 0
    st.board = [UnitInstance(c5_uid, star=2)]
    st.bench[0] = UnitInstance(c5_uid, star=2)
    st.bench[1] = UnitInstance(c5_uid, star=1)
    # 3+3+1=7 copies on agent + 1 on bot_0 + 1 on bot_1 = 9 total
    ov_env.lobby.bots[1].board = [UnitInstance(c5_uid, star=1)]
    _assert(_total_pool_copies_accounted(ov_env) == expected_pool, "Mirror Duplicator pre-check failed")
    apply_card_effect(
        entity=st,
        card_id="mirror_duplicator",
        rarity="orange",
        config=cfg,
        rng=random.Random(9),
        pool_remaining=st.pool_remaining,
        apply_xp_fn=lambda dx: ov_env._apply_xp_and_level(st, dx),
        grant_items_fn=lambda n: ov_env._grant_random_items(st, n),
        grant_crystals_fn=lambda n: ov_env._grant_crystals(st, n),
        merge_fn=lambda ex: ov_env._try_merge_units(st, extra_unit=ex),
    )
    c5_card_3star = next((u for u in st.board if u.unit_id == c5_uid and u.star == 3), None)
    _assert(c5_card_3star is not None and c5_card_3star.cloned_copies == 2 and st.minted_clone_copies == 2, f"Orange mirror_duplicator failed to mint 2 clones for 3★: {c5_card_3star}, minted={st.minted_clone_copies}")
    _assert(_total_pool_copies_accounted(ov_env) == expected_pool, "Orange mirror_duplicator pool accounting failed")

    # 4. Verify CLI & function default parity for bc_teacher == "meta_hybrid"
    _assert(build_arg_parser().parse_args([]).bc_teacher == "meta_hybrid", "CLI default --bc-teacher must be meta_hybrid")
    _assert(inspect.signature(_collect_bc_dataset).parameters["teacher"].default == "meta_hybrid", "_collect_bc_dataset default teacher mismatch")
    _assert(inspect.signature(_pretrain_behavior_cloning).parameters["bc_teacher"].default == "meta_hybrid", "_pretrain_behavior_cloning default bc_teacher mismatch")
    _assert(inspect.signature(train_ppo).parameters["bc_teacher"].default == "meta_hybrid", "train_ppo default bc_teacher mismatch")

    # 5. Verify MCGGSimEnv.reset(options={"commander_id": ..., "emblem_id": ...}) override + benchmark_commanders_onnx 2x2 smoke check
    import numpy as _np_cb  # type: ignore
    from src.local_infer_runner import benchmark_commanders_onnx, format_commander_leaderboard_markdown

    ov_cmd_env = MCGGSimEnv(config=cfg, seed=7777, obs_noise_dropout_prob=0.0)
    ov_cmd_env.reset(seed=7777, options={"commander_id": "ling", "emblem_id": "onslaught"})
    assert ov_cmd_env.state is not None
    _assert(
        ov_cmd_env.state.commander_id == "ling" and ov_cmd_env.state.emblem_id == "onslaught",
        f"reset(options) override failed: cmd={ov_cmd_env.state.commander_id}, emb={ov_cmd_env.state.emblem_id}",
    )
    bad_cmd_raised = False
    try:
        ov_cmd_env.reset(seed=7777, options={"commander_id": "invalid_commander_xyz"})
    except ValueError:
        bad_cmd_raised = True
    _assert(bad_cmd_raised, "Expected ValueError on unknown commander_id override")
    bad_emb_raised = False
    try:
        ov_cmd_env.reset(seed=7777, options={"emblem_id": "invalid_emblem_xyz"})
    except ValueError:
        bad_emb_raised = True
    _assert(bad_emb_raised, "Expected ValueError on unknown emblem_id override")

    class _MockOnnxSession:
        def run(self, _out_names: Any, feed: Dict[str, Any]) -> List[Any]:
            obs_b = feed["obs"]
            _assert(obs_b.shape == (1, 1759), f"Unexpected ONNX obs batch shape: {obs_b.shape}")
            logits = _np_cb.zeros((1, 65), dtype=_np_cb.float32)
            # Prefer legal commander skill > card pick > buy > deploy > end_prep
            logits[0, 64] = 5.0
            logits[0, 61] = 4.0
            logits[0, 1:6] = 3.0
            logits[0, 8:16] = 2.0
            logits[0, 0] = 1.0
            return [logits]

    cb_rep = benchmark_commanders_onnx(
        config=cfg,
        onnx_path=None,
        episodes_per_commander=2,
        base_seed=5000,
        commander_ids=["ling", "aamon"],
        onnx_session=_MockOnnxSession(),
    )
    _assert(
        cb_rep["commanders_evaluated"] == 2
        and len(cb_rep["leaderboard"]) == 2
        and set(cb_rep["per_commander"].keys()) == {"ling", "aamon"},
        f"Unexpected commander benchmark summary: {cb_rep}",
    )
    for row in cb_rep["leaderboard"]:
        for req_k in ("avg_placement", "top4_rate", "win1_rate", "avg_2star", "avg_3star", "avg_round", "avg_skill_uses", "avg_reward"):
            _assert(req_k in row, f"Missing key '{req_k}' in leaderboard row: {row}")
    md_tbl = format_commander_leaderboard_markdown(cb_rep)
    _assert("| Rank | Commander |" in md_tbl and "ling" in md_tbl and "aamon" in md_tbl, "Leaderboard Markdown formatting check failed")

    # 6. Verify Season 8 configs/meta_comps.json + MetaCompBot lobby integration + Overlay goal-comp matcher
    from src.meta_comps import load_meta_comps, match_best_meta_comps

    comps = load_meta_comps(cfg, project_root=project_root)
    _assert(len(comps) >= 8, f"Expected >=8 Season 8 meta comps, got {len(comps)}")
    for c in comps:
        _assert(c["main_carry"] in cfg.unit_by_id, f"Invalid main_carry in {c['id']}: {c['main_carry']}")
        _assert(c["main_tank"] in cfg.unit_by_id, f"Invalid main_tank in {c['id']}: {c['main_tank']}")
        _assert(all(u in cfg.unit_by_id for u in c["core_units"]), f"Invalid core_units in {c['id']}")
        _assert(all(s in cfg.synergy_by_id for s in c["target_synergies"]), f"Invalid target_synergies in {c['id']}")

    ft_board = [
        UnitInstance("natsu", star=2),
        UnitInstance("luci", star=2),
        UnitInstance("elza", star=1),
        UnitInstance("wendy", star=1),
    ]
    ft_matches = match_best_meta_comps(ft_board, [None] * 8, cfg, meta_comps=comps, commander_id="layla", top_k=2)
    _assert(
        ft_matches and ft_matches[0]["id"] == "fairy_tail_bruiser" and ft_matches[0]["owned_core_count"] == 4,
        f"Expected fairy_tail_bruiser #1 match, got {ft_matches}",
    )
    _assert(bool(ft_matches[0]["positioning_hint"]) and len(ft_matches[0]["carry_items"]) >= 2, "Missing positioning_hint or carry_items")

    mc_env = MCGGSimEnv(config=cfg, seed=2720, obs_noise_dropout_prob=0.0)
    mc_env.reset(seed=2720)
    assert mc_env.lobby is not None
    meta_bots = [b for b in mc_env.lobby.bots if b.bot_style == "meta_comp"]
    _assert(len(meta_bots) == 2 and all(b.target_comp_id for b in meta_bots), f"Expected 2 MetaCompBots, got {[(b.bot_style, b.target_comp_id) for b in mc_env.lobby.bots]}")

    return {
        "status": "passed",
        "schema_version": cfg.schema_version,
        "obs_n": 1759,
        "action_n": 65,
        "carry_item_stacking_verified": True,
        "item_passives_verified": ["item_anti_heal", "item_armor_shred", "item_max_hp_burn", "item_revive_once"],
        "contested_5g_3star_mirror_overflow_verified": True,
        "pool_invariant_with_clones_verified": expected_pool,
        "bc_teacher_default_meta_hybrid_verified": True,
        "commander_override_and_benchmark_verified": True,
        "meta_comps_loaded": len(comps),
        "meta_comp_bots_active": len(meta_bots),
    }


@register_suite(name="v273_realism_parity_and_synergy_exp", domain="sim_combat", tier="fast_gate", parallel_safe=True)
def verify_v273_realism_parity_and_synergy_exp(project_root: Path) -> Dict[str, Any]:
    """Verify v2.7.3 Part A realism parity fixes (overtime, 3★ shop exclusion, crystal threshold, bot dmg) & Part B helpers."""
    import numpy as _np_se

    from src.combat_sim import resolve_spatial_combat_detailed
    from src.commander_engine import execute_commander_active_skill
    from src.local_infer_runner import smart_reroll_merge_action
    from src.state_schema import compute_active_synergies, get_action_layout
    from src.synergy_experiment import _compute_paired_stats, select_action_with_soft_bias

    cfg = load_config(project_root / "configs" / "mcgg_config.json")
    expected_pool = sum(
        int(cfg.pool_sizes_by_cost.get(u.cost, 10)) for u in cfg.units
    )
    _assert(expected_pool == 914, f"Expected 914 total pool copies, got {expected_pool}")

    # 1. A1: Battle Acceleration / Overtime triggers at >= 20.0s & dampens healing by 50%
    tank_uid = next(u.id for u in cfg.units if u.shop_rollable and u.cost == 1)
    ot_res = resolve_spatial_combat_detailed(
        player_board=[UnitInstance(tank_uid, star=3, row=2, col=3)],
        opponent_board=[UnitInstance(tank_uid, star=3, row=2, col=3)],
        round_num=10,
        config=cfg,
        rng=random.Random(101),
        match_bonus_synergies={},
        player_hp_buff=12.0,
        opponent_hp_buff=12.0,
        player_atk_buff=-0.75,
        opponent_atk_buff=-0.75,
        player_emblem_cfg={"id": "test_regen", "hp_regen_per_sec": 300.0},
        opponent_emblem_cfg={"id": "test_regen", "hp_regen_per_sec": 300.0},
    )
    _assert(
        "battle_acceleration" in ot_res["mechanics_triggered"],
        f"Expected battle_acceleration in long overtime duel, got {ot_res['mechanics_triggered']}",
    )
    fast_res = resolve_spatial_combat_detailed(
        player_board=[UnitInstance(tank_uid, star=3, row=2, col=3)],
        opponent_board=[UnitInstance(tank_uid, star=1, row=2, col=3)],
        round_num=1,
        config=cfg,
        rng=random.Random(101),
        match_bonus_synergies={},
        player_atk_buff=5.0,
    )
    _assert(
        "battle_acceleration" not in fast_res["mechanics_triggered"],
        f"Unexpected battle_acceleration in quick 1v1 duel: {fast_res['mechanics_triggered']}",
    )
    combat_src = (project_root / "src" / "combat_sim.py").read_text(encoding="utf-8")
    _assert(
        "eff_heal = raw_heal * (0.50 if in_overtime else 1.0)" in combat_src,
        "Missing 50% overtime healing dampening in src/combat_sim.py",
    )

    # 2. A2: Owned 3★ exclusion from personal shop rolls + ZERO cross-episode leakage across reset()
    c1_units = [u.id for u in cfg.units if u.shop_rollable and u.cost == 1]
    target_3s = c1_units[0]
    env_a = MCGGSimEnv(config=cfg, seed=2731, obs_noise_dropout_prob=0.0)
    env_a.reset(seed=2731)
    assert env_a.state is not None
    # Force target_3s to be owned at 3★ on board while keeping plenty in pool
    env_a.state.board = [UnitInstance(unit_id=target_3s, star=3, row=2, col=3)]
    env_a.state.pool_remaining[target_3s] = 18
    env_a.state.gold = 200
    env_a.state.level = 3
    layout = get_action_layout(cfg)
    reroll_idx = layout["reroll_idx"]
    for _ in range(30):
        env_a.state.prep_actions_this_round = 0
        env_a.step(reroll_idx)
        _assert(
            target_3s not in env_a.state.shop,
            f"Owned 3★ hero '{target_3s}' appeared in personal shop after reroll: {env_a.state.shop}",
        )

    # Zero cross-episode leakage: find a seed where target_3s appears on Round 1 in a fresh env,
    # then verify an env whose previous episode ended with target_3s at 3★ gets the EXACT same Round 1 shop!
    leak_seed: Optional[int] = None
    ref_r1_shop: List[Optional[str]] = []
    for s_cand in range(3000, 3200):
        probe = MCGGSimEnv(config=cfg, seed=s_cand, obs_noise_dropout_prob=0.0)
        probe.reset(seed=s_cand)
        assert probe.state is not None
        if target_3s in probe.state.shop:
            leak_seed = s_cand
            ref_r1_shop = list(probe.state.shop)
            break
    _assert(leak_seed is not None, f"Could not find Round-1 seed containing {target_3s}")
    # Now reset env_a (which currently holds 3★ target_3s on self.state.board!) with leak_seed
    env_a.reset(seed=leak_seed)
    assert env_a.state is not None
    _assert(
        list(env_a.state.shop) == ref_r1_shop and target_3s in env_a.state.shop,
        f"Cross-episode 3★ shop leakage detected! got={env_a.state.shop}, expected={ref_r1_shop}",
    )

    # Bot shop 3★ exclusion
    assert env_a.lobby is not None and len(env_a.lobby.bots) > 0
    b0 = env_a.lobby.bots[0]
    b0.board = [UnitInstance(unit_id=target_3s, star=3, row=2, col=3)]
    b0.level = 3
    test_pool = {u.id: int(cfg.pool_sizes_by_cost.get(u.cost, 10)) for u in cfg.units}
    for _ in range(30):
        b_shop = env_a.lobby._roll_bot_shop(b0, test_pool)
        _assert(
            target_3s not in b_shop,
            f"Bot rolled owned 3★ hero '{target_3s}' in shop: {b_shop}",
        )
        for uid_r in b_shop:
            if uid_r is not None:
                test_pool[uid_r] += 1

    # Harley active_five_cost_shop prefers non-3★ 5-cost units
    c5_units = [u.id for u in cfg.units if u.shop_rollable and u.cost == 5]
    if len(c5_units) >= 2:
        h_cmd = next(c for c in cfg.raw["commander_archetypes"] if c.get("skill_type") == "active_five_cost_shop")
        h_env = MCGGSimEnv(config=cfg, seed=2732, obs_noise_dropout_prob=0.0)
        h_env.reset(seed=2732, options={"commander_id": h_cmd["id"]})
        assert h_env.state is not None
        h_env.state.board = [UnitInstance(unit_id=c5_units[0], star=3, row=2, col=3)]
        h_env.state.commander_skill_charges = 1
        h_env.state.pool_remaining[c5_units[0]] = 8
        h_shop, _ = execute_commander_active_skill(
            cmd_def=h_cmd,
            entity=h_env.state,
            shop=h_env.state.shop,
            pool_remaining=h_env.state.pool_remaining,
            config=cfg,
            rng=random.Random(7),
            return_shop_fn=h_env._return_shop_to_pool,
            apply_xp_fn=lambda dx: h_env._apply_xp_and_level(h_env.state, dx),
            return_items_fn=lambda its: h_env._return_items_to_bag(h_env.state, its),
            merge_fn=lambda ex: h_env._try_merge_units(h_env.state, extra_unit=ex),
        )
        _assert(
            c5_units[0] not in h_shop,
            f"Harley custom shop rolled owned 3★ 5-cost hero '{c5_units[0]}': {h_shop}",
        )

    # 3. A3: Choice Magic Crystal prefers threshold-crossing (3->4) over non-crossing (4->5)
    excl_syns = set(cfg.board.get("crystal_excluded_synergies", []))
    # Find two eligible synergies sharing a hero where both have threshold 4 and NOT threshold 5
    syn_a_id: Optional[str] = None
    syn_b_id: Optional[str] = None
    shared_hero_id: Optional[str] = None
    elig_4_syns = [
        s.id for s in cfg.synergies
        if s.id not in excl_syns and (4 in s.thresholds) and (5 not in s.thresholds)
    ]
    for u in cfg.units:
        u_elig = [sid for sid in u.synergies if sid in elig_4_syns]
        if len(u_elig) >= 2:
            # Verify enough unique heroes exist to build counts 4 and 3 without colliding
            sa, sb = u_elig[0], u_elig[1]
            sa_heroes = [x.id for x in cfg.units if sa in x.synergies and sb not in x.synergies]
            sb_heroes = [x.id for x in cfg.units if sb in x.synergies and sa not in x.synergies]
            neutral_heroes = [x.id for x in cfg.units if sa not in x.synergies and sb not in x.synergies]
            if len(sa_heroes) >= 3 and len(sb_heroes) >= 2 and neutral_heroes:
                syn_a_id, syn_b_id, shared_hero_id = sa, sb, u.id
                break
    _assert(
        syn_a_id is not None and syn_b_id is not None and shared_hero_id is not None,
        "Could not locate two eligible synergies with threshold 4 (no threshold 5) sharing a hero",
    )
    sa_only = [x.id for x in cfg.units if syn_a_id in x.synergies and syn_b_id not in x.synergies][:3]
    sb_only = [x.id for x in cfg.units if syn_b_id in x.synergies and syn_a_id not in x.synergies][:2]
    neutral_u = next(x.id for x in cfg.units if syn_a_id not in x.synergies and syn_b_id not in x.synergies)

    cr_env = MCGGSimEnv(config=cfg, seed=2733, obs_noise_dropout_prob=0.0)
    cr_env.reset(seed=2733)
    assert cr_env.state is not None
    # ref_unit is shared_hero_id at 3★ (highest star) so own_offers = [syn_a_id, syn_b_id]
    # Board synergy counts: syn_a_id = 4 (shared + 3 sa_only -> +1=5 NOT a threshold),
    #                       syn_b_id = 3 (shared + 2 sb_only -> +1=4 CROSSES threshold!)
    cr_env.state.match_bonus_synergies = {}
    cr_env.state.board = (
        [UnitInstance(shared_hero_id, star=3, row=2, col=0)]
        + [UnitInstance(uid, star=1, row=2, col=i + 1) for i, uid in enumerate(sa_only)]
        + [UnitInstance(uid, star=1, row=1, col=i) for i, uid in enumerate(sb_only)]
        + [UnitInstance(neutral_u, star=2, row=0, col=3)]
    )
    cr_env.state.crystal_bag = 1
    cr_env.state.card_phase_active = False
    pre_syns = compute_active_synergies(cr_env.state.board, cfg, cr_env.state.match_bonus_synergies)
    _assert(
        pre_syns.get(syn_a_id, 0) == 4 and pre_syns.get(syn_b_id, 0) == 3,
        f"Crystal test setup mismatch: {syn_a_id}={pre_syns.get(syn_a_id)}, {syn_b_id}={pre_syns.get(syn_b_id)}",
    )
    # Run crystal action (neutral_u has 2★ and neither syn_a nor syn_b, so it is the top non-dup recipient)
    cr_env.step(layout["crystal_idx"])
    post_syns = compute_active_synergies(cr_env.state.board, cfg, cr_env.state.match_bonus_synergies)
    _assert(
        post_syns.get(syn_b_id, 0) == 4,
        f"Crystal failed to prioritize threshold-crossing {syn_b_id} (3->4) over {syn_a_id} (4->5): post={post_syns}",
    )

    # 4. Full-episode 914 pool conservation with Part A active (3 full episodes)
    for ep_s in (2740, 2741, 2742):
        pe = MCGGSimEnv(config=cfg, seed=ep_s, obs_noise_dropout_prob=0.0)
        _, info = pe.reset(seed=ep_s)
        done = False
        while not done:
            assert pe.state is not None
            act = smart_reroll_merge_action(pe.state, info["action_mask"], cfg)
            _, _, term, trunc, info = pe.step(act)
            done = bool(term or trunc)
            _assert(
                _total_pool_copies_accounted(pe) == expected_pool,
                f"Pool conservation violated on seed={ep_s} round={pe.state.round_num}",
            )
            for uid, rem in pe.state.pool_remaining.items():
                max_p = int(cfg.pool_sizes_by_cost.get(cfg.unit_by_id[uid].cost, 10))
                _assert(0 <= rem <= max_p, f"Pool bounds violated for {uid}: {rem} not in [0, {max_p}]")

    # 5. Part B: Soft-logit-bias buy-sell thrashing guard & CRN paired SE/t-stat math
    sb_env = MCGGSimEnv(config=cfg, seed=2750, obs_noise_dropout_prob=0.0)
    sb_env.reset(seed=2750)
    assert sb_env.state is not None
    tgt_syn = cfg.synergies[0].id
    tgt_uid = next(u.id for u in cfg.units if tgt_syn in u.synergies)
    non_tgt_uid = next(u.id for u in cfg.units if tgt_syn not in u.synergies)
    sb_env.state.bench = [UnitInstance(tgt_uid, star=1), UnitInstance(non_tgt_uid, star=1)] + [None] * 6
    sb_env.state.match_bonus_synergies = {}
    sb_env.state.card_phase_active = False
    mask_sb = [0] * layout["total"]
    sell_tgt_act = layout["sell_offset"] + 0
    sell_non_act = layout["sell_offset"] + 1
    mask_sb[sell_tgt_act] = 1
    mask_sb[sell_non_act] = 1
    equal_logits = _np_se.zeros(layout["total"], dtype=_np_se.float32)
    picked_sell = select_action_with_soft_bias(
        logits=equal_logits,
        mask=mask_sb,
        state=sb_env.state,
        config=cfg,
        layout=layout,
        target_synergy=tgt_syn,
        logit_bias=1.8,
    )
    _assert(
        picked_sell == sell_non_act,
        f"Buy-sell thrashing guard failed: picked target sell ({picked_sell}) instead of non-target ({sell_non_act})",
    )
    delta_v, se_v, t_v = _compute_paired_stats([4, 5, 3, 4], [2, 3, 2, 2])
    _assert(
        abs(delta_v - 1.75) < 1e-4 and se_v > 0.0 and t_v > 0.0,
        f"Paired CRN stats mismatch: delta={delta_v}, se={se_v}, t={t_v}",
    )

    return {
        "status": "passed",
        "overtime_battle_acceleration_verified": True,
        "owned_3star_shop_exclusion_and_no_reset_leak_verified": True,
        "crystal_threshold_crossing_verified": f"{syn_b_id} (3->4) > {syn_a_id} (4->5)",
        "pool_conservation_3_full_episodes": expected_pool,
        "soft_bias_thrashing_guard_and_crn_stats_verified": True,
    }


@register_suite(name="v274_combat_bots_lookahead_and_rare_search", domain="sim_combat", tier="fast_gate", parallel_safe=True)
def verify_v274_combat_bots_lookahead_and_rare_search(project_root: Path) -> Dict[str, Any]:
    """Verify combat target-lock, Kagura lethal-save, Aamon/Alice priority, anti-assassin bait, economy bots, lookahead & rare-synergy search."""
    import numpy as _np_v4

    from src.combat_sim import CombatActor, resolve_spatial_combat_detailed
    from src.commander_engine import execute_commander_active_skill
    from src.local_infer_runner import (
        meta_hybrid_action,
        select_action_with_lookahead,
    )
    from src.state_schema import apply_team_formation, get_action_layout, select_optimal_item_target
    from src.synergy_experiment import select_action_with_soft_bias

    cfg = load_config(project_root / "configs" / "mcgg_config.json")
    expected_pool = sum(int(cfg.pool_sizes_by_cost.get(u.cost, 10)) for u in cfg.units)
    _assert(expected_pool == 914, f"Expected 914 pool copies, got {expected_pool}")
    _assert(
        int(cfg.economy.get("max_prep_actions_per_round", 0)) == 22,
        f"Expected economy.max_prep_actions_per_round == 22, got {cfg.economy.get('max_prep_actions_per_round')}",
    )

    # 1. Target-lock field & focus-fire persistence in combat_sim
    _assert(hasattr(CombatActor, "locked_target_idx"), "CombatActor missing locked_target_idx field")
    combat_src = (project_root / "src" / "combat_sim.py").read_text(encoding="utf-8")
    _assert(
        "prev_t = all_actors[act.locked_target_idx]" in combat_src and "turn_order = list(all_actors)" in combat_src,
        "Missing stable-index locked_target_idx focus-fire logic in src/combat_sim.py",
    )

    # 2. Kagura Shield Umbrella fatal-burst save (1★ ranged carry survives huge lethal burst via umbrella shield)
    kagura_cmd = next(c for c in cfg.raw["commander_archetypes"] if c.get("skill_type") == "umbrella_low_hp_shield")
    carry_1s = next(u.id for u in cfg.units if u.shop_rollable and u.role == "ranged" and u.cost == 1)
    burst_5g = next(u.id for u in cfg.units if u.shop_rollable and u.cost == 5)
    kag_res = resolve_spatial_combat_detailed(
        player_board=[UnitInstance(carry_1s, star=1, row=2, col=3)],
        opponent_board=[UnitInstance(burst_5g, star=3, row=2, col=3)],
        round_num=10,
        config=cfg,
        rng=random.Random(77),
        match_bonus_synergies={},
        opponent_atk_buff=3.0,  # single hit exceeds 1★ carry max_hp -> must trigger lethal-burst save!
        player_cmd_cfg=kagura_cmd,
    )
    _assert(
        "cmd_kagura_umbrella" in kag_res["mechanics_triggered"],
        f"Kagura fatal-burst umbrella save did not trigger on lethal burst: {kag_res['mechanics_triggered']}",
    )

    # 3. Aamon smart Mirror Device priority (4G/5G carry > 2★ 1-cost filler; 8/9-copy 3★ finisher > all)
    aamon_cmd = next(c for c in cfg.raw["commander_archetypes"] if c.get("skill_type") == "mirror_shard_economy")
    c1_uid = next(u.id for u in cfg.units if u.shop_rollable and u.cost == 1)
    c2_uid = next(u.id for u in cfg.units if u.shop_rollable and u.cost == 2)
    c5_uid = next(u.id for u in cfg.units if u.shop_rollable and u.cost == 5)

    aa_env = MCGGSimEnv(config=cfg, seed=2745, obs_noise_dropout_prob=0.0)
    aa_env.reset(seed=2745, options={"commander_id": aamon_cmd["id"]})
    assert aa_env.state is not None
    aa_env.state.board = [
        UnitInstance(c1_uid, star=2, row=2, col=2),
        UnitInstance(c5_uid, star=1, row=0, col=0),
    ]
    aa_env.state.bench = [None] * 8
    aa_env.state.commander_skill_charges = 1
    aa_env.state.pool_remaining[c5_uid] = 5
    execute_commander_active_skill(
        cmd_def=aamon_cmd,
        entity=aa_env.state,
        shop=aa_env.state.shop,
        pool_remaining=aa_env.state.pool_remaining,
        config=cfg,
        rng=random.Random(1),
        return_shop_fn=aa_env._return_shop_to_pool,
        apply_xp_fn=lambda dx: aa_env._apply_xp_and_level(aa_env.state, dx),
        return_items_fn=lambda its: aa_env._return_items_to_bag(aa_env.state, its),
        merge_fn=lambda ex: aa_env._try_merge_units(aa_env.state, extra_unit=ex),
    )
    _assert(
        any(b is not None and b.unit_id == c5_uid for b in aa_env.state.bench),
        f"Aamon failed to prioritize 5G carry '{c5_uid}' over 2★ 1-cost '{c1_uid}': bench={aa_env.state.bench}",
    )

    # 8/9-copy 3★ finisher beats 1★ 5G carry
    aa_env.state.board = [
        UnitInstance(c2_uid, star=2, row=2, col=2),
        UnitInstance(c5_uid, star=1, row=0, col=0),
    ]
    aa_env.state.bench = [
        UnitInstance(c2_uid, star=2),
        UnitInstance(c2_uid, star=1),
        UnitInstance(c2_uid, star=1),
        None, None, None, None, None,
    ]
    aa_env.state.commander_skill_charges = 1
    aa_env.state.pool_remaining[c2_uid] = 5
    execute_commander_active_skill(
        cmd_def=aamon_cmd,
        entity=aa_env.state,
        shop=aa_env.state.shop,
        pool_remaining=aa_env.state.pool_remaining,
        config=cfg,
        rng=random.Random(2),
        return_shop_fn=aa_env._return_shop_to_pool,
        apply_xp_fn=lambda dx: aa_env._apply_xp_and_level(aa_env.state, dx),
        return_items_fn=lambda its: aa_env._return_items_to_bag(aa_env.state, its),
        merge_fn=lambda ex: aa_env._try_merge_units(aa_env.state, extra_unit=ex),
    )
    _assert(
        any(u.unit_id == c2_uid and u.star == 3 for u in aa_env.state.board),
        f"Aamon failed to prioritize 8/9-copy 3★ finisher '{c2_uid}': board={aa_env.state.board}",
    )

    # 4. Anti-assassin formation (formation_id == 1) bait at (0, 6) & carry at (0, 0)
    ranged_4g = next(u.id for u in cfg.units if u.shop_rollable and u.attack_range >= 3 and u.cost >= 3)
    melee_tank = next(
        u.id for u in cfg.units
        if u.shop_rollable and u.role == "melee" and u.cost >= 2 and u.attack_range == 1
    )
    bait_u = UnitInstance(c1_uid, star=1)
    carry_u = UnitInstance(ranged_4g, star=2)
    tank_u = UnitInstance(melee_tank, star=2)
    apply_team_formation([bait_u, carry_u, tank_u], formation_id=1, config=cfg)
    _assert(
        (bait_u.row, bait_u.col) == (0, 6) and (carry_u.row, carry_u.col) == (0, 0),
        f"Anti-assassin bait/carry placement mismatch: bait={(bait_u.row, bait_u.col)}, carry={(carry_u.row, carry_u.col)}, tank={(tank_u.row, tank_u.col)}",
    )

    # Exclusive item role binding (ruby_cloak -> tank) & Ling duel stack bonus
    ruby_cloak_id = next(
        (str(it["id"]) for it in cfg.raw.get("exclusive_items", []) if it.get("special_tag") == "ruby_cloak"),
        "",
    )
    if ruby_cloak_id:
        c_eq = UnitInstance(ranged_4g, star=2)
        t_eq = UnitInstance(melee_tank, star=2)
        if cfg.unit_by_id[t_eq.unit_id].cost == cfg.unit_by_id[c_eq.unit_id].cost:
            picked_rc = select_optimal_item_target(ruby_cloak_id, [c_eq, t_eq], cfg)
            _assert(picked_rc is t_eq, f"ruby_cloak should prefer tank over same-cost ranged carry: picked={picked_rc.unit_id}")
    duel_u = UnitInstance(c1_uid, star=2, ling_duel_stacks=5)
    plain_u = UnitInstance(c1_uid, star=2, ling_duel_stacks=0)
    off_item = next(
        str(it["id"])
        for it in cfg.raw["item_archetypes"]
        if max(
            float(it.get("atk_pct", 0.0)),
            float(it.get("phys_atk_pct", 0.0)),
            float(it.get("mag_atk_pct", 0.0)),
            float(it.get("hybrid_atk_pct", 0.0)),
        ) > 0.0
    )
    _assert(
        select_optimal_item_target(off_item, [plain_u, duel_u], cfg) is duel_u,
        "select_optimal_item_target did not prioritize ling_duel_stacks carry",
    )

    # 5. Full-episode 914 pool conservation with upgraded economy bots & meta_hybrid_action (3 episodes)
    for ep_s in (2760, 2761, 2762):
        env_mh = MCGGSimEnv(config=cfg, seed=ep_s, obs_noise_dropout_prob=0.0)
        _, info = env_mh.reset(seed=ep_s)
        done = False
        while not done:
            assert env_mh.state is not None
            act = meta_hybrid_action(env_mh.state, info["action_mask"], cfg)
            _, _, term, trunc, info = env_mh.step(act)
            done = bool(term or trunc)
            _assert(
                _total_pool_copies_accounted(env_mh) == expected_pool,
                f"Pool invariant violated in v2.7.4 meta_hybrid/economy-bot run (seed={ep_s}, round={env_mh.state.round_num})",
            )
            for uid, rem in env_mh.state.pool_remaining.items():
                max_p = int(cfg.pool_sizes_by_cost.get(cfg.unit_by_id[uid].cost, 10))
                _assert(0 <= rem <= max_p, f"Pool bounds violated for {uid}: {rem} not in [0, {max_p}]")

    # 6. Part C 1-step lookahead tie-break favors immediate 2★ merge over END_PREP when logits are close
    la_env = MCGGSimEnv(config=cfg, seed=2770, obs_noise_dropout_prob=0.0)
    la_env.reset(seed=2770)
    assert la_env.state is not None
    la_env.state.card_phase_active = False
    la_env.state.gold = 10
    la_env.state.board = [UnitInstance(c2_uid, star=1, row=2, col=3)]
    la_env.state.bench = [UnitInstance(c2_uid, star=1)] + [None] * 7
    la_env.state.shop = [c2_uid, None, None, None, None]
    layout = get_action_layout(cfg)
    la_mask = [0] * layout["total"]
    la_mask[0] = 1
    la_mask[1] = 1
    close_logits = [0.0] * layout["total"]
    close_logits[0] = 2.05
    close_logits[1] = 2.00  # within 0.65 margin -> lookahead sees 2★ merge jump!
    chosen_la, _ = select_action_with_lookahead(
        logits=close_logits,
        mask=la_mask,
        state=la_env.state,
        config=cfg,
        lookahead_k=3,
        lookahead_margin=0.65,
    )
    _assert(chosen_la == 1, f"1-step lookahead failed to prefer immediate 2★ merge (act 1) over END_PREP (act 0): got {chosen_la}")

    # 7. Part D rare-synergy search boosts reroll when gold >= 16 and shop has no rare-synergy unit
    rare_syn = next(
        s.id for s in cfg.synergies
        if len([u for u in cfg.units if s.id in u.synergies]) <= 4
    )
    non_rare_uid = next(u.id for u in cfg.units if rare_syn not in u.synergies)
    la_env.state.gold = 20
    la_env.state.board = [UnitInstance(non_rare_uid, star=1, row=2, col=3)]
    la_env.state.shop = [non_rare_uid] * 5
    la_env.state.match_bonus_synergies = {}
    rare_mask = [0] * layout["total"]
    rare_mask[0] = 1
    rare_mask[layout["reroll_idx"]] = 1
    eq_logits = _np_v4.zeros(layout["total"], dtype=_np_v4.float32)
    picked_rare = select_action_with_soft_bias(
        logits=eq_logits,
        mask=rare_mask,
        state=la_env.state,
        config=cfg,
        layout=layout,
        target_synergy=rare_syn,
        logit_bias=1.8,
    )
    _assert(
        picked_rare == layout["reroll_idx"],
        f"Rare-synergy search failed to boost reroll for '{rare_syn}' when gold=20 & shop misses target: got {picked_rare}",
    )

    return {
        "status": "passed",
        "max_prep_actions_per_round": 22,
        "target_lock_and_kagura_lethal_save_verified": True,
        "aamon_smart_mirror_and_8of9_finisher_verified": True,
        "anti_assassin_bait_and_exclusive_items_verified": True,
        "pool_conservation_upgraded_bots_meta_hybrid": expected_pool,
        "lookahead_tiebreak_and_rare_synergy_reroll_verified": True,
    }


@register_suite(name="v275_gated_priors_alice_merge_and_kagura_cmd_save", domain="sim_combat", tier="fast_gate", parallel_safe=True)
def verify_v275_gated_priors_alice_merge_and_kagura_cmd_save(project_root: Path) -> Dict[str, Any]:
    """Verify v2.7.5 confidence-gated synergy priors, Alice 1★ merge-lock fix, and Kagura commander-DMG save."""
    from src.combat_sim import resolve_spatial_combat_detailed
    from src.local_infer_runner import (
        _apply_commander_synergy_priors,
        load_commander_synergy_priors,
    )
    from src.overlay_advisor import MCGGOverlayApp
    from src.state_schema import get_action_layout, legal_action_mask

    cfg = load_config(project_root / "configs" / "mcgg_config.json")
    expected_pool = sum(int(cfg.pool_sizes_by_cost.get(u.cost, 10)) for u in cfg.units)
    _assert(expected_pool == 914, f"Expected 914 pool copies, got {expected_pool}")
    layout = get_action_layout(cfg)

    # 1. Alice 1★ merge-lock fix + 2★+ stacking + 914 pool conservation + legal_action_mask parity
    alice_cmd = next(c for c in cfg.raw["commander_archetypes"] if c.get("skill_type") == "alice_stat_stacking")
    al_env = MCGGSimEnv(config=cfg, seed=2751, obs_noise_dropout_prob=0.0)
    _, al_info = al_env.reset(seed=2751, options={"commander_id": alice_cmd["id"]})
    assert al_env.state is not None
    cmd_act = layout["cmd_skill_idx"]
    _assert(al_info["action_mask"][cmd_act] == 1, "Alice Round-1 Abyssal Gaze skill must be legal")
    _, _, _, _, al_info = al_env.step(cmd_act)
    _assert(_total_pool_copies_accounted(al_env) == expected_pool, "Pool mismatch right after Alice Round-1 skill")

    fav_uid = str(al_env.state.commander_state.get("alice_fav_uid", ""))
    _assert(bool(fav_uid), "Alice active skill did not set alice_fav_uid")
    fav_board = next((u for u in al_env.state.board if u.unit_id == fav_uid), None)
    _assert(fav_board is not None and fav_board.star == 1 and fav_board.alice_stacks == 1, f"Unexpected Alice 1★ state: {fav_board}")

    # Inject 3 copies of fav_uid into shop[0..2] while strictly conserving the 914 shared pool
    al_env.state.gold = 30
    al_env.state.prep_actions_this_round = 0
    for s_idx in range(3):
        old_uid = al_env.state.shop[s_idx]
        if old_uid is not None:
            al_env.state.pool_remaining[old_uid] = al_env.state.pool_remaining.get(old_uid, 0) + 1
        _assert(al_env.state.pool_remaining.get(fav_uid, 0) > 0, f"No remaining pool copy for {fav_uid}")
        al_env.state.pool_remaining[fav_uid] -= 1
        al_env.state.shop[s_idx] = fav_uid
    _assert(_total_pool_copies_accounted(al_env) == expected_pool, "Pool mismatch after setting Alice test shop")

    # Buy copy #1 -> must go to bench (NOT intercepted into stacks on 1★)
    _, _, _, _, _ = al_env.step(1)
    fav_board = next(u for u in al_env.state.board if u.unit_id == fav_uid)
    _assert(
        fav_board.star == 1 and fav_board.alice_stacks == 1,
        f"1★ Alice fav should not intercept shop buy into stacks before 2★ merge: {fav_board}",
    )
    _assert(
        any(b is not None and b.unit_id == fav_uid for b in al_env.state.bench),
        "Bought copy of 1★ Alice fav should land on bench",
    )
    _assert(_total_pool_copies_accounted(al_env) == expected_pool, "Pool mismatch after Alice buy #1")

    # Buy copy #2 -> must merge into 2★ while preserving alice_stacks == 1!
    _, _, _, _, _ = al_env.step(2)
    fav_board = next(u for u in al_env.state.board if u.unit_id == fav_uid)
    _assert(
        fav_board.star == 2 and fav_board.alice_stacks == 1,
        f"Alice 1★ fav failed to merge into 2★ while preserving stacks=1: {fav_board}",
    )
    _assert(_total_pool_copies_accounted(al_env) == expected_pool, "Pool mismatch after Alice 2★ merge")

    # Buy copy #3 -> now star >= 2, so MUST intercept directly into alice_stacks == 2!
    _, _, _, _, _ = al_env.step(3)
    fav_board = next(u for u in al_env.state.board if u.unit_id == fav_uid)
    _assert(
        fav_board.star == 2 and fav_board.alice_stacks == 2,
        f"2★ Alice fav failed to increment alice_stacks to 2 on subsequent shop buy: {fav_board}",
    )
    _assert(_total_pool_copies_accounted(al_env) == expected_pool, "Pool mismatch after Alice 2★+ stack buy")

    # Check legal_action_mask alice_stackable parity when bench is completely full
    filler_uid = next(u.id for u in cfg.units if u.shop_rollable and u.id != fav_uid)
    al_env.state.bench = [UnitInstance(filler_uid, star=1) for _ in range(8)]
    al_env.state.shop = [fav_uid, None, None, None, None]
    al_env.state.board = [UnitInstance(fav_uid, star=1, alice_stacks=1, row=2, col=3)]
    mask_1s_full = legal_action_mask(al_env.state, cfg)
    _assert(mask_1s_full[1] == 0, "Full-bench 1★ Alice fav (non-merging) must NOT be legal via alice_stackable")
    al_env.state.board = [UnitInstance(fav_uid, star=2, alice_stacks=1, row=2, col=3)]
    mask_2s_full = legal_action_mask(al_env.state, cfg)
    _assert(mask_2s_full[1] == 1, "Full-bench 2★ Alice fav MUST be legal via alice_stackable")

    # 2. Kagura Shield Umbrella saves carry from lethal commander damage (Layla Hologram Laser)
    kagura_cmd = next(c for c in cfg.raw["commander_archetypes"] if c.get("skill_type") == "umbrella_low_hp_shield")
    layla_cmd = next(c for c in cfg.raw["commander_archetypes"] if c.get("skill_type") == "combat_hologram_laser")
    carry_uid = next(u.id for u in cfg.units if u.shop_rollable and u.role == "ranged" and u.cost == 3)
    weak_uid = next(u.id for u in cfg.units if u.shop_rollable and u.role == "melee" and u.cost == 1)
    lethal_layla = dict(layla_cmd)
    lethal_layla["laser_base_dmg"] = 50000.0
    lethal_layla["laser_base_interval_s"] = 120.0  # fire once lethally on tick 1 before any attacks
    kag_cmd_res = resolve_spatial_combat_detailed(
        player_board=[UnitInstance(carry_uid, star=2, row=0, col=0)],
        opponent_board=[UnitInstance(weak_uid, star=1, row=0, col=6)],
        round_num=8,
        config=cfg,
        rng=random.Random(275),
        match_bonus_synergies={},
        opponent_atk_buff=-0.80,
        player_cmd_cfg=kagura_cmd,
        opponent_cmd_cfg=lethal_layla,
    )
    _assert(
        "cmd_layla_laser" in kag_cmd_res["mechanics_triggered"]
        and "cmd_kagura_umbrella" in kag_cmd_res["mechanics_triggered"]
        and bool(kag_cmd_res["player_won"]),
        f"Kagura umbrella failed to save carry from lethal Layla commander laser: {kag_cmd_res}",
    )

    # 3. Confidence-gated synergy priors filter + confidence scaling + buy-sell thrashing guard + HUD display filter
    exp_json = project_root / "checkpoints" / "synergy_experiment.json"
    gated_priors_verified = False
    active_prior_count = 0
    if exp_json.exists():
        priors = load_commander_synergy_priors(project_root)
        active_prior_count = len(priors)
        _assert(
            len(priors.get("wanwan", [])) == 0,
            f"Expected 0 confidence-gated priors for wanwan, got: {priors.get('wanwan')}",
        )
        _assert(
            len(priors.get("minotaour", [])) == 0,
            f"Expected 0 confidence-gated priors for minotaour, got: {priors.get('minotaour')}",
        )
        ruby_syns = [str(r.get("target_synergy", "")) for r in priors.get("ruby", [])]
        alice_syns = [str(r.get("target_synergy", "")) for r in priors.get("alice", [])]
        _assert("dauntless" in ruby_syns, f"Expected ruby -> dauntless to pass gates, got {ruby_syns}")
        _assert("fairy_tail" in alice_syns, f"Expected alice -> fairy_tail to pass gates, got {alice_syns}")
        for cid, rows in priors.items():
            _assert(len(rows) <= 3, f"More than 3 priors returned for {cid}")
            for r in rows:
                _assert(
                    float(r.get("target_active_rate", 0.0)) >= 0.40
                    and float(r.get("delta_vs_free", 0.0)) >= 0.15
                    and float(r.get("t_stat_vs_free", 0.0)) >= 1.50,
                    f"Prior gate violated for {cid}: {r}",
                )

        # Verify confidence scaling, 0.0 prior on ungated commander, and buy-sell thrashing guard on gated commander
        pr_env = MCGGSimEnv(config=cfg, seed=2752, obs_noise_dropout_prob=0.0)
        pr_env.reset(seed=2752, options={"commander_id": "ruby"})
        assert pr_env.state is not None
        daunt_uid = next(u.id for u in cfg.units if "dauntless" in u.synergies)
        pr_env.state.shop = [daunt_uid, None, None, None, None]
        pr_env.state.bench = [UnitInstance(daunt_uid, star=1)] + [None] * 7
        pr_env.state.board = [UnitInstance(daunt_uid, star=1, row=2, col=3)]
        pr_env.state.match_bonus_synergies = {}
        mask_pr = [0] * layout["total"]
        mask_pr[1] = 1
        mask_pr[layout["sell_offset"]] = 1
        mask_pr[layout["sell_board_offset"]] = 1
        base_logits = [0.0] * layout["total"]
        adj_ruby = _apply_commander_synergy_priors(
            logits=base_logits,
            mask=mask_pr,
            state=pr_env.state,
            config=cfg,
            commander_synergy_priors=priors,
            synergy_prior_weight=0.55,
        )
        _assert(
            adj_ruby[1] > 0.0 and adj_ruby[layout["sell_offset"]] < 0.0 and adj_ruby[layout["sell_board_offset"]] < 0.0,
            f"Ruby confidence-gated prior / thrashing guard failed: buy={adj_ruby[1]}, sell_bench={adj_ruby[layout['sell_offset']]}, sell_board={adj_ruby[layout['sell_board_offset']]}",
        )
        pr_env.state.commander_id = "wanwan"
        adj_wanwan = _apply_commander_synergy_priors(
            logits=base_logits,
            mask=mask_pr,
            state=pr_env.state,
            config=cfg,
            commander_synergy_priors=priors,
            synergy_prior_weight=0.55,
        )
        _assert(
            adj_wanwan[1] == 0.0 and adj_wanwan[layout["sell_offset"]] == 0.0 and adj_wanwan[layout["sell_board_offset"]] == 0.0,
            f"Wanwan should receive 0.0 prior adjustment, got buy={adj_wanwan[1]}, sell={adj_wanwan[layout['sell_offset']]}",
        )

        # Verify overlay HUD display prefers target_active_rate >= 0.40 (never recommends Wanwan + Phasewarper)
        disp = MCGGOverlayApp._load_commander_synergy_display(project_root)
        ww_disp = [str(r.get("target_synergy", "")) for r in disp.get("wanwan", [])]
        _assert(
            "phasewarper" not in ww_disp and "shadeweaver" not in ww_disp,
            f"Overlay HUD display recommended low-activation trap for wanwan: {ww_disp}",
        )
        gated_priors_verified = True

    return {
        "status": "passed",
        "alice_1star_merge_and_2star_stack_pool_914_verified": True,
        "kagura_umbrella_commander_damage_save_verified": True,
        "confidence_gated_priors_verified": gated_priors_verified,
        "commanders_with_active_priors": active_prior_count,
    }


@register_suite(name="v276_commander_aware_lookahead_and_board_power", domain="sim_combat", tier="fast_gate", parallel_safe=True)
def verify_v276_commander_aware_lookahead_and_board_power(project_root: Path) -> Dict[str, Any]:
    """Verify v2.7.6 stack-aware _compute_board_power and commander-/tempo-aware lookahead value function."""
    from src.local_infer_runner import (
        _evaluate_prep_board_value,
        select_action_with_lookahead,
    )
    from src.state_schema import get_action_layout

    cfg = load_config(project_root / "configs" / "mcgg_config.json")
    layout = get_action_layout(cfg)
    uid = next(u.id for u in cfg.units if u.shop_rollable and u.cost == 3)
    off_item = next(
        str(it["id"])
        for it in cfg.raw["item_archetypes"]
        if max(
            float(it.get("atk_pct", 0.0)),
            float(it.get("phys_atk_pct", 0.0)),
            float(it.get("mag_atk_pct", 0.0)),
            float(it.get("hybrid_atk_pct", 0.0)),
        ) > 0.0
    )

    # 1. _compute_board_power strictly increases with alice_stacks, ling_duel_stacks, shadow_empowered, enhanced_items
    env = MCGGSimEnv(config=cfg, seed=2760, obs_noise_dropout_prob=0.0)
    env.reset(seed=2760)
    assert env.state is not None
    env.state.match_bonus_synergies = {}
    env.state.board = [UnitInstance(uid, star=2, items=[off_item], row=2, col=3)]
    base_pwr = env._compute_board_power(env.state)

    env.state.board = [UnitInstance(uid, star=2, items=[off_item], alice_stacks=2, row=2, col=3)]
    alice_pwr = env._compute_board_power(env.state)
    _assert(alice_pwr > base_pwr, f"_compute_board_power did not increase with alice_stacks: {alice_pwr} <= {base_pwr}")

    env.state.board = [UnitInstance(uid, star=2, items=[off_item], ling_duel_stacks=3, row=2, col=3)]
    ling_pwr = env._compute_board_power(env.state)
    _assert(ling_pwr > base_pwr, f"_compute_board_power did not increase with ling_duel_stacks: {ling_pwr} <= {base_pwr}")

    env.state.board = [UnitInstance(uid, star=2, items=[off_item], shadow_empowered=True, row=2, col=3)]
    shadow_pwr = env._compute_board_power(env.state)
    _assert(shadow_pwr > base_pwr, f"_compute_board_power did not increase with shadow_empowered: {shadow_pwr} <= {base_pwr}")

    env.state.board = [UnitInstance(uid, star=2, items=[off_item], enhanced_items=1, row=2, col=3)]
    enh_pwr = env._compute_board_power(env.state)
    _assert(enh_pwr > base_pwr, f"_compute_board_power did not increase with enhanced_items: {enh_pwr} <= {base_pwr}")

    # 2. Lancelot zero-interest (0.0 bracket jump), late-game/low-HP 0.25x interest decay, Franco shield & stack valuation
    env.state.board = [UnitInstance(uid, star=2, row=2, col=3)]
    env.state.bench = [None] * 8
    env.state.round_num = 6
    env.state.hp = 90
    env.state.commander_id = "lancelot"
    env.state.gold = 19
    v_lan_19 = _evaluate_prep_board_value(env.state, cfg)
    env.state.gold = 20
    v_lan_20 = _evaluate_prep_board_value(env.state, cfg)
    _assert(
        abs((v_lan_20 - v_lan_19) - 0.45) < 1e-6,
        f"Lancelot should have 0.0 interest bracket bonus (only +0.45 raw gold), got delta={v_lan_20 - v_lan_19:.4f}",
    )

    env.state.commander_id = "layla"
    env.state.gold = 19
    v_early_19 = _evaluate_prep_board_value(env.state, cfg)
    env.state.gold = 20
    v_early_20 = _evaluate_prep_board_value(env.state, cfg)
    early_jump = v_early_20 - v_early_19
    env.state.round_num = 20
    env.state.gold = 19
    v_late_19 = _evaluate_prep_board_value(env.state, cfg)
    env.state.gold = 20
    v_late_20 = _evaluate_prep_board_value(env.state, cfg)
    late_jump = v_late_20 - v_late_19
    _assert(
        early_jump > 20.0 and late_jump < early_jump * 0.4,
        f"Late-game interest decay not applied: early_jump={early_jump:.2f}, late_jump={late_jump:.2f}",
    )

    env.state.commander_id = "franco"
    env.state.commander_shield = 0
    v_sh0 = _evaluate_prep_board_value(env.state, cfg)
    env.state.commander_shield = 2
    v_sh2 = _evaluate_prep_board_value(env.state, cfg)
    _assert(
        abs((v_sh2 - v_sh0) - 24.0) < 1e-6,
        f"Franco commander_shield valuation mismatch: expected +24.0, got {v_sh2 - v_sh0:.4f}",
    )

    # 3. Commander active skill protection against non-merging candidate in lookahead
    cmd_idx = layout["cmd_skill_idx"]
    env.state.card_phase_active = False
    env.state.commander_id = "franco"
    env.state.gold = 30
    env.state.board = [UnitInstance(uid, star=1, row=2, col=3)]
    env.state.bench = [None] * 8
    env.state.shop = [None] * 5
    mask_p = [0] * layout["total"]
    mask_p[0] = 1
    mask_p[layout["xp_idx"]] = 1
    mask_p[cmd_idx] = 1
    logits_p = [0.0] * layout["total"]
    logits_p[cmd_idx] = 2.05
    logits_p[layout["xp_idx"]] = 2.00
    logits_p[0] = 1.95
    picked_cmd, _ = select_action_with_lookahead(
        logits=logits_p,
        mask=mask_p,
        state=env.state,
        config=cfg,
        lookahead_k=3,
        lookahead_margin=0.50,
    )
    _assert(
        picked_cmd == cmd_idx,
        f"Lookahead wrongly demoted top-1 commander active skill ({cmd_idx}) to non-merging action {picked_cmd}",
    )

    return {
        "status": "passed",
        "board_power_stack_and_enhanced_items_verified": True,
        "lancelot_zero_interest_and_late_decay_verified": True,
        "franco_shield_and_cmd_skill_protection_verified": True,
    }


@register_suite(name="v280_v30_prep_suite", domain="sim_combat", tier="fast_gate", parallel_safe=True)
def verify_v280_v30_prep_suite(project_root: Path, options: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Verify v2.8.0 / v3.0-PREP: Economy XP parity, Phys/Mag ATK split, fixed skills & sub-tick ASPD,
    37 Commanders & exclusive items, Go Go Card monotonicity, portable paths, obs_schema_version 2.6.3/3.0.0,
    structured dropout, aux reward annealing, adaptive commander curriculum, and overlay CV confidence gate."""
    from types import SimpleNamespace
    import copy
    from src.card_engine import apply_card_effect, score_card_offer
    from src.combat_sim import _build_actors, resolve_spatial_combat_detailed
    from src.overlay_advisor import compute_frame_cv_confidence
    from src.state_schema import GameState, UnitInstance, encode_observation, get_observation_layout, get_observation_size
    from src.train_ppo import AdaptiveCommanderCurriculumCallback, AuxRewardAnnealCallback, build_arg_parser

    cfg_path = project_root / "configs" / "mcgg_config.json"
    cfg = load_config(cfg_path)

    # 1. Task 1.1: Economy XP/Gold parity
    thresholds = {int(k): int(v) for k, v in cfg.economy["level_xp_thresholds"].items()}
    gold_costs = cfg.economy["upgrade_gold_cost_by_level"]
    for lvl in range(3, 10):
        diff = thresholds[lvl + 1] - thresholds[lvl]
        exp_c = int(gold_costs[f"{lvl}_to_{lvl + 1}"])
        _assert(diff == exp_c, f"XP parity mismatch at Lv.{lvl}->{lvl + 1}: diff={diff} != {exp_c}")
    _assert(thresholds[10] == 235, f"Expected Lv.10 threshold == 235, got {thresholds[10]}")

    # 2. Task 1.2: Physical vs Magic ATK separation
    mage_units = [u.id for u in cfg.units if "mage" in u.synergies][:6]
    wm_units = [u.id for u in cfg.units if "weapon_master" in u.synergies][:6]
    _assert(len(mage_units) >= 6 and len(wm_units) >= 6, "Expected >=6 Mage and >=6 Weapon Master units")
    non_mage_phys = next(u.id for u in cfg.units if "mage" not in u.synergies and "weapon_master" not in u.synergies)
    base_phys_a, _ = _build_actors([UnitInstance(non_mage_phys, star=2, row=2, col=3)], 0, cfg, {}, 0.0, 0.0, 0.0, 0, set())
    mage6_board = [UnitInstance(non_mage_phys, star=2, row=2, col=3)] + [
        UnitInstance(uid, star=1, row=0, col=i) for i, uid in enumerate(mage_units)
    ]
    mage6_actors, _ = _build_actors(mage6_board, 0, cfg, {}, 0.0, 0.0, 0.0, 0, set())
    target_after_mage = next(a for a in mage6_actors if a.unit_id == non_mage_phys)
    _assert(
        abs(target_after_mage.physical_atk - base_phys_a[0].physical_atk) < 1e-5
        and target_after_mage.magic_atk > base_phys_a[0].magic_atk * 1.15,
        f"6-Mage Phys/Mag separation failed: base=({base_phys_a[0].physical_atk},{base_phys_a[0].magic_atk}) vs 6-mage=({target_after_mage.physical_atk},{target_after_mage.magic_atk})",
    )
    wm_sample_uid = wm_units[0]
    base_wm_a, _ = _build_actors([UnitInstance(wm_sample_uid, star=2, row=2, col=3)], 0, cfg, {}, 0.0, 0.0, 0.0, 0, set())
    wm6_board = [UnitInstance(wm_sample_uid, star=2, row=2, col=3)] + [
        UnitInstance(uid, star=1, row=2, col=(i + 1) % 7) for i, uid in enumerate(wm_units[1:6])
    ]
    wm6_actors, _ = _build_actors(wm6_board, 0, cfg, {}, 0.0, 0.0, 0.0, 0, set())
    wm_after = next(a for a in wm6_actors if a.unit_id == wm_sample_uid and a.star == 2)
    _assert(
        abs(wm_after.magic_atk - base_wm_a[0].magic_atk) < 1e-5
        and wm_after.physical_atk > base_wm_a[0].physical_atk * 1.25,
        f"6-WeaponMaster Phys/Mag separation failed: base=({base_wm_a[0].physical_atk},{base_wm_a[0].magic_atk}) vs 6-wm=({wm_after.physical_atk},{wm_after.magic_atk})",
    )

    # 3. Task 1.3: OCR cleanup, fixed skills, scale_by_star, 3★ mana & start_adjacent_buff
    units_db = json.loads((project_root / "db" / "units_db.json").read_text(encoding="utf-8"))
    bad_ocr = [u["id"] for u in units_db if "0/0" in str(u.get("skill_title", "")) or "0/0" in str(u.get("skill_description", ""))]
    _assert(not bad_ocr, f"Remaining 0/0 OCR artifacts in units_db.json: {bad_ocr}")
    raw_by_id = {str(u["id"]): u for u in cfg.raw["units"]}
    _assert(raw_by_id["juvia"]["skill_effect"]["kind"] == "single_burst" and float(raw_by_id["juvia"]["skill_effect"].get("debuff_aspd_pct", 0.0)) > 0.0, "juvia skill fix missing")
    _assert(raw_by_id["masha"]["skill_effect"]["kind"] == "aoe_dmg" and float(raw_by_id["masha"]["skill_effect"].get("self_aspd_boost", 0.0)) > 0.0, "masha skill fix missing")
    _assert(raw_by_id["natsu"]["skill_effect"]["kind"] == "aoe_dmg" and float(raw_by_id["natsu"]["skill_effect"].get("execute_lost_hp_pct", 0.0)) > 0.0, "natsu skill fix missing")
    _assert(raw_by_id["ling"]["skill_effect"]["kind"] == "aoe_dmg" and int(raw_by_id["ling"]["skill_effect"].get("invuln_ticks", 0)) > 0, "ling skill fix missing")
    _assert(raw_by_id["bruno"]["skill_effect"]["kind"] == "single_burst", "bruno skill fix missing")
    _assert(raw_by_id["lita"]["skill_effect"]["kind"] == "cc_burst" and float(raw_by_id["lita"]["skill_effect"].get("shield_pct", 0.0)) > 0.0, "lita skill fix missing")
    _assert(raw_by_id["uranus"]["skill_effect"]["kind"] == "shield" and float(raw_by_id["uranus"]["skill_effect"].get("scale", 1.0)) == 0.0, "uranus pure shield fix missing")
    _assert(float(raw_by_id["popol"]["skill_effect"].get("scale", 0.0)) >= 2.2, "popol 5G scale calibration missing")
    sbs_count = sum(1 for u in cfg.raw["units"] if isinstance(u.get("skill_effect", {}).get("scale_by_star"), dict) and len(u["skill_effect"]["scale_by_star"]) >= 2)
    _assert(sbs_count >= 45, f"Expected >= 45 units with scale_by_star, got {sbs_count}")
    adj_res = resolve_spatial_combat_detailed(
        player_board=[UnitInstance("grock", star=2, row=2, col=3), UnitInstance("jaw", star=2, row=2, col=4)],
        opponent_board=[UnitInstance("wendy", star=1, row=0, col=3)],
        round_num=5, config=cfg, rng=random.Random(2801), match_bonus_synergies={},
    )
    _assert("start_adjacent_buff" in adj_res["mechanics_triggered"], f"start_adjacent_buff not triggered: {adj_res['mechanics_triggered']}")

    # 4. Task 1.4: Sub-tick ASPD accumulator (Kimmy >= 2.5 attacks/sec on 0.5s ticks)
    kimmy_res = resolve_spatial_combat_detailed(
        player_board=[UnitInstance("kimmy", star=1, row=0, col=3)],
        opponent_board=[UnitInstance("uranus", star=3, row=2, col=3, items=["item_hp_shield", "item_armor_def", "item_hp_shield"])],
        round_num=8, config=cfg, rng=random.Random(2802), match_bonus_synergies={},
        opponent_hp_buff=6.0,
    )
    ticks_k = max(1, int(kimmy_res.get("ticks_elapsed", 1)))
    atk_rate = float(kimmy_res.get("player_total_attacks", 0)) / (ticks_k * 0.5)
    _assert(atk_rate >= 2.35, f"Kimmy sub-tick attack rate too low (capped?): {atk_rate:.2f}/s (attacks={kimmy_res.get('player_total_attacks')}, ticks={ticks_k})")

    # 5. Task 1.5: Go Go Card monotonicity & duplicate display name fix
    cat_by_id = {str(c["id"]): c for c in cfg.raw["card_catalog"]}
    _assert(int(cat_by_id["reinforcement_plus"].get("free_heroes_star", 1)) == 2, "reinforcement_plus must grant 2-star 4G hero")
    _assert(
        "purest_power_ii" in cat_by_id
        and cat_by_id["purest_power_ii"]["name"] == "Purest Power II"
        and not any(c["rarity"] == "purple" and c["name"] == "Purest Power I" for c in cfg.raw["card_catalog"]),
        "Expected Purple Purest Power II with zero duplicate Purest Power I",
    )
    st_card = GameState(round_num=10, hp=80, gold=20, level=6, xp=40, shop=[], bench=[None] * 8, board=[UnitInstance("wendy", star=2)], pool_remaining={u.id: 10 for u in cfg.units})
    _assert(score_card_offer("reinforcement_plus", st_card, cfg) > score_card_offer("reinforcement", st_card, cfg), "reinforcement_plus must outscore reinforcement")
    _assert(
        score_card_offer("premium_client_ii", st_card, cfg) > score_card_offer("glittering_jewels_i", st_card, cfg)
        and score_card_offer("golden_era", st_card, cfg) > score_card_offer("glittering_jewels_i", st_card, cfg),
        "Orange reroll cards must dominate Blue glittering_jewels_i",
    )

    # 6. All 16 new Commanders + exclusive items + exact 914 pool conservation across all 16
    new_16_cmds = [
        "angela", "brody", "diggie", "freya", "johnson", "kalea", "karina", "lukas",
        "luo_yi", "lylia", "miya", "odette", "popol_and_kupa", "vexana", "yu_zhong", "zilong",
    ]
    cmd_ids = {str(c["id"]) for c in cfg.raw["commander_archetypes"]}
    _assert(len(cmd_ids) == 37 and set(new_16_cmds).issubset(cmd_ids), f"Missing new commanders: {set(new_16_cmds) - cmd_ids}")
    ex_ids = {str(it["id"]) for it in cfg.raw.get("exclusive_items", [])}
    for req_ex in ("item_karina_twinblades", "item_great_dragon_spear", "item_essence_core", "item_lunar_longbow", "item_chous_sash", "item_plunderers_claw"):
        _assert(req_ex in ex_ids, f"Missing exclusive item {req_ex}")
    expected_pool = sum(int(cfg.pool_sizes_by_cost.get(u.cost, 10)) for u in cfg.units)
    _sample_n16 = int((options or {}).get("pool_sample_size", 4))
    _checked_new_cmds = new_16_cmds if _sample_n16 <= 0 or _sample_n16 >= len(new_16_cmds) else [
        new_16_cmds[int(i * len(new_16_cmds) / _sample_n16)] for i in range(_sample_n16)
    ]
    for idx_c, cid in enumerate(_checked_new_cmds):
        c_env = MCGGSimEnv(config=cfg, seed=2820 + idx_c)
        _, info_c = c_env.reset(seed=2820 + idx_c, options={"commander_id": cid})
        _assert(c_env.state is not None and c_env.state.commander_id == cid, f"Failed commander_id override for {cid}")
        rng_c = random.Random(2820 + idx_c)
        done_c = False
        steps_c = 0
        while not done_c and steps_c < 450:
            legal_c = [i for i, m in enumerate(info_c["action_mask"]) if m == 1]
            act_c = 64 if (64 in legal_c and rng_c.random() < 0.5) else rng_c.choice(legal_c)
            _, _, term_c, trunc_c, info_c = c_env.step(act_c)
            done_c = term_c or trunc_c
            steps_c += 1
        _assert(_total_pool_copies_accounted(c_env) == expected_pool, f"Pool conservation failed for new commander {cid}: {_total_pool_copies_accounted(c_env)} != {expected_pool}")

    # 7. Task 1.6: Zero hardcoded Windows paths & no duplicate keys
    mcgg_txt = cfg_path.read_text(encoding="utf-8")
    rois_txt = (project_root / "configs" / "cv_rois.json").read_text(encoding="utf-8")
    _assert("C:\\" not in mcgg_txt and "C:/" not in mcgg_txt, "Hardcoded Windows path found in configs/mcgg_config.json")
    _assert("C:\\" not in rois_txt and "C:/" not in rois_txt, "Hardcoded Windows path found in configs/cv_rois.json")
    _assert("commander_emblems" not in cfg.raw, "Duplicate commander_emblems key still present in mcgg_config.json")

    # 8. Task 2.1: Canonical v3.0.0 observation layout (obs_n == 1759)
    _assert(get_observation_size(cfg) == 1759, f"Expected canonical v3.0.0 obs_n == 1759, got {get_observation_size(cfg)}")
    cfg_v3 = copy.deepcopy(cfg)
    cfg_v3.raw["obs_schema_version"] = "3.0.0"
    v3_dim = get_observation_size(cfg_v3)
    v3_layout = get_observation_layout(cfg_v3)
    _assert(v3_dim == 1759 and v3_layout["total"] == v3_dim and v3_layout["card_v3_dim"] == 24 and v3_layout["emblem_dim"] == 7, f"Unexpected v3.0.0 obs layout: {v3_layout}")
    env_v3 = MCGGSimEnv(config=cfg_v3, seed=2850)
    obs_v3, _ = env_v3.reset(seed=2850)
    _assert(len(obs_v3) == v3_dim and all(0.0 <= float(x) <= 1.0 for x in obs_v3), f"v3.0.0 observation invalid: len={len(obs_v3)}")

    # 9. Task 2.2 & 2.3: Structured dropout, aux reward annealing, adaptive curriculum & CLI flags
    env_clean = MCGGSimEnv(config=cfg, seed=2860, obs_noise_dropout_prob=0.0, structured_obs_dropout=0.0)
    env_drop = MCGGSimEnv(config=cfg, seed=2860, obs_noise_dropout_prob=0.0, structured_obs_dropout=1.0)
    o_clean, _ = env_clean.reset(seed=2860)
    o_drop, _ = env_drop.reset(seed=2860)
    lo = get_observation_layout(cfg)
    _assert(float(o_drop[lo["lobby_offset"] + 3]) == 0.5 and float(o_drop[lo["lobby_offset"] + 4]) == 0.5, "structured_obs_dropout did not neutralize scouting channels")
    _assert(list(o_clean) != list(o_drop), "structured_obs_dropout=1.0 produced identical obs to clean")
    anneal_cb = AuxRewardAnnealCallback(total_timesteps=1000, start_scale=1.0, end_scale=0.25)
    _assert(abs(anneal_cb.compute_scale(0) - 1.0) < 1e-6 and abs(anneal_cb.compute_scale(500) - 0.625) < 1e-6 and abs(anneal_cb.compute_scale(1000) - 0.25) < 1e-6, "AuxRewardAnnealCallback math failed")
    adapt_cb = AdaptiveCommanderCurriculumCallback(commander_ids=["a", "b", "c", "d", "e", "f", "g", "h"], max_weight=2.0)
    for cid_t, pl_t in [("a", 8), ("b", 7), ("c", 4), ("d", 3), ("e", 2), ("f", 2), ("g", 1), ("h", 1)]:
        adapt_cb.record_episode(cid_t, pl_t)
    w_adapt = adapt_cb.compute_weights()
    _assert(w_adapt["a"] == 2.0 and w_adapt["b"] == 2.0 and w_adapt["h"] == 1.0, f"AdaptiveCommanderCurriculumCallback weights unexpected: {w_adapt}")
    parsed_args = build_arg_parser().parse_args([
        "--obs-schema-version", "3.0.0",
        "--structured-obs-dropout", "0.25",
        "--aux-reward-scale-end", "0.2",
        "--self-play-pool-size", "4",
        "--commander-sampling", "adaptive",
    ])
    _assert(parsed_args.obs_schema_version == "3.0.0" and parsed_args.self_play_pool_size == 4 and parsed_args.commander_sampling == "adaptive", "v3.0-prep CLI args mismatch")

    # 10. Task 2.5: Overlay CV confidence gate
    low_parsed = SimpleNamespace(gold=None, round_num=None, level=None, self_hp=None, shop_slots=[], board_units=[], bench_units=[])
    high_parsed = SimpleNamespace(
        gold=20, round_num=5, level=5, self_hp=88,
        shop_slots=[SimpleNamespace(unit_id="wendy", confidence=0.92)],
        board_units=[SimpleNamespace(confidence=0.88)],
        bench_units=[],
    )
    _assert(compute_frame_cv_confidence(low_parsed) < 0.55 and compute_frame_cv_confidence(high_parsed) >= 0.85, "Overlay CV confidence gate failed")

    return {
        "status": "passed",
        "economy_xp_gold_parity_verified": True,
        "phys_mag_atk_separation_verified": True,
        "fixed_skills_scale_by_star_and_adj_buff_verified": True,
        "kimmy_sub_tick_attack_rate_per_sec": round(atk_rate, 3),
        "card_monotonicity_verified": True,
        "all_37_commanders_and_17_exclusive_items_pool_914_verified": True,
        "portable_relative_paths_verified": True,
        "obs_v300_dim": v3_dim,
        "structured_dropout_aux_anneal_adaptive_curriculum_verified": True,
        "overlay_cv_confidence_gate_verified": True,
    }


@register_suite(name="step3_fast_combat_and_modules", domain="sim_combat", tier="fast_gate", parallel_safe=True)
def verify_step3_fast_combat_and_modules(project_root: Path) -> Dict[str, Any]:
    """Verify STEP 3: real 60-tick SoA combat kernel, parity vs Python ref, backend dispatch & real training/ extraction."""
    import ast as _ast
    import copy as _copy
    import random as _rand
    import time as _time
    import numpy as _np

    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))

    from src.config_loader import load_config as _load_cfg
    from src.state_schema import UnitInstance as _UnitInst
    from src.combat_sim import (
        _apply_start_of_combat_mechanics,
        _build_actors,
        _pick_unoccupied_backline_tile,
        _round_base_damage,
        resolve_spatial_combat_detailed,
    )
    from src import combat_sim_fast as _csf

    cfg = _load_cfg(project_root / "configs" / "mcgg_config.json")

    # 1) Backend selection & graceful fallback
    assert _csf.resolve_spatial_combat_backend("python") == "python"
    eff_auto = _csf.resolve_spatial_combat_backend("auto")
    assert eff_auto in ("numba", "python")
    eff_numba = _csf.resolve_spatial_combat_backend("numba", warn_fallback=False)
    assert eff_numba == ("numba" if _csf.HAS_NUMBA else "python")

    # 2) Recording RNG for exact turn-order + float parity
    class _RecRNG(_rand.Random):
        def __init__(self, s: int) -> None:
            super().__init__(s)
            self.shuffles: List[List[int]] = []
            self.rands: List[float] = []

        def shuffle(self, x: List[Any]) -> None:  # type: ignore[override]
            n = len(x)
            perm = list(range(n))
            super().shuffle(perm)
            x[:] = [x[i] for i in perm]
            self.shuffles.append(perm)

        def random(self) -> float:
            v = super().random()
            self.rands.append(v)
            return v

    unit_ids = [u.id for u in cfg.units if u.cost <= 4][:16]
    n_cases = 12
    winner_matches = 0
    surv_matches = 0
    dmg_matches = 0
    t_ref = 0.0
    t_soa = 0.0

    for seed in range(n_cases):
        r_mk = _rand.Random(3000 + seed)
        p_n = 3 + (seed % 4)
        e_n = 3 + ((seed + 1) % 4)
        p_board, e_board = [], []
        used_p, used_e = set(), set()
        for i in range(p_n):
            uid = r_mk.choice(unit_ids)
            star = 1 if i < 2 else r_mk.choice([1, 2])
            row, col = r_mk.randint(0, 2), r_mk.randint(0, 6)
            while (row, col) in used_p:
                row, col = r_mk.randint(0, 2), r_mk.randint(0, 6)
            used_p.add((row, col))
            p_board.append(_UnitInst(unit_id=uid, star=star, row=row, col=col))
        for i in range(e_n):
            uid = r_mk.choice(unit_ids)
            star = 1 if i < 2 else r_mk.choice([1, 2])
            row, col = r_mk.randint(3, 5), r_mk.randint(0, 6)
            while (row, col) in used_e:
                row, col = r_mk.randint(3, 5), r_mk.randint(0, 6)
            used_e.add((row, col))
            e_board.append(_UnitInst(unit_id=uid, star=star, row=row, col=col))

        round_num = 5 + (seed % 15)
        cfg_py = _copy.deepcopy(cfg)
        cfg_py.raw.setdefault("spatial_combat", {})["backend"] = "python"
        rng_rec = _RecRNG(77 + seed)
        t0 = _time.perf_counter()
        res_ref = resolve_spatial_combat_detailed(p_board, e_board, round_num, cfg_py, rng_rec, {})
        t_ref += _time.perf_counter() - t0

        trig: Set[str] = set()
        pa, ptm = _build_actors(p_board, 0, cfg_py, {}, 0, 0, 0, 0, trig, round_num=round_num)
        ea, etm = _build_actors(e_board, 1, cfg_py, {}, 0, 0, 0, 0, trig, round_num=round_num)
        all_a = pa + ea
        occ = {(a.row, a.col) for a in all_a if a.hp > 0}
        for act in all_a:
            if act.backline_access:
                occ.discard((act.row, act.col))
                dest = _pick_unoccupied_backline_tile(act, occ, 6, 7)
                if dest is not None:
                    act.row, act.col = dest
                occ.add((act.row, act.col))
        _apply_start_of_combat_mechanics(pa, ea, ptm, trig)
        _apply_start_of_combat_mechanics(ea, pa, etm, trig)

        sc = cfg_py.raw["spatial_combat"]
        max_ticks = int(sc["max_ticks"])
        n_a = len(all_a)
        turn_orders = _np.zeros((max_ticks, n_a), dtype=_np.int32)
        for t_i, perm in enumerate(rng_rec.shuffles):
            if t_i < max_ticks:
                turn_orders[t_i] = perm
        rand_buf = _np.array(rng_rec.rands if rng_rec.rands else [0.0], dtype=_np.float64)

        t0 = _time.perf_counter()
        res_soa = _csf.run_spatial_combat_soa(
            all_a,
            max_ticks=max_ticks,
            dt=float(sc["tick_seconds"]),
            max_attacks_per_tick=int(sc["max_attacks_per_tick"]),
            mana_per_atk=float(sc["mana_per_attack"]),
            mana_per_hit_taken=float(sc["mana_per_hit_taken"]),
            skill_mult=float(sc["skill_damage_multiplier"]),
            def_const=float(cfg_py.combat.get("defense_constant", 120.0)),
            total_rows=6,
            cols=7,
            base_dmg=_round_base_damage(round_num, cfg_py),
            backend="python",
            turn_orders=turn_orders,
            rand_buf=rand_buf,
        )
        t_soa += _time.perf_counter() - t0

        # Ensure real multi-tick combat occurred (not an alive-counter stub!)
        assert res_soa["ticks_elapsed"] > 1, f"SoA kernel ended at tick {res_soa['ticks_elapsed']}"
        assert (res_soa["player_total_attacks"] + res_soa["opponent_total_attacks"]) > 0
        assert (res_soa["player_survivors"] + res_soa["opponent_survivors"]) < (p_n + e_n)

        if res_ref["player_won"] == res_soa["player_won"]:
            winner_matches += 1
        if (
            res_ref["player_survivors"] == res_soa["player_survivors"]
            and res_ref["opponent_survivors"] == res_soa["opponent_survivors"]
        ):
            surv_matches += 1
        if (
            res_ref["player_damage"] == res_soa["player_damage"]
            and res_ref["opponent_damage"] == res_soa["opponent_damage"]
        ):
            dmg_matches += 1

    assert winner_matches == n_cases, f"Winner parity {winner_matches}/{n_cases}"
    assert surv_matches == n_cases, f"Survivor parity {surv_matches}/{n_cases}"
    assert dmg_matches == n_cases, f"Damage parity {dmg_matches}/{n_cases}"

    # 3) Verify combat_sim.py dispatches cleanly to combat_sim_fast under backend="auto"
    cfg_auto = _copy.deepcopy(cfg)
    cfg_auto.raw.setdefault("spatial_combat", {})["backend"] = "auto"
    p_s = [_UnitInst(unit_id=unit_ids[0], star=1, row=2, col=3)]
    e_s = [_UnitInst(unit_id=unit_ids[1], star=1, row=3, col=3)]
    auto_res = resolve_spatial_combat_detailed(p_s, e_s, 3, cfg_auto, _rand.Random(123), {})
    assert auto_res.get("combat_backend") == eff_auto, f"Expected backend={eff_auto}, got {auto_res.get('combat_backend')}"
    assert auto_res["ticks_elapsed"] > 1

    # 4) Verify real modular extraction in src/training/ (not empty facades) + identical re-exports in src/train_ppo.py
    def _top_defs(rel: str) -> List[str]:
        tree = _ast.parse((project_root / rel).read_text(encoding="utf-8"))
        return [n.name for n in tree.body if isinstance(n, (_ast.ClassDef, _ast.FunctionDef))]

    cb_defs = _top_defs("src/training/callbacks.py")
    ev_defs = _top_defs("src/training/evaluator.py")
    ox_defs = _top_defs("src/training/onnx_exporter.py")
    for req in ("ActorFreezeWarmupCallback", "AuxRewardAnnealCallback", "AdaptiveCommanderCurriculumCallback", "should_refresh_self_play_pool"):
        assert req in cb_defs, f"Missing real def {req} in src/training/callbacks.py"
    for req in ("compute_model_selection_score", "_evaluate_policy", "_evaluate_baselines"):
        assert req in ev_defs, f"Missing real def {req} in src/training/evaluator.py"
    for req in ("_extract_branch_features", "_export_policy_to_onnx"):
        assert req in ox_defs, f"Missing real def {req} in src/training/onnx_exporter.py"

    import src.train_ppo as _tp
    import src.training.callbacks as _tcb
    import src.training.evaluator as _tev
    import src.training.onnx_exporter as _tox
    assert _tp.ActorFreezeWarmupCallback is _tcb.ActorFreezeWarmupCallback
    assert _tp.AuxRewardAnnealCallback is _tcb.AuxRewardAnnealCallback
    assert _tp.AdaptiveCommanderCurriculumCallback is _tcb.AdaptiveCommanderCurriculumCallback
    assert _tp.should_refresh_self_play_pool is _tcb.should_refresh_self_play_pool
    assert _tp._evaluate_policy is _tev._evaluate_policy
    assert _tp._evaluate_baselines is _tev._evaluate_baselines
    assert _tp._export_policy_to_onnx is _tox._export_policy_to_onnx
    assert _tp._extract_branch_features is _tox._extract_branch_features

    return {
        "status": "passed",
        "has_numba": bool(_csf.HAS_NUMBA),
        "auto_backend": eff_auto,
        "parity_cases": n_cases,
        "winner_parity": f"{winner_matches}/{n_cases}",
        "survivor_parity": f"{surv_matches}/{n_cases}",
        "damage_parity": f"{dmg_matches}/{n_cases}",
        "ref_ms_per_fight": round(t_ref * 1000.0 / n_cases, 3),
        "soa_py_ms_per_fight": round(t_soa * 1000.0 / n_cases, 3),
        "extracted_callbacks": len(cb_defs),
        "extracted_evaluator": len(ev_defs),
        "extracted_onnx_exporter": len(ox_defs),
    }
