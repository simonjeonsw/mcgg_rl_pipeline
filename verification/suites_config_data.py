"""Domain 1 (`config_data`): Config, schema, safe extractor, card catalog, balance & patch invariants."""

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


@register_suite(name="extractor", domain="config_data", tier="fast_gate", parallel_safe=True)
def verify_safe_extractor(project_root: Path) -> Dict[str, Any]:
    """Verify allowlist-only scanning, binary skipping, and manual notes merging."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        (tmp_dir / "sample.json").write_text('{"a": 1}', encoding="utf-8")
        (tmp_dir / "sample.ini").write_text("[sec]\nk=v\n", encoding="utf-8")
        (tmp_dir / "sample.csv").write_text("col1,col2\n1,2\n", encoding="utf-8")
        (tmp_dir / "sample.xml").write_text("<root><item/></root>", encoding="utf-8")
        (tmp_dir / "sample.yaml").write_text("key: value\n", encoding="utf-8")
        # Protected/binary files that MUST be skipped
        (tmp_dir / "GameAssembly.dll").write_bytes(b"MZ\x90\x00\x03\x00\x00\x00")
        (tmp_dir / "archive.unity3d").write_bytes(b"UnityFS\x00\x00\x00")
        (tmp_dir / "corrupt.json").write_bytes(b"\x00\x01\x02\x03")

        _assert(not is_plain_text_file(tmp_dir / "GameAssembly.dll"), "DLL must be rejected")
        _assert(not is_plain_text_file(tmp_dir / "archive.unity3d"), "unity3d must be rejected")
        _assert(not is_plain_text_file(tmp_dir / "corrupt.json"), "NUL-byte JSON must be rejected")

        summary = scan_directory(tmp_dir)
        _assert(summary["ingested_count"] == 5, f"Expected 5 plain-text files, got {summary['ingested_count']}")
        _assert(summary["skipped_by_extension"].get(".dll") == 1, "Expected 1 skipped .dll")
        _assert(summary["skipped_by_extension"].get(".unity3d") == 1, "Expected 1 skipped .unity3d")

        notes_file = tmp_dir / "notes.json"
        notes_file.write_text(
            json.dumps(
                {
                    "feature_flags": {"use_items": True},
                    "observations": ["Observed 5 shop slots per round"],
                }
            ),
            encoding="utf-8",
        )
        notes = load_manual_notes(notes_file)
        merged = build_normalized_config(
            base_config_path=project_root / "configs" / "mcgg_config.json",
            raw_summary=summary,
            manual_notes=notes,
            notes_source=str(notes_file),
        )
        _assert(merged["feature_flags"]["use_items"] is True, "Manual note override failed")

    return {"status": "passed", "checked_extensions": 5, "binary_rejection": True}


@register_suite(name="config", domain="config_data", tier="fast_gate", parallel_safe=True)
def verify_config_and_feature_flags(project_root: Path) -> Dict[str, Any]:
    """Verify mcgg_config.json loads cleanly and supports all required feature flags & v2 rewards."""
    cfg_path = project_root / "configs" / "mcgg_config.json"
    cfg = load_config(cfg_path)
    for flag_name in (
        "use_melee_ranged_roles",
        "use_items",
        "use_cards",
        "use_synergies",
        "use_commanders",
        "use_lobby_bots",
        "use_spatial_combat",
    ):
        _assert(hasattr(cfg.feature_flags, flag_name), f"Missing feature flag: {flag_name}")

    for rew_key in (
        "star_2_upgrade_bonus",
        "star_3_upgrade_bonus",
        "star_3_high_cost_multiplier",
        "interest_earned_weight",
        "placement_rewards",
    ):
        _assert(rew_key in cfg.rewards, f"Missing v2 reward parameter: {rew_key}")

    return {
        "status": "passed",
        "schema_version": cfg.schema_version,
        "units_count": len(cfg.units),
        "synergies_count": len(cfg.synergies),
    }


@register_suite(name="v277_dec16_patch_and_full_cards_db", domain="config_data", tier="fast_gate", parallel_safe=True)
def verify_v277_dec16_patch_and_full_cards_db(project_root: Path) -> Dict[str, Any]:
    """Verify v2.7.7 Dec 16 official balance patch + full 212-card catalog & 3★ Hero Augment pool conservation."""
    from src.card_engine import apply_card_effect, get_card_catalog
    from src.combat_sim import CombatActor, _build_actors, resolve_spatial_combat_detailed
    from src.state_schema import encode_observation, get_action_layout, release_unit_to_pool

    cfg = load_config(project_root / "configs" / "mcgg_config.json")
    expected_pool = sum(int(cfg.pool_sizes_by_cost.get(u.cost, 10)) for u in cfg.units)
    _assert(expected_pool == 914, f"Expected 914 pool copies, got {expected_pool}")
    _assert(cfg.schema_version == "3.0.0", f"Schema version drift: {cfg.schema_version}")

    # 1. Full 212-card catalog invariant & canonical obs_archetype_id mapping
    raw_catalog = cfg.raw.get("card_catalog", [])
    _assert(len(raw_catalog) == 212, f"Expected exact 212 cards in card_catalog, got {len(raw_catalog)}")
    catalog = get_card_catalog(cfg)
    _assert(len(catalog) == 212, f"Expected 212 unique card IDs in card_catalog, got {len(catalog)}")
    canon_archs = set(cfg.raw.get("card_effect_archetypes", {}).keys())
    for cdef in raw_catalog:
        _assert(
            str(cdef.get("obs_archetype_id", "")) in canon_archs,
            f"Card {cdef.get('id')} has invalid obs_archetype_id={cdef.get('obs_archetype_id')}",
        )

    # 2. Gusion description & gold_on_use, Ruby scythe 1.9 / revive 0.45, Titan 4/6 nerfs
    gusion_cfg = next(c for c in cfg.raw["commander_archetypes"] if c.get("id") == "gusion")
    _assert(
        int(gusion_cfg.get("gold_on_use", 0)) == 8
        and "Gain 8 Gold when the Sigil is summoned" in str(gusion_cfg.get("description", "")),
        f"Gusion patch mismatch: {gusion_cfg}",
    )

    scythe_cfg = next(it for it in cfg.raw.get("exclusive_items", []) if it.get("id") == "item_ruby_scythe")
    _assert(
        abs(float(scythe_cfg.get("mark_proc_scale", 0.0)) - 1.9) < 1e-6
        and abs(float(scythe_cfg.get("on_cloak_revive_atk_pct", 0.0)) - 0.45) < 1e-6,
        f"Ruby Scythe patch mismatch in config: {scythe_cfg}",
    )
    _assert(
        abs(CombatActor.ruby_scythe_scale - 1.9) < 1e-6
        and abs(CombatActor.ruby_scythe_revive_atk_pct - 0.45) < 1e-6,
        f"CombatActor Ruby Scythe defaults mismatch: scale={CombatActor.ruby_scythe_scale}, rev={CombatActor.ruby_scythe_revive_atk_pct}",
    )

    titan_cfg = next(s for s in cfg.raw["synergies"] if s.get("id") == "titan")
    t4 = titan_cfg["tier_modifiers"]["4"]["mecha_carry_buff"]
    t6 = titan_cfg["tier_modifiers"]["6"]["mecha_carry_buff"]
    _assert(abs(float(t4["mecha_dmg_inc"]) - 0.25) < 1e-6, f"4-Titan mecha_dmg_inc mismatch: {t4}")
    _assert(
        abs(float(t6["mecha_dmg_inc"]) - 0.35) < 1e-6 and abs(float(t6["mecha_dmg_red"]) - 0.20) < 1e-6,
        f"6-Titan mecha_carry_buff mismatch: {t6}",
    )

    # 3. Star-aware Hero skill scaling (Karina, Aldous, Irithel='rithe') — 1-Star left untouched, v2.7.8 calibrated
    raw_by_id = {str(u["id"]): u for u in cfg.raw["units"]}
    karina_se = raw_by_id["karina"]["skill_effect"]
    aldous_se = raw_by_id["aldous"]["skill_effect"]
    irithel_se = raw_by_id["rithe"]["skill_effect"]
    _assert(
        "1" not in karina_se["scale_by_star"]
        and abs(float(karina_se["scale_by_star"]["2"]) - 3.88) < 1e-6
        and abs(float(karina_se["scale_by_star"]["3"]) - 4.39) < 1e-6,
        f"Karina scale_by_star mismatch: {karina_se}",
    )
    _assert(
        "1" not in aldous_se["scale_by_star"]
        and "1" not in aldous_se["shield_pct_by_star"]
        and str(aldous_se.get("shield_basis")) == "atk"
        and abs(float(aldous_se["scale_by_star"]["2"]) - 2.125) < 1e-6
        and abs(float(aldous_se["scale_by_star"]["3"]) - 2.75) < 1e-6
        and abs(float(aldous_se["shield_pct_by_star"]["3"]) - 1.80) < 1e-6,
        f"Aldous star scaling mismatch: {aldous_se}",
    )
    _assert(
        "1" not in irithel_se["scale_by_star"]
        and "2" not in irithel_se["scale_by_star"]
        and abs(float(irithel_se["scale_by_star"]["3"]) - 3.21) < 1e-6,
        f"Irithel (rithe) scale_by_star mismatch: {irithel_se}",
    )

    res_stars = resolve_spatial_combat_detailed(
        player_board=[
            UnitInstance("karina", star=2, row=2, col=2),
            UnitInstance("aldous", star=3, row=2, col=3),
            UnitInstance("rithe", star=3, row=0, col=3),
        ],
        opponent_board=[
            UnitInstance("grock", star=3, row=2, col=2),
            UnitInstance("uranus", star=3, row=2, col=3),
        ],
        round_num=12,
        config=cfg,
        rng=random.Random(2770),
        match_bonus_synergies={},
    )
    _assert(not res_stars["collision_detected"], "Collision detected in v2.7.7 star-aware combat test")

    # 4. Purple Dec 16 Patch Cards + Yo-yo Virtuoso: 3★ hero grant, contested pool (<9 copies) overflow, sell release & 914 conservation
    for cid in ("glacial_charge", "strings_attached", "tidal_crush", "vengeful_aegis", "yo_yo_virtuoso"):
        _assert(
            cid in catalog and str(catalog[cid].get("rarity")) == "purple",
            f"Missing or non-purple Dec 16 patch card in card_catalog: {cid} -> {catalog.get(cid)}",
        )

    env = MCGGSimEnv(config=cfg, seed=2771, obs_noise_dropout_prob=0.0)
    env.reset(seed=2771)
    assert env.state is not None
    layout = get_action_layout(cfg)
    _assert(len(encode_observation(env.state, cfg)) == 1759, "obs_n drifted from 1759")
    _assert(layout["total"] == 65, "action_n drifted from 65")

    atk0 = env.state.team_atk_bonus_pct
    hp0 = env.state.team_hp_bonus_pct
    apply_card_effect(
        entity=env.state,
        card_id="glacial_charge",
        rarity="purple",
        config=cfg,
        rng=random.Random(1),
        pool_remaining=env.state.pool_remaining,
        apply_xp_fn=lambda dx: env._apply_xp_and_level(env.state, dx),
        grant_items_fn=lambda n: env._grant_random_items(env.state, n),
        grant_crystals_fn=lambda n: env._grant_crystals(env.state, n),
        merge_fn=lambda ex: env._try_merge_units(env.state, extra_unit=ex),
    )
    fr_mod = env.state.synergy_card_modifiers.get("frostrider", {})
    _assert(
        abs(float(fr_mod.get("atk_pct", 0.0)) - 0.15) < 1e-6
        and abs(float(fr_mod.get("hp_pct", 0.0)) - 0.15) < 1e-6
        and abs(env.state.team_atk_bonus_pct - atk0) < 1e-6
        and abs(env.state.team_hp_bonus_pct - hp0) < 1e-6,
        f"Glacial Charge must apply frostrider synergy_card_modifiers (+0.15/+0.15) without team-wide leak: fr={fr_mod}",
    )

    # Force contested pool (< 9 copies left) for Angela before picking Strings Attached (Purple -> 3★ Angela)
    ang_cur = int(env.state.pool_remaining.get("angela", 0))
    if ang_cur > 4 and env.lobby is not None and env.lobby.bots:
        diff = ang_cur - 4
        env.state.pool_remaining["angela"] = 4
        for _ in range(diff):
            env.lobby.bots[0].board.append(UnitInstance("angela", star=1))
    _assert(_total_pool_copies_accounted(env) == expected_pool, "Setup contested Angela pool violated 914")

    for cid, expected_uid in (
        ("strings_attached", "angela"),
        ("tidal_crush", "grock"),
        ("vengeful_aegis", "uranus"),
    ):
        apply_card_effect(
            entity=env.state,
            card_id=cid,
            rarity="purple",
            config=cfg,
            rng=random.Random(2),
            pool_remaining=env.state.pool_remaining,
            apply_xp_fn=lambda dx: env._apply_xp_and_level(env.state, dx),
            grant_items_fn=lambda n: env._grant_random_items(env.state, n),
            grant_crystals_fn=lambda n: env._grant_crystals(env.state, n),
            merge_fn=lambda ex: env._try_merge_units(env.state, extra_unit=ex),
        )
        _assert(
            _total_pool_copies_accounted(env) == expected_pool,
            f"Pool invariant violated after applying {cid}: {_total_pool_copies_accounted(env)} != {expected_pool}",
        )
        granted = next((b for b in env.state.bench if b is not None and b.unit_id == expected_uid and b.star == 3), None)
        _assert(granted is not None, f"{cid} did not grant a 3★ {expected_uid} onto bench")
        _assert(expected_uid in env.state.hero_card_modifiers, f"{cid} did not register hero_card_modifiers[{expected_uid}]")

    # Verify contested Angela 3★ tracked overflow clones (5 cloned copies from 4 remaining in pool) & exact release on sell
    ang_slot = next(i for i, b in enumerate(env.state.bench) if b is not None and b.unit_id == "angela" and b.star == 3)
    ang_inst = env.state.bench[ang_slot]
    assert ang_inst is not None
    _assert(
        env.state.pool_remaining["angela"] == 0 and ang_inst.cloned_copies == 5 and env.state.minted_clone_copies >= 5,
        f"Contested 3★ Angela overflow tracking mismatch: pool={env.state.pool_remaining['angela']}, cloned={ang_inst.cloned_copies}, minted={env.state.minted_clone_copies}",
    )
    env.state.card_phase_active = False
    env.step(layout["sell_offset"] + ang_slot)
    _assert(
        _total_pool_copies_accounted(env) == expected_pool and env.state.pool_remaining["angela"] == 4,
        f"Selling contested 3★ Angela failed pool conservation: total={_total_pool_copies_accounted(env)}, angela_pool={env.state.pool_remaining['angela']}",
    )

    _assert(abs(env.state.hero_card_modifiers["angela"].get("atk_pct_2star", 0.0) - 0.30) < 1e-6, "Angela modifier mismatch")
    _assert(abs(env.state.hero_card_modifiers["grock"].get("shield_pct_3star", 0.0) - 0.10) < 1e-6, "Grock modifier mismatch")
    _assert(abs(env.state.hero_card_modifiers["uranus"].get("hp_pct_3star", 0.0) - 0.10) < 1e-6, "Uranus modifier mismatch")

    # Verify _build_actors & resolve_spatial_combat_detailed apply hero_card_modifiers at exact star thresholds
    mech_base: set = set()
    mech_mod: set = set()
    test_board = [
        UnitInstance("angela", star=2, row=0, col=1),
        UnitInstance("grock", star=3, row=2, col=2),
        UnitInstance("uranus", star=3, row=2, col=4),
    ]
    a_base, _ = _build_actors(test_board, 0, cfg, {}, 0.0, 0.0, 0.0, 0, mech_base)
    a_mod, _ = _build_actors(
        test_board, 0, cfg, {}, 0.0, 0.0, 0.0, 0, mech_mod,
        team_hero_card_mods=env.state.hero_card_modifiers,
    )
    _assert(a_mod[0].atk > a_base[0].atk * 1.15, f"2★ Angela atk_pct_2star not applied: {a_mod[0].atk} vs {a_base[0].atk}")
    _assert(a_mod[1].shield_hp > a_base[1].shield_hp, f"3★ Grock shield_pct_3star not applied: {a_mod[1].shield_hp} vs {a_base[1].shield_hp}")
    _assert(a_mod[2].max_hp > a_base[2].max_hp * 1.05, f"3★ Uranus hp_pct_3star not applied: {a_mod[2].max_hp} vs {a_base[2].max_hp}")
    _assert(
        {"card_hero_mod_angela", "card_hero_mod_grock", "card_hero_mod_uranus"}.issubset(mech_mod),
        f"Missing card_hero_mod mechanics markers: {mech_mod}",
    )

    res_mod = resolve_spatial_combat_detailed(
        player_board=test_board,
        opponent_board=[UnitInstance("grock", star=2, row=2, col=3)],
        round_num=10,
        config=cfg,
        rng=random.Random(2772),
        match_bonus_synergies={},
        player_hero_card_mods=env.state.hero_card_modifiers,
    )
    _assert("card_hero_mod_angela" in res_mod["mechanics_triggered"], "hero_card_modifiers not wired in resolve_spatial_combat_detailed")

    return {
        "status": "passed",
        "card_catalog_size": len(raw_catalog),
        "ruby_scythe_1_9_and_revive_0_45_verified": True,
        "titan_4_and_6_nerfs_verified": True,
        "star_aware_karina_aldous_irithel_1star_untouched_verified": True,
        "purple_3star_augments_contested_overflow_and_sell_pool_914_verified": True,
    }


@register_suite(name="v278_hotfix_invariants", domain="config_data", tier="fast_gate", parallel_safe=True)
def verify_v278_hotfix_invariants(project_root: Path) -> Dict[str, Any]:
    """Verify v2.7.8 hotfixes: resumed cosine LR remapping, ATK-scaled Aldous shield, & cleaned 212-card catalog."""
    import re as _re_v278
    import tempfile as _tf_v278

    from src.card_engine import apply_card_effect, get_card_catalog, roll_card_offers
    from src.combat_sim import _build_actors
    from src.state_schema import encode_observation, get_action_layout, release_unit_to_pool
    from src.rl_utils import _build_lr_schedule, _check_self_play_quality_gate

    cfg = load_config(project_root / "configs" / "mcgg_config.json")
    expected_pool = sum(int(cfg.pool_sizes_by_cost.get(u.cost, 10)) for u in cfg.units)
    _assert(expected_pool == 914, f"Expected 914 pool copies, got {expected_pool}")

    # 1. Resumed cosine LR schedule remapping + Self-Play quality gate fallback metrics lookup
    start_steps = 1_505_284
    stage_steps = 450_000
    freeze_steps = 50_000
    base_lr = 3e-5
    rsf = start_steps / float(start_steps + stage_steps)
    ff = freeze_steps / float(stage_steps)
    lr_fn = _build_lr_schedule(base_lr, "cosine", freeze_frac=ff, resume_start_frac=rsf)

    lr_at_start = lr_fn(1.0 - rsf)
    done_mid_freeze = (start_steps + 25_000) / float(start_steps + stage_steps)
    lr_mid_freeze = lr_fn(1.0 - done_mid_freeze)
    done_end_freeze = (start_steps + freeze_steps) / float(start_steps + stage_steps)
    lr_end_freeze = lr_fn(1.0 - done_end_freeze)
    done_mid_decay = rsf + (1.0 - rsf) * (ff + 0.5 * (1.0 - ff))
    lr_mid_decay = lr_fn(1.0 - done_mid_decay)
    lr_at_end = lr_fn(0.0)

    _assert(abs(lr_at_start - base_lr) < 1e-12, f"Resume cosine LR decayed at start: {lr_at_start} != {base_lr}")
    _assert(abs(lr_mid_freeze - base_lr) < 1e-12, f"Resume cosine LR decayed during freeze: {lr_mid_freeze} != {base_lr}")
    _assert(abs(lr_end_freeze - base_lr) < 1e-12, f"Resume cosine LR decayed at freeze end: {lr_end_freeze} != {base_lr}")
    _assert(abs(lr_mid_decay - 0.55 * base_lr) < 1e-10, f"Resume cosine LR midpoint mismatch: {lr_mid_decay} != {0.55 * base_lr}")
    _assert(abs(lr_at_end - 0.1 * base_lr) < 1e-12, f"Resume cosine LR end mismatch: {lr_at_end} != {0.1 * base_lr}")

    with _tf_v278.TemporaryDirectory() as tmpd:
        empty_ckpt = Path(tmpd) / "clean_ckpts"
        prior_dir = Path(tmpd) / "prior_seed"
        empty_ckpt.mkdir(parents=True, exist_ok=True)
        prior_dir.mkdir(parents=True, exist_ok=True)
        fb_file = prior_dir / "train_metrics.json"
        fb_file.write_text(json.dumps({"best_eval_avg_placement": 2.34}), encoding="utf-8")
        sp_m, sp_r, sp_info = _check_self_play_quality_gate(
            ckpt_dir=empty_ckpt,
            self_play_model=str(prior_dir / "best.onnx"),
            self_play_ratio=0.5,
            min_avg_place=4.8,
            verbose=False,
            fallback_metrics_paths=[fb_file],
        )
        _assert(
            sp_m is not None and abs(sp_r - 0.5) < 1e-6 and sp_info["observed_best_avg_placement"] == 2.34,
            f"Self-play quality gate fallback failed: {sp_info}",
        )

    # 2. Aldous 3★ ATK-scaled shield sanity (< 25% max_hp, ~500..750) & Karina/Irithel calibrated bounds
    ald_acts, _ = _build_actors([UnitInstance("aldous", star=3, row=2, col=3)], 0, cfg, {}, 0.0, 0.0, 0.0, 0, set())
    ald3 = ald_acts[0]
    ald_sh_basis = str(ald3.skill_effect.get("shield_basis", "max_hp"))
    ald_sh_3 = (ald3.atk if ald_sh_basis == "atk" else ald3.max_hp) * float(ald3.skill_effect["shield_pct_by_star"]["3"])
    _assert(
        ald_sh_basis == "atk" and 450.0 <= ald_sh_3 <= 850.0 and ald_sh_3 < 0.25 * ald3.max_hp,
        f"Aldous 3★ shield sanity failed: basis={ald_sh_basis}, shield={ald_sh_3:.1f}, max_hp={ald3.max_hp:.1f}",
    )

    # 3. Card catalog semantic guards: 212 total, clean enabled slugs, commander/min_round gating, synergy scoping, no inverted/degraded cards
    raw_catalog = cfg.raw.get("card_catalog", [])
    _assert(len(raw_catalog) == 212, f"Expected 212 cards, got {len(raw_catalog)}")
    canon_archs = set(cfg.raw.get("card_effect_archetypes", {}).keys())
    catalog = get_card_catalog(cfg)
    enabled_cards = [c for c in raw_catalog if bool(c.get("sim_enabled", True))]
    _assert(len(enabled_cards) >= 100, f"Too few sim_enabled cards: {len(enabled_cards)}")

    pers_keys = (
        "gold_per_round_bonus", "temp_gold_per_round", "random_gold_choices", "max_interest_bonus",
        "free_rerolls_per_round", "reroll_cost_discount", "instant_free_rerolls", "extra_capacity",
        "team_atk_bonus_pct", "team_hp_bonus_pct", "team_aspd_bonus_pct", "team_lifesteal_bonus_pct",
        "team_shield_bonus_pct", "free_items", "free_crystals", "grant_specific_crystal_synergy",
        "free_heroes_count", "mirror_clone_count", "grant_specific_unit_id",
        "synergy_modifier", "hero_modifier", "commander_heal", "commander_shield_gain",
    )
    for c in raw_catalog:
        _assert(str(c.get("obs_archetype_id", "")) in canon_archs, f"Invalid obs_archetype_id on {c.get('id')}")
    for c in enabled_cards:
        cid = str(c.get("id", ""))
        _assert(
            not _re_v278.match(r"^[0-9]", cid) and not cid.endswith("_power_2"),
            f"OCR/duplicate garbage slug enabled in sim: {cid}",
        )
        if c.get("rarity") == "orange" and not any(c.get(k) for k in pers_keys):
            _assert(
                (c.get("gold_gain") is None or int(c["gold_gain"]) > 6)
                and (c.get("exp_gain") is None or int(c["exp_gain"]) > 8),
                f"Degraded Orange card enabled in sim: {c}",
            )

    _assert(
        float(catalog["forbidden_power"].get("team_hp_bonus_pct", 0.0)) < 0.0,
        f"forbidden_power inverted HP buff detected: {catalog['forbidden_power']}",
    )
    _assert(
        not catalog["fast_promotion"].get("sim_enabled", True) and "exp_gain" not in catalog["fast_promotion"],
        f"fast_promotion must not grant false exp_gain: {catalog['fast_promotion']}",
    )
    _assert(
        "free_crystals" not in catalog["constellation"],
        f"constellation must not falsely grant free_crystals: {catalog['constellation']}",
    )

    # Commander-exclusive gating & Round 2 min_round gating in roll_card_offers
    rng_g = random.Random(2780)
    for _ in range(200):
        offers_o = roll_card_offers(cfg, rarity="orange", rng=rng_g, count=2, commander_id="layla", round_num=14)
        for oid in offers_o:
            cdef = catalog[oid]
            _assert(bool(cdef.get("sim_enabled", True)), f"Disabled card offered: {oid}")
            excl_c = str(cdef.get("exclusive_commander_id", "") or "")
            _assert(not excl_c or excl_c == "layla", f"Commander-exclusive leak for layla: {oid} -> {excl_c}")
        offers_r2 = roll_card_offers(cfg, rarity="purple", rng=rng_g, count=2, commander_id="layla", round_num=2)
        for oid in offers_r2:
            _assert(int(catalog[oid].get("min_round", 1)) <= 2, f"min_round violated on Round 2: {oid}")

    # Synergy-scoped glacial_charge ONLY buffs frostrider units (non-frostrider unaffected)
    fr_uid = next(u.id for u in cfg.units if "frostrider" in u.synergies)
    non_fr_uid = next(u.id for u in cfg.units if "frostrider" not in u.synergies)
    syn_mods = {"frostrider": {"atk_pct": 0.15, "hp_pct": 0.15}}
    b_pair = [UnitInstance(fr_uid, star=2, row=2, col=2), UnitInstance(non_fr_uid, star=2, row=2, col=4)]
    acts_plain, _ = _build_actors(b_pair, 0, cfg, {}, 0.0, 0.0, 0.0, 0, set())
    acts_syn, _ = _build_actors(b_pair, 0, cfg, {}, 0.0, 0.0, 0.0, 0, set(), team_synergy_card_mods=syn_mods)
    _assert(
        acts_syn[0].atk > acts_plain[0].atk * 1.10 and acts_syn[0].max_hp > acts_plain[0].max_hp * 1.10,
        f"glacial_charge failed to buff frostrider unit {fr_uid}",
    )
    _assert(
        abs(acts_syn[1].atk - acts_plain[1].atk) < 1e-6 and abs(acts_syn[1].max_hp - acts_plain[1].max_hp) < 1e-6,
        f"glacial_charge leaked buff onto non-frostrider unit {non_fr_uid}: {acts_syn[1].atk} vs {acts_plain[1].atk}",
    )

    # Full-bench 2★ Hero Augment completes immediate 3★ merge while conserving 914 shared pool
    m_env = MCGGSimEnv(config=cfg, seed=2781, obs_noise_dropout_prob=0.0)
    m_env.reset(seed=2781)
    assert m_env.state is not None
    # Give player two 2★ Angela copies (1 on board, 1 on bench) + fill remaining 7 bench slots, conserving 914 pool
    filler_id = next(u.id for u in cfg.units if u.shop_rollable and u.id != "angela")
    # Clear existing board & bench back to pool cleanly
    for u in list(m_env.state.board):
        release_unit_to_pool(u, m_env.state, m_env.state.pool_remaining, cfg)
    m_env.state.board = []
    for i, b in enumerate(m_env.state.bench):
        if b is not None:
            release_unit_to_pool(b, m_env.state, m_env.state.pool_remaining, cfg)
            m_env.state.bench[i] = None
    _assert(_total_pool_copies_accounted(m_env) == expected_pool, "Pool mismatch after clear")
    # Deduct 6 Angela copies (two 2★) and 7 filler copies from pool
    m_env.state.pool_remaining["angela"] -= 6
    m_env.state.board = [UnitInstance("angela", star=2, row=0, col=0)]
    m_env.state.bench[0] = UnitInstance("angela", star=2)
    for bi in range(1, 8):
        m_env.state.pool_remaining[filler_id] -= 1
        m_env.state.bench[bi] = UnitInstance(filler_id, star=1)
    _assert(_total_pool_copies_accounted(m_env) == expected_pool, "Pool mismatch before full-bench 2★ augment merge")
    apply_card_effect(
        entity=m_env.state,
        card_id="strings_attached_blue",
        rarity="blue",
        config=cfg,
        rng=random.Random(3),
        pool_remaining=m_env.state.pool_remaining,
        apply_xp_fn=lambda dx: m_env._apply_xp_and_level(m_env.state, dx),
        grant_items_fn=lambda n: m_env._grant_random_items(m_env.state, n),
        grant_crystals_fn=lambda n: m_env._grant_crystals(m_env.state, n),
        merge_fn=lambda ex: m_env._try_merge_units(m_env.state, extra_unit=ex),
    )
    _assert(
        any(u.unit_id == "angela" and u.star == 3 for u in m_env.state.board),
        f"Full-bench 2★ augment failed to trigger immediate 3★ merge: board={m_env.state.board}",
    )
    _assert(
        _total_pool_copies_accounted(m_env) == expected_pool,
        f"Pool invariant violated after full-bench 2★->3★ merge: {_total_pool_copies_accounted(m_env)}",
    )
    _assert(len(encode_observation(m_env.state, cfg)) == 1759 and get_action_layout(cfg)["total"] == 65, "Frozen dims drifted")

    return {
        "status": "passed",
        "resumed_cosine_lr_and_sp_gate_fallback_verified": True,
        "aldous_3star_atk_shield": round(ald_sh_3, 1),
        "sim_enabled_cards": len(enabled_cards),
        "commander_round_gating_and_synergy_scope_verified": True,
        "full_bench_2star_to_3star_augment_merge_pool_914_verified": True,
    }


@register_suite(name="v279_card_and_teacher_calibration", domain="config_data", tier="fast_gate", parallel_safe=True)
def verify_v279_card_and_teacher_calibration(project_root: Path) -> Dict[str, Any]:
    """Verify v2.7.9 card calibration, specific synergy crystals, finite payday, commander-exclusive transformation, combat safety clamps, and BC teacher card scoring."""
    from src.card_engine import (
        apply_card_effect,
        get_card_catalog,
        on_card_round_start,
        roll_card_offers,
        score_card_offer,
    )
    from src.combat_sim import _build_actors
    from src.state_schema import encode_observation, get_action_layout

    cfg = load_config(project_root / "configs" / "mcgg_config.json")
    expected_pool = sum(int(cfg.pool_sizes_by_cost.get(u.cost, 10)) for u in cfg.units)
    _assert(expected_pool == 914, f"Expected 914 pool copies, got {expected_pool}")
    catalog = get_card_catalog(cfg)
    raw_catalog = cfg.raw.get("card_catalog", [])
    _assert(len(raw_catalog) == 212, f"Expected 212 catalog cards, got {len(raw_catalog)}")

    # 1. Commander Shield cards (`victorys_blessing` has 0 crystals; shield_gain increments commander_shield)
    vb = catalog["victorys_blessing"]
    _assert(
        int(vb.get("commander_shield_gain", 0)) == 8 and int(vb.get("free_crystals", 0)) == 0,
        f"victorys_blessing misconfigured: {vb}",
    )
    env = MCGGSimEnv(config=cfg, seed=2790, obs_noise_dropout_prob=0.0)
    env.reset(seed=2790)
    assert env.state is not None
    env.state.commander_shield = 0
    env.state.crystal_bag = 0
    for cid, exp_sh in [("victorys_blessing", 8), ("rock_solid", 20), ("shield_of_fortune", 30), ("death_oracle", 35)]:
        prev_sh = env.state.commander_shield
        prev_cr = env.state.crystal_bag
        apply_card_effect(
            entity=env.state,
            card_id=cid,
            rarity=str(catalog[cid]["rarity"]),
            config=cfg,
            rng=random.Random(1),
            pool_remaining=env.state.pool_remaining,
            apply_xp_fn=lambda dx: env._apply_xp_and_level(env.state, dx),
            grant_items_fn=lambda n: env._grant_random_items(env.state, n),
            grant_crystals_fn=lambda n: env._grant_crystals(env.state, n),
            merge_fn=lambda ex: env._try_merge_units(env.state, extra_unit=ex),
        )
        _assert(
            env.state.commander_shield == prev_sh + exp_sh,
            f"{cid} failed to increment commander_shield by {exp_sh}: {prev_sh} -> {env.state.commander_shield}",
        )
        if cid == "victorys_blessing":
            _assert(env.state.crystal_bag == prev_cr, f"victorys_blessing falsely granted crystals: {env.state.crystal_bag}")

    # 2. Finite-duration Payday & Payday III payouts (exactly 2 rounds, then stop; 0 permanent gold_per_round_bonus)
    for pid, inst_g, per_r in [("payday", 7, 7), ("payday_iii", 12, 12)]:
        pdef = catalog[pid]
        _assert(
            int(pdef.get("gold_per_round_bonus", 0)) == 0
            and int(pdef.get("temp_gold_per_round", 0)) == per_r
            and int(pdef.get("temp_gold_rounds", 0)) == 2,
            f"{pid} must use finite 2-round temp_gold: {pdef}",
        )
        pe = MCGGSimEnv(config=cfg, seed=2791, obs_noise_dropout_prob=0.0)
        pe.reset(seed=2791)
        assert pe.state is not None
        pe.state.gold = 10
        pe.state.gold_per_round_bonus = 0
        pe.state.temp_gold_per_round = 0
        pe.state.temp_gold_rounds_left = 0
        apply_card_effect(
            entity=pe.state,
            card_id=pid,
            rarity=str(pdef["rarity"]),
            config=cfg,
            rng=random.Random(2),
            pool_remaining=pe.state.pool_remaining,
            apply_xp_fn=lambda dx: pe._apply_xp_and_level(pe.state, dx),
            grant_items_fn=lambda n: pe._grant_random_items(pe.state, n),
            grant_crystals_fn=lambda n: pe._grant_crystals(pe.state, n),
            merge_fn=lambda ex: pe._try_merge_units(pe.state, extra_unit=ex),
        )
        _assert(pe.state.gold == 10 + inst_g and pe.state.gold_per_round_bonus == 0, f"{pid} instant gold mismatch: {pe.state.gold}")
        on_card_round_start(pe.state)
        _assert(pe.state.gold == 10 + inst_g + per_r and pe.state.temp_gold_rounds_left == 1, f"{pid} round+1 mismatch: {pe.state.gold}")
        on_card_round_start(pe.state)
        _assert(pe.state.gold == 10 + inst_g + 2 * per_r and pe.state.temp_gold_rounds_left == 0, f"{pid} round+2 mismatch: {pe.state.gold}")
        on_card_round_start(pe.state)
        _assert(pe.state.gold == 10 + inst_g + 2 * per_r, f"{pid} leaked gold on round+3: {pe.state.gold}")

    # 3. All 28 Badge/Blessing cards use grant_specific_crystal_synergy with valid synergy IDs; 14 Orange Blessings have free_items >= 1
    badges = [c for c in raw_catalog if str(c["id"]).endswith("_badge")]
    blessings = [c for c in raw_catalog if str(c["id"]).endswith("_blessing") and str(c["id"]) != "victorys_blessing"]
    _assert(len(badges) == 14 and len(blessings) == 14, f"Expected 14 badges & 14 blessings, got {len(badges)}/{len(blessings)}")
    for c in badges + blessings:
        sid = str(c.get("grant_specific_crystal_synergy", ""))
        _assert(sid in cfg.synergy_by_id, f"Invalid grant_specific_crystal_synergy on {c['id']}: {sid}")
        _assert(int(c.get("free_crystals", 0)) == 0, f"Badge/Blessing must not grant generic free_crystals: {c}")
    for c in blessings:
        _assert(int(c.get("free_items", 0)) >= 1, f"Orange Blessing missing free_items>=1: {c}")

    # Verify applying a named Blessing attaches that exact synergy onto an eligible board unit
    non_def_uid = next(u.id for u in cfg.units if "defender" not in u.synergies)
    cr_env = MCGGSimEnv(config=cfg, seed=2792, obs_noise_dropout_prob=0.0)
    cr_env.reset(seed=2792)
    assert cr_env.state is not None
    cr_env.state.board = [UnitInstance(non_def_uid, star=2, row=0, col=0)]
    cr_env.state.crystal_bag = 0
    apply_card_effect(
        entity=cr_env.state,
        card_id="defenders_blessing",
        rarity="orange",
        config=cfg,
        rng=random.Random(3),
        pool_remaining=cr_env.state.pool_remaining,
        apply_xp_fn=lambda dx: cr_env._apply_xp_and_level(cr_env.state, dx),
        grant_items_fn=lambda n: cr_env._grant_random_items(cr_env.state, n),
        grant_crystals_fn=lambda n: cr_env._grant_crystals(cr_env.state, n),
        merge_fn=lambda ex: cr_env._try_merge_units(cr_env.state, extra_unit=ex),
    )
    _assert("defender" in cr_env.state.board[0].bonus_synergies, f"defenders_blessing failed to attach defender crystal: {cr_env.state.board[0]}")
    _assert(len(encode_observation(cr_env.state, cfg)) == 1759 and get_action_layout(cfg)["total"] == 65, "Frozen dims drifted after named crystal")

    # 4. Calibrated card progressions + symmetric 21/21 commander exclusive coverage + dual-variant transformation
    rf1 = float(catalog["rising_fury_i"]["team_atk_bonus_pct"])
    rf2 = float(catalog["rising_fury_ii"]["team_atk_bonus_pct"])
    rf3 = float(catalog["rising_fury_iii"]["team_atk_bonus_pct"])
    _assert(abs(rf1 - 0.08) < 1e-6 and abs(rf2 - 0.13) < 1e-6 and abs(rf3 - 0.22) < 1e-6 and rf1 < rf2 < rf3, f"Rising Fury mismatch: {rf1}/{rf2}/{rf3}")
    _assert(int(catalog["jump_the_gun"]["exp_gain"]) == 8 and int(catalog["jump_the_gun_plus"]["exp_gain"]) == 11, "Jump the Gun EXP mismatch")
    _assert(catalog["exclusive_fan"].get("synergy_modifier", {}).get("synergy_id") == "starbelle", f"exclusive_fan scope mismatch: {catalog['exclusive_fan']}")
    _assert(catalog["uncertain_fortune"].get("random_gold_choices") == [7, 15], f"uncertain_fortune choices mismatch: {catalog['uncertain_fortune']}")

    # Verify uncertain_fortune rolls both 7 and 15 across seeds
    uf_outcomes = set()
    for s_i in range(30):
        ue = MCGGSimEnv(config=cfg, seed=2800 + s_i, obs_noise_dropout_prob=0.0)
        ue.reset(seed=2800 + s_i)
        assert ue.state is not None
        ue.state.gold = 0
        apply_card_effect(
            entity=ue.state,
            card_id="uncertain_fortune",
            rarity="blue",
            config=cfg,
            rng=random.Random(s_i),
            pool_remaining=ue.state.pool_remaining,
            apply_xp_fn=lambda dx: ue._apply_xp_and_level(ue.state, dx),
            grant_items_fn=lambda n: ue._grant_random_items(ue.state, n),
            grant_crystals_fn=lambda n: ue._grant_crystals(ue.state, n),
            merge_fn=lambda ex: ue._try_merge_units(ue.state, extra_unit=ex),
        )
        uf_outcomes.add(ue.state.gold)
    _assert(uf_outcomes == {7, 15}, f"uncertain_fortune unexpected outcomes: {uf_outcomes}")

    roster_cmds = {str(c["id"]) for c in cfg.raw.get("commander_archetypes", [])}
    excl_enabled = [c for c in raw_catalog if c.get("sim_enabled", True) and c.get("exclusive_commander_id")]
    excl_cmd_set = {str(c["exclusive_commander_id"]) for c in excl_enabled}
    _assert(
        len(roster_cmds) == 37 and excl_cmd_set.issubset(roster_cmds) and len(excl_enabled) >= 31,
        f"Commander exclusive symmetry mismatch: roster={len(roster_cmds)}, enabled={len(excl_enabled)}",
    )

    # Dual-variant transformation check: Lunox/Alice/Ruby NEVER roll their *_shared version & CAN roll their Exclusive version,
    # whereas another commander (Layla) NEVER rolls Lunox/Alice/Ruby Exclusive & CAN roll their *_shared versions.
    rng_t = random.Random(2795)
    for target_cid, excl_id, shared_id in [
        ("lunox", "lunoxs_power", "lunoxs_power_shared"),
        ("alice", "alices_power", "alices_power_shared"),
        ("ruby", "rubys_power", "rubys_power_shared"),
    ]:
        seen_self = set()
        seen_other = set()
        for _ in range(400):
            seen_self.update(roll_card_offers(cfg, rarity="orange", rng=rng_t, count=2, commander_id=target_cid, round_num=14))
            seen_other.update(roll_card_offers(cfg, rarity="orange", rng=rng_t, count=2, commander_id="layla", round_num=14))
        _assert(excl_id in seen_self and shared_id not in seen_self, f"{target_cid} exclusive transform failed: self saw excl={excl_id in seen_self}, shared={shared_id in seen_self}")
        _assert(shared_id in seen_other and excl_id not in seen_other, f"layla shared roll failed for {target_cid}: other saw shared={shared_id in seen_other}, excl={excl_id in seen_other}")

    # 5. Config-driven score_card_offer prefers on-synergy synergy_modifier & values 3★ Hero Augments / Mirror Devices above weak fillers
    fr_uid = next(u.id for u in cfg.units if "frostrider" in u.synergies)
    sc_state = GameState(
        round_num=10,
        hp=70,
        gold=20,
        level=6,
        xp=0,
        shop=[],
        bench=[None] * 8,
        board=[UnitInstance(fr_uid, star=2, row=0, col=0), UnitInstance(fr_uid, star=1, row=0, col=1)],
        pool_remaining=dict(env.state.pool_remaining),
    )
    sc_on_syn = score_card_offer("glacial_charge", sc_state, cfg)
    sc_off_syn = score_card_offer("exclusive_fan", sc_state, cfg)
    sc_aug3 = score_card_offer("strings_attached", sc_state, cfg)
    sc_mirror = score_card_offer("paquitos_power", sc_state, cfg)
    sc_weak = score_card_offer("victorys_blessing", sc_state, cfg)
    _assert(sc_on_syn > sc_off_syn + 10.0 and sc_off_syn < 0.0, f"score_card_offer failed synergy match: on={sc_on_syn}, off={sc_off_syn}")
    _assert(sc_aug3 > sc_weak and sc_mirror > sc_weak, f"score_card_offer failed high-value ranking: aug3={sc_aug3}, mirror={sc_mirror}, weak={sc_weak}")

    # 6. Combat safety clamp (>= 0.25x base HP/ATK/ASPD under extreme negative modifiers)
    base_acts, _ = _build_actors([UnitInstance(fr_uid, star=2, row=2, col=3)], 0, cfg, {}, 0.0, 0.0, 0.0, 0, set())
    clamped_acts, _ = _build_actors(
        [UnitInstance(fr_uid, star=2, row=2, col=3)],
        0,
        cfg,
        {},
        -0.95,
        -0.95,
        -0.95,
        0,
        set(),
    )
    _assert(
        clamped_acts[0].max_hp >= base_acts[0].max_hp * 0.249
        and clamped_acts[0].atk >= base_acts[0].atk * 0.249
        and clamped_acts[0].aspd >= base_acts[0].aspd * 0.249,
        f"Combat safety clamp failed: base=({base_acts[0].max_hp},{base_acts[0].atk},{base_acts[0].aspd}) vs clamped=({clamped_acts[0].max_hp},{clamped_acts[0].atk},{clamped_acts[0].aspd})",
    )
    _assert(_total_pool_copies_accounted(env) == expected_pool, f"Pool conservation drifted: {_total_pool_copies_accounted(env)}")

    return {
        "status": "passed",
        "commander_shield_and_victorys_blessing_verified": True,
        "finite_2round_payday_verified": True,
        "badge_blessing_28_specific_crystals_verified": True,
        "symmetric_21_commander_exclusives_and_dual_transform_verified": True,
        "score_card_offer_and_combat_clamp_verified": True,
        "sample_scores": {
            "on_syn_glacial_charge": sc_on_syn,
            "off_syn_exclusive_fan": sc_off_syn,
            "3star_augment_strings_attached": sc_aug3,
            "weak_victorys_blessing": sc_weak,
        },
    }


@register_suite(name="v281_golden_freeze", domain="config_data", tier="fast_gate", parallel_safe=True)
def verify_v281_golden_freeze(project_root: Path) -> Dict[str, Any]:
    """Verify v2.8.1 v3.0-READY Pre-Training Golden Freeze invariants (Tasks 1-6)."""
    import copy
    from src.card_engine import apply_card_effect, score_card_offer
    from src.combat_sim import _build_actors, resolve_spatial_combat_detailed
    from src.commander_engine import build_commander_combat_cfg
    from src.state_schema import (
        GameState,
        UnitInstance,
        can_use_commander_skill,
        resolve_obs_schema_for_onnx,
    )
    from src.train_ppo import build_arg_parser

    cfg = load_config(project_root / "configs" / "mcgg_config.json")
    raw_u = {str(u["id"]): u for u in cfg.raw["units"]}
    cmd_map = {str(c["id"]): c for c in cfg.raw["commander_archetypes"]}

    # 1. Yu Zhong round-14 (III-3) parity & live card upgrade trigger
    yz = cmd_map["yu_zhong"]
    _assert(yz.get("upgrade_rounds") == [2, 7, 14] and bool(yz.get("upgrade_all_card_rounds", False)), f"yu_zhong upgrade_rounds mismatch: {yz}")
    yz_env = MCGGSimEnv(config=cfg, seed=2810)
    yz_env.reset(seed=2810, options={"commander_id": "yu_zhong"})
    assert yz_env.state is not None
    yz_env._card_round_rarities[14] = "blue"
    yz_env.state.round_num = 14
    yz_env._trigger_round_start_events(yz_env.state)
    _assert(yz_env.state.card_phase_active and yz_env.state.current_card_rarity == "purple", f"yu_zhong failed Round 14 blue->purple upgrade: {yz_env.state.current_card_rarity}")

    # 2. Zero stale keys in skill_effect + karina aoe_dmg + elza physical + masha 0.65/0.05 + thamuz skill_name
    _assert("shield_pct" not in raw_u["ling"]["skill_effect"], f"ling stale shield_pct: {raw_u['ling']['skill_effect']}")
    for uid_a in ("juvia", "bruno", "rithe"):
        _assert("aspd_boost" not in raw_u[uid_a]["skill_effect"], f"{uid_a} stale aspd_boost: {raw_u[uid_a]['skill_effect']}")
    for uid_h in ("masha", "natsu"):
        _assert("heal_pct" not in raw_u[uid_h]["skill_effect"], f"{uid_h} stale heal_pct: {raw_u[uid_h]['skill_effect']}")
    _assert(
        abs(float(raw_u["masha"]["skill_effect"]["self_aspd_boost"]) - 0.65) < 1e-6
        and abs(float(raw_u["masha"]["skill_effect"]["self_lifesteal_boost"]) - 0.05) < 1e-6,
        f"masha buff mismatch: {raw_u['masha']['skill_effect']}",
    )
    _assert(
        raw_u["karina"]["skill_effect"]["kind"] == "aoe_dmg" and int(raw_u["karina"]["skill_effect"].get("max_targets", 0)) == 3,
        f"karina aoe_dmg mismatch: {raw_u['karina']['skill_effect']}",
    )
    _assert(
        raw_u["elza"]["skill_effect"]["damage_type"] == "physical"
        and raw_u["elza"]["skill_effect"]["scaling_stat"] == "physical_atk",
        f"elza damage_type mismatch: {raw_u['elza']['skill_effect']}",
    )
    _assert(raw_u["thamuz"].get("skill_name") == "Cauterant Inferno", f"thamuz skill_name dirty: {raw_u['thamuz'].get('skill_name')!r}")

    # 3. Item Physical/Magic split: item_mana_cast (Magic only) & item_lifesteal_crit (Physical only)
    sample_uid = "juvia"
    base_a, _ = _build_actors([UnitInstance(sample_uid, star=2, row=0, col=3)], 0, cfg, {}, 0.0, 0.0, 0.0, 0, set())
    mc_a, _ = _build_actors([UnitInstance(sample_uid, star=2, row=0, col=3, items=["item_mana_cast"])], 0, cfg, {}, 0.0, 0.0, 0.0, 0, set())
    lc_a, _ = _build_actors([UnitInstance(sample_uid, star=2, row=0, col=3, items=["item_lifesteal_crit"])], 0, cfg, {}, 0.0, 0.0, 0.0, 0, set())
    _assert(
        abs(mc_a[0].physical_atk - base_a[0].physical_atk) < 1e-5 and mc_a[0].magic_atk > base_a[0].magic_atk * 1.10,
        f"item_mana_cast must boost magic_atk only: base=({base_a[0].physical_atk},{base_a[0].magic_atk}) vs mc=({mc_a[0].physical_atk},{mc_a[0].magic_atk})",
    )
    _assert(
        abs(lc_a[0].magic_atk - base_a[0].magic_atk) < 1e-5 and lc_a[0].physical_atk > base_a[0].physical_atk * 1.10,
        f"item_lifesteal_crit must boost physical_atk only: base=({base_a[0].physical_atk},{base_a[0].magic_atk}) vs lc=({lc_a[0].physical_atk},{lc_a[0].magic_atk})",
    )

    # 4. reinforcement_plus grants 2★ 4-cost unit preserving exact 914 shared pool
    rp_env = MCGGSimEnv(config=cfg, seed=2811)
    rp_env.reset(seed=2811)
    assert rp_env.state is not None
    expected_pool = sum(int(cfg.pool_sizes_by_cost.get(u.cost, 10)) for u in cfg.units)
    apply_card_effect(
        entity=rp_env.state,
        card_id="reinforcement_plus",
        rarity="purple",
        config=cfg,
        rng=random.Random(2811),
        pool_remaining=rp_env.state.pool_remaining,
        apply_xp_fn=lambda dx: rp_env._apply_xp_and_level(rp_env.state, dx),
        grant_items_fn=lambda n: rp_env._grant_random_items(rp_env.state, n),
        grant_crystals_fn=lambda n: rp_env._grant_crystals(rp_env.state, n),
        merge_fn=lambda ex: rp_env._try_merge_units(rp_env.state, extra_unit=ex),
    )
    has_4g_2s = any(
        u is not None and u.star >= 2 and cfg.unit_by_id[u.unit_id].cost == 4
        for u in (list(rp_env.state.board) + list(rp_env.state.bench))
    )
    _assert(has_4g_2s, "reinforcement_plus failed to grant a 2★ 4-cost hero")
    _assert(_total_pool_copies_accounted(rp_env) == expected_pool, f"reinforcement_plus broke 914 pool: {_total_pool_copies_accounted(rp_env)}")

    # 5. glittering_jewels_i does not dominate Purple reroll cards & purest_power_ii monotonicity
    st_c = GameState(round_num=8, hp=80, gold=20, level=6, xp=35, shop=[], bench=[None] * 8, board=[UnitInstance("wendy", star=2)], pool_remaining={u.id: 10 for u in cfg.units})
    sc_gj = score_card_offer("glittering_jewels_i", st_c, cfg)
    sc_cr2 = score_card_offer("customize_recruitment_ii", st_c, cfg)
    sc_pc1 = score_card_offer("premium_client_i", st_c, cfg)
    _assert(sc_gj < sc_cr2 and sc_gj < sc_pc1, f"Blue glittering_jewels_i ({sc_gj}) must not exceed Purple reroll cards ({sc_cr2}, {sc_pc1})")

    cat_map = {str(c["id"]): c for c in cfg.raw["card_catalog"]}
    pp2 = cat_map["purest_power_ii"]
    ds3 = cat_map["dimensional_shot_iii"]
    pp2_atk = float(pp2.get("team_atk_bonus_pct", 0.0))
    ds3_atk = float(ds3.get("team_atk_bonus_pct", 0.0))
    _assert(
        pp2.get("parse_status") == "curated" and pp2_atk <= 0.18 and pp2_atk < ds3_atk,
        f"Purple purest_power_ii must be curated with team_atk_bonus_pct <= 0.18 and < dimensional_shot_iii ({ds3_atk}): got {pp2}",
    )

    # 6. resolve_obs_schema_for_onnx maps 1712 -> 2.6.3 and 1759 -> 3.0.0
    cfg_t = copy.deepcopy(cfg)
    v3_ver, d3 = resolve_obs_schema_for_onnx(None, cfg_t, obs_dim_override=1759)
    _assert(v3_ver == "3.0.0" and d3 == 1759, f"resolve_obs_schema_for_onnx failed: {(v3_ver, d3)}")
    _legacy_rejected = False
    try:
        resolve_obs_schema_for_onnx(None, cfg_t, obs_dim_override=1712)
    except ValueError:
        _legacy_rejected = True
    _assert(_legacy_rejected, "resolve_obs_schema_for_onnx must raise ValueError on obsolete 1712 model")

    # 7. Safe config default fast_bot_vs_bot_combat == False & --fast-bot-combat CLI flag
    _assert(cfg.raw["lobby_bots"]["fast_bot_vs_bot_combat"] is False, "Expected lobby_bots.fast_bot_vs_bot_combat == False by default")
    p_args = build_arg_parser().parse_args(["--fast-bot-combat"])
    _assert(bool(p_args.fast_bot_combat) is True, "--fast-bot-combat CLI flag missing")

    # 8. Fixed commander combat hooks (angela, freya, miya, odette) & Brody no-op loop guard
    for cid_chk, tag_chk in [
        ("angela", "cmd_angela_pulse"),
        ("freya", "cmd_freya_einherjar"),
        ("miya", "cmd_miya_volley"),
        ("odette", "cmd_odette_blessing"),
    ]:
        c_cfg = dict(cmd_map[cid_chk])
        if cid_chk == "odette":
            c_cfg["_runtime_odette_synergy"] = "fairy_tail"
        cres = resolve_spatial_combat_detailed(
            player_board=[UnitInstance("wendy", star=2, row=0, col=3), UnitInstance("grock", star=2, row=2, col=3)],
            opponent_board=[UnitInstance("uranus", star=3, row=2, col=3), UnitInstance("jaw", star=2, row=2, col=4)],
            round_num=10, config=cfg, rng=random.Random(2815), match_bonus_synergies={},
            player_cmd_cfg=c_cfg,
        )
        _assert(tag_chk in cres["mechanics_triggered"], f"{cid_chk} combat hook '{tag_chk}' missing: {cres['mechanics_triggered']}")

    b_st = GameState(
        round_num=5, hp=90, gold=10, level=5, xp=15, shop=[], bench=[None] * 8,
        board=[UnitInstance("wendy", star=2), UnitInstance("wendy", star=2)],
        pool_remaining={u.id: 10 for u in cfg.units},
        commander_id="brody", commander_skill_charges=1, commander_state={"brody_used_uids": []},
    )
    _assert(not can_use_commander_skill(b_st, cfg), "Brody can_use_commander_skill must be False for 2★ pairs (no-op loop guard)")

    return {
        "status": "passed",
        "yu_zhong_round_14_verified": True,
        "zero_stale_skill_keys_and_karina_elza_verified": True,
        "item_mana_cast_and_lifesteal_crit_split_verified": True,
        "reinforcement_plus_2star_4g_pool_914_verified": True,
        "glittering_jewels_vs_purple_rerolls_verified": True,
        "purest_power_ii_monotonicity_verified": True,
        "resolve_obs_schema_for_onnx_verified": True,
        "safe_fast_bot_vs_bot_default_false_verified": True,
        "fixed_new_commander_combat_hooks_and_brody_guard_verified": True,
    }
