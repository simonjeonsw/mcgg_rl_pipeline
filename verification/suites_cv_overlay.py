"""Domain 3 (`cv_overlay`): Advisory guardrails, CV adapter, VisualDB, replay extractor & live overlay HUD."""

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


@register_suite(name="safety_and_inference", domain="cv_overlay", tier="fast_gate", parallel_safe=True)
def verify_safety_guard_and_inference(project_root: Path) -> Dict[str, Any]:
    """Verify memory/automation guardrails and advisory-only inference with top-3 output."""
    for bad_policy in (
        SafetyPolicy(allow_process_memory_read=True, allow_input_automation=False, advisory_only=True),
        SafetyPolicy(allow_process_memory_read=False, allow_input_automation=True, advisory_only=True),
        SafetyPolicy(allow_process_memory_read=False, allow_input_automation=False, advisory_only=False),
    ):
        raised = False
        try:
            assert_advisory_only(bad_policy)
        except PermissionError:
            raised = True
        _assert(raised, f"SafetyPolicy {bad_policy} should have raised PermissionError")

    cfg = load_config(project_root / "configs" / "mcgg_config.json")
    rec = recommend_action(
        {
            "round_num": 2,
            "hp": 95,
            "gold": 12,
            "level": 3,
            "xp": 2,
            "shop": [u.id for u in cfg.units[: int(cfg.economy["shop_slots"])]],
            "bench": [],
            "board": [],
        },
        cfg,
    )
    _assert(rec["advisory_only"] is True, "Inference must be advisory_only")
    _assert(isinstance(rec["action_id"], int), "action_id must be int")
    _assert(isinstance(rec.get("top_3_recommendations"), list) and len(rec["top_3_recommendations"]) >= 1, "Expected top_3_recommendations")
    return {
        "status": "passed",
        "sample_recommendation": rec["recommendation"],
        "top_3_count": len(rec["top_3_recommendations"]),
    }


@register_suite(name="cv_adapter_and_overlay", domain="cv_overlay", tier="fast_gate", parallel_safe=True)
def verify_cv_adapter_and_overlay(project_root: Path) -> Dict[str, Any]:
    """Verify CV adapter config, 53-hero unique synergy lookup, and optional live-screenshot parse."""
    roi_path = project_root / "configs" / "cv_rois.json"
    _assert(roi_path.exists(), f"Missing CV ROI config: {roi_path}")

    try:
        from src.cv_adapter import DetectedUnit, FrameParseResult, LiveGameTracker, MCGGCVAdapter
        from src.overlay_advisor import run_headless_image
    except ImportError as exc:
        return {"status": "skipped_missing_optional_cv_deps", "reason": str(exc)}

    cfg = load_config(project_root / "configs" / "mcgg_config.json")
    adapter = MCGGCVAdapter(project_root=project_root, config=cfg, roi_config_path=roi_path)
    # Every hero in mcgg_config must resolve uniquely from its own synergy signature (including Alpha=["spectre"])
    for u in cfg.units:
        resolved = adapter.identify_hero_from_synergies(list(u.synergies), cost_hint=u.cost)
        _assert(resolved == u.id, f"Hero synergy lookup mismatch for {u.id}: got {resolved}")
    _assert(adapter.identify_hero_from_synergies(["spectre"]) == "alpha", "Expected ['spectre'] to resolve to 'alpha'")

    # Verify LiveGameTracker 3-frame anti-flicker occlusion buffer + commander_id forwarding
    tracker = LiveGameTracker(cfg, roi_cfg=adapter.roi_cfg)
    tracker.commander_id = "chou"
    _assert(tracker.to_raw_obs()["commander_id"] == "chou", "LiveGameTracker failed to forward commander_id")
    u0 = cfg.units[0]
    pop_frame = FrameParseResult(
        screen_mode="PREP", latency_ms=10.0, client_size=(1280, 720),
        bench_units=[DetectedUnit(unit_id=u0.id, unit_name=u0.name, star=2, slot_index=0)],
        board_units=[DetectedUnit(unit_id=u0.id, unit_name=u0.name, star=2, row=2, col=3)],
    )
    empty_prep_frame = FrameParseResult(screen_mode="PREP", latency_ms=10.0, client_size=(1280, 720))
    empty_combat_frame = FrameParseResult(screen_mode="COMBAT", latency_ms=10.0, client_size=(1280, 720))
    tracker.update(pop_frame)
    _assert(len(tracker.board) == 1 and any(b is not None for b in tracker.bench), "Tracker should populate board/bench")
    # During COMBAT, board MUST NEVER be wiped even across 5+ empty frames
    for _ in range(5):
        tracker.update(empty_combat_frame)
    _assert(len(tracker.board) == 1, "Tracker wiped board during COMBAT!")
    # During PREP, require 3 consecutive empty frames before clearing
    tracker.update(empty_prep_frame)
    _assert(len(tracker.board) == 1 and any(b is not None for b in tracker.bench), "Tracker wiped board/bench after 1 occluded PREP frame")
    tracker.update(empty_prep_frame)
    _assert(len(tracker.board) == 1 and any(b is not None for b in tracker.bench), "Tracker wiped board/bench after 2 occluded PREP frames")
    tracker.update(empty_prep_frame)
    _assert(len(tracker.board) == 0 and all(b is None for b in tracker.bench), "Tracker should clear board/bench after 3 consecutive empty PREP frames")

    result: Dict[str, Any] = {
        "status": "passed",
        "templates_loaded": len(adapter.templates),
        "unique_hero_signatures_verified": len(cfg.units),
        "alpha_spectre_lookup_verified": True,
        "occlusion_3_frame_buffer_verified": True,
        "cards_catalog_loaded": len(adapter._card_catalog),
    }

    # If real local screenshots exist, verify shop parse AND 1★ star-detector zero-false-positive check
    scr_dir = resolve_screenshot_dir(project_root)
    if scr_dir is not None and len(adapter.templates) == len(cfg.synergies):
        shop_sample = scr_dir / "스크린샷 2026-12-14 202037.png"
        if shop_sample.exists():
            out = run_headless_image(project_root, shop_sample)
            _assert(out["screen_mode"] == "SHOP_OPEN", f"Expected SHOP_OPEN on {shop_sample.name}, got {out['screen_mode']}")
            detected_shop = [s["unit_id"] for s in out["shop_slots"] if s["unit_id"]]
            _assert(len(detected_shop) == 5, f"Expected 5 detected shop heroes, got {detected_shop}")
            _assert(out["bench_count"] == 3, f"Expected 3 bench heroes on shop screenshot, got {out['bench_count']}")
            result["shop_screenshot_test"] = {
                "screen_mode": out["screen_mode"],
                "latency_ms": out["latency_ms"],
                "detected_shop_heroes": [s["unit_name"] for s in out["shop_slots"]],
                "bench_count": out["bench_count"],
            }

        import cv2
        import numpy as np

        star_checked_files = 0
        star_checked_units = 0
        for fname in (
            "스크린샷 2026-12-14 202037.png",
            "스크린샷 2026-12-14 202125.png",
            "스크린샷 2026-12-14 202335.png",
            "스크린샷 2026-12-14 202359.png",
        ):
            fp = scr_dir / fname
            if not fp.exists():
                continue
            bgr = cv2.imdecode(np.fromfile(str(fp), dtype=np.uint8), cv2.IMREAD_COLOR)
            parsed = adapter.parse_frame(bgr)
            for u_det in parsed.bench_units + parsed.board_units:
                _assert(u_det.star == 1, f"False star promotion on 1★ screenshot {fname}: {u_det.unit_name} got {u_det.star}★")
                star_checked_units += 1
            star_checked_files += 1
        _assert(star_checked_files >= 4 and star_checked_units >= 15, f"Expected >=4 screenshots & >=15 units checked, got {star_checked_files}/{star_checked_units}")
        result["real_screenshot_star_detector_test"] = {
            "files_checked": star_checked_files,
            "units_verified_1star": star_checked_units,
            "false_promotions": 0,
        }

        # Verify left-side 3-choice equipment popup on test_01 (202031.png)
        eq_sample = scr_dir / "스크린샷 2026-12-14 202031.png"
        if eq_sample.exists():
            eq_out = run_headless_image(project_root, eq_sample)
            choices = eq_out.get("equipment_choices", [])
            _assert(len(choices) == 3, f"Expected 3 equipment choices on {eq_sample.name}, got {choices}")
            _assert(eq_out.get("equipment_recommendation") is not None, "Expected equipment recommendation on popup frame")
            result["equipment_popup_test"] = {
                "choices": [f"{c['item_name']} ({c['archetype']})" for c in choices],
                "recommendation": eq_out["equipment_recommendation"],
            }

        # Verify bench single-icon temporal persistence on real sequence: 202125.png -> 202330.png (DRAGGING_UNIT)
        prep_seq_1 = scr_dir / "스크린샷 2026-12-14 202125.png"
        drag_seq_2 = scr_dir / "스크린샷 2026-12-14 202330.png"
        if prep_seq_1.exists() and drag_seq_2.exists():
            seq_tracker = LiveGameTracker(cfg, roi_cfg=adapter.roi_cfg)
            bgr1 = cv2.imdecode(np.fromfile(str(prep_seq_1), dtype=np.uint8), cv2.IMREAD_COLOR)
            bgr2 = cv2.imdecode(np.fromfile(str(drag_seq_2), dtype=np.uint8), cv2.IMREAD_COLOR)
            p1 = adapter.parse_frame(bgr1)
            p2 = adapter.parse_frame(bgr2)
            seq_tracker.update(p1)
            bench_before = [b["unit_id"] if b else None for b in seq_tracker.bench]
            seq_tracker.update(p2)
            bench_after = [b["unit_id"] if b else None for b in seq_tracker.bench]
            _assert("barbi" in bench_before, f"Expected 'barbi' on bench in {prep_seq_1.name}, got {bench_before}")
            _assert("barbi" in bench_after, f"Single-icon temporal persistence failed to preserve 'barbi' on {drag_seq_2.name}: {bench_after}")
            result["bench_single_icon_persistence_test"] = {
                "before_bench": [x for x in bench_before if x],
                "after_drag_bench": [x for x in bench_after if x],
                "barbi_preserved": True,
            }

        # Verify real 2★/3★ star detection & GO_GO_BOX screen mode on data/Unit_Skills screenshots
        usk_dir = project_root / "data" / "Unit_Skills"
        if usk_dir.exists():
            aamon_img = usk_dir / "Aamon.png"
            alice5_img = usk_dir / "Alice (5).png"
            box_img = usk_dir / "럭키박스 I-4 (2).png"
            star23_report: Dict[str, Any] = {}
            if aamon_img.exists():
                p_aa = adapter.parse_frame(cv2.imdecode(np.fromfile(str(aamon_img), dtype=np.uint8), cv2.IMREAD_COLOR))
                ang = next((u for u in p_aa.board_units if u.unit_id == "angela"), None)
                zhu = next((u for u in p_aa.board_units if u.unit_id == "zhuxin"), None)
                _assert(ang is not None and ang.star == 2, f"Expected 2★ Angela in Aamon.png, got {ang}")
                _assert(zhu is not None and zhu.star == 1, f"Expected 1★ Zhuxin in Aamon.png, got {zhu}")
                star23_report["aamon_angela_star"] = ang.star
            if alice5_img.exists():
                p_al = adapter.parse_frame(cv2.imdecode(np.fromfile(str(alice5_img), dtype=np.uint8), cv2.IMREAD_COLOR))
                cici = next((u for u in p_al.board_units if u.unit_id == "cici"), None)
                _assert(cici is not None and cici.star == 3, f"Expected 3★ Cici in Alice (5).png, got {cici}")
                star23_report["alice5_cici_star"] = cici.star
            if box_img.exists():
                p_bx = adapter.parse_frame(cv2.imdecode(np.fromfile(str(box_img), dtype=np.uint8), cv2.IMREAD_COLOR))
                _assert(p_bx.screen_mode == "GO_GO_BOX", f"Expected GO_GO_BOX on {box_img.name}, got {p_bx.screen_mode}")
                star23_report["gogo_box_mode"] = p_bx.screen_mode
            result["unit_skills_real_2_3_star_and_box_test"] = star23_report
    return result


@register_suite(name="v266_replay_extractor", domain="cv_overlay", tier="fast_gate", parallel_safe=True)
def verify_v266_replay_extractor(project_root: Path) -> Dict[str, Any]:
    """Verify offline passive src/replay_extractor.py state-diff action inference and .jsonl / .npz export without video files."""
    from src.replay_extractor import extract_trajectory_from_states
    from src.rl_utils import _load_bc_replay_npz

    cfg = load_config(project_root / "configs" / "mcgg_config.json")
    layout = get_action_layout(cfg)
    obs_n = get_observation_size(cfg)
    act_n = get_action_space_size(cfg)
    bench_size = int(cfg.board["bench_size"])
    base_pool = {u.id: 10 for u in cfg.units}
    rollable = [u for u in cfg.units if u.shop_rollable and u.cost == 1]
    u0, u1, u2 = rollable[0].id, rollable[1].id, rollable[2].id
    u3, u4, u5 = rollable[3].id, rollable[4].id, rollable[5].id

    # Synthetic sequence covering: Card pick -> Buy Shop 1 -> Reroll Shop -> Buy XP -> Deploy Bench 1 -> Sell Bench 2 -> Sell Board 1 -> End Prep (Combat)
    s0 = GameState(
        round_num=5, hp=88, gold=14, level=4, xp=8,
        shop=[u0, u1, u2, u3, u4],
        bench=[None, UnitInstance(u2, star=1)] + [None] * (bench_size - 2),
        board=[UnitInstance(u1, star=2, row=2, col=3)],
        pool_remaining=dict(base_pool),
        card_phase_active=True, card_offers=["combat_buff", "economy"], card_rerolls_left=1,
    )
    # 0->1: Pick card 2 ("economy") -> card phase closes & gold +6
    s1 = copy.deepcopy(s0)
    s1.card_phase_active = False
    s1.card_offers = []
    s1.gold = 20
    # 1->2: Buy shop slot 0 (u0, cost 1) -> shop[0]=None, bench[0]=u0, gold=19
    s2 = copy.deepcopy(s1)
    s2.shop[0] = None
    s2.bench[0] = UnitInstance(u0, star=1)
    s2.gold = 19
    # 2->3: Reroll shop (-2G) -> shop refreshed, gold=17
    s3 = copy.deepcopy(s2)
    s3.shop = [u5, u4, u3, u2, u1]
    s3.gold = 17
    # 3->4: Buy XP (-4G) -> xp +4, gold=13
    s4 = copy.deepcopy(s3)
    s4.xp = 12
    s4.gold = 13
    # 4->5: Deploy bench[0] (u0) to board
    s5 = copy.deepcopy(s4)
    s5.bench[0] = None
    s5.board.append(UnitInstance(u0, star=1, row=2, col=2))
    # 5->6: Sell bench[1] (u2) -> gold +1
    s6 = copy.deepcopy(s5)
    s6.bench[1] = None
    s6.gold = 14
    # 6->7: Sell board[0] (u1 2★) -> gold +3
    s7 = copy.deepcopy(s6)
    s7.board = [s6.board[1]]
    s7.gold = 17
    # 7->8: Enter COMBAT -> END_PREP (0)
    s8 = copy.deepcopy(s7)

    seq = [
        (0, 0.0, "GOGO_CARD_SELECT", s0),
        (1, 0.5, "SHOP_OPEN", s1),
        (2, 1.0, "SHOP_OPEN", s2),
        (3, 1.5, "SHOP_OPEN", s3),
        (4, 2.0, "PREP", s4),
        (5, 2.5, "PREP", s5),
        (6, 3.0, "PREP", s6),
        (7, 3.5, "PREP", s7),
        (8, 4.0, "COMBAT", s8),
    ]

    expected_actions = [
        layout["card_offset"] + 1,   # PICK_GOGO_CARD_2 (economy)
        1,                           # BUY_SHOP_SLOT_1
        layout["reroll_idx"],        # REROLL_SHOP
        layout["xp_idx"],            # BUY_XP
        layout["deploy_offset"] + 0, # DEPLOY_BENCH_SLOT_1
        layout["sell_offset"] + 1,   # SELL_BENCH_SLOT_2
        layout["sell_board_offset"], # SELL_BOARD_SLOT_1
        0,                           # END_PREP
    ]

    with tempfile.TemporaryDirectory() as tmp:
        td = Path(tmp)
        jsonl_path = td / "trace.jsonl"
        npz_path = td / "trace_bc.npz"
        summary = extract_trajectory_from_states(
            state_sequence=seq,
            config=cfg,
            output_jsonl=jsonl_path,
            output_bc_npz=npz_path,
            gamma=0.99,
        )
        _assert(jsonl_path.exists() and npz_path.exists(), "Replay extractor did not create .jsonl and .npz")
        _assert(Path(summary["summary_path"]).exists(), "Replay extractor did not create summary JSON")

        trace_rows = [json.loads(line) for line in jsonl_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        inferred_ids = [int(r["action_id"]) for r in trace_rows]
        _assert(inferred_ids == expected_actions, f"Replay inferred action mismatch: {inferred_ids} != {expected_actions}")
        _assert(all(bool(r["strictly_legal"]) for r in trace_rows), f"Expected all synthetic transitions strictly legal: {trace_rows}")

        loaded_npz = _load_bc_replay_npz(npz_path, obs_n=obs_n, action_n=act_n)
        _assert(loaded_npz["valid_samples"] == len(expected_actions), f"Replay NPZ sample count mismatch: {loaded_npz['valid_samples']}")
        _assert(loaded_npz["obs"].shape == (len(expected_actions), obs_n), f"Replay NPZ obs shape mismatch: {loaded_npz['obs'].shape}")

    return {
        "status": "passed",
        "advisory_only": True,
        "transitions_inferred": len(expected_actions),
        "strictly_legal_rate": summary["strictly_legal_rate"],
        "bc_npz_roundtrip_samples": loaded_npz["valid_samples"],
        "inferred_action_distribution": summary["inferred_action_distribution"],
    }


@register_suite(name="v282_live_cv_obs_integrity", domain="cv_overlay", tier="fast_gate", parallel_safe=True)
def verify_v282_live_cv_obs_integrity(project_root: Path) -> Dict[str, Any]:
    """Verify Group B v2.8.2 Live CV & Replay v3.0 Observation Integrity (sparse bench, real card IDs, 1759 parity)."""
    import copy
    import tempfile
    import numpy as np

    from src.cv_adapter import DetectedUnit, FrameParseResult, LiveGameTracker, MCGGCVAdapter
    from src.live_advisory import enrich_cv_game_state, recommend_action_for_state
    from src.local_infer_runner import describe_action
    from src.replay_extractor import _tracker_to_game_state, extract_trajectory_from_states
    from src.state_schema import (
        GameState,
        UnitInstance,
        compute_active_synergies,
        encode_observation,
        get_action_layout,
        get_action_space_size,
        get_observation_size,
        legal_action_mask,
    )

    cfg = load_config(project_root / "configs" / "mcgg_config.json")
    adapter = MCGGCVAdapter(project_root=project_root, config=cfg)
    layout = get_action_layout(cfg)
    deploy_off = int(layout["deploy_offset"])

    # 1. Sparse Bench Parity (physical slots 2, 4, 6 -> indices 1, 3, 5 occupied; 0, 2, 4, 6, 7 empty)
    u_a, u_b, u_c = cfg.units[0], cfg.units[1], cfg.units[2]
    tracker = LiveGameTracker(cfg, roi_cfg=adapter.roi_cfg)
    tracker.commander_id = "angela"
    tracker.emblem_id = str(cfg.raw["emblem_archetypes"][0]["id"])
    sparse_frame = FrameParseResult(
        screen_mode="PREP",
        latency_ms=8.5,
        client_size=(1280, 720),
        stage_round_label="II-2",
        round_num=6,
        gold=22,
        level=5,
        self_hp=88,
        alive_bots_count=7,
        bench_units=[
            DetectedUnit(unit_id=u_a.id, unit_name=u_a.name, star=1, slot_index=1, cx_norm=0.283, cy_norm=0.91),
            DetectedUnit(unit_id=u_b.id, unit_name=u_b.name, star=2, slot_index=3, cx_norm=0.459, cy_norm=0.91),
            DetectedUnit(unit_id=u_c.id, unit_name=u_c.name, star=1, slot_index=5, cx_norm=0.634, cy_norm=0.91),
        ],
        board_units=[
            DetectedUnit(unit_id=cfg.units[3].id, unit_name=cfg.units[3].name, star=2, row=1, col=3, cx_norm=0.50, cy_norm=0.65),
        ],
    )
    raw_sparse = tracker.update(sparse_frame)
    _assert(len(raw_sparse["bench"]) == 8, f"Expected full 8-slot bench array, got len={len(raw_sparse['bench'])}")
    for empty_idx in (0, 2, 4, 6, 7):
        _assert(raw_sparse["bench"][empty_idx] is None, f"Bench slot {empty_idx} must stay None in raw_obs")
    _assert(
        raw_sparse["bench"][1]["unit_id"] == u_a.id
        and raw_sparse["bench"][3]["unit_id"] == u_b.id
        and raw_sparse["bench"][5]["unit_id"] == u_c.id,
        f"Sparse bench unit_ids shifted: {raw_sparse['bench']}",
    )
    st_sparse, meta_sparse = enrich_cv_game_state(raw_sparse, cfg, roi_cfg=adapter.roi_cfg)
    _assert(not meta_sparse["low_card_ocr"], "Prep frame must not flag low_card_ocr")
    _assert(
        st_sparse.bench[1] is not None and st_sparse.bench[1].unit_id == u_a.id
        and st_sparse.bench[3] is not None and st_sparse.bench[3].unit_id == u_b.id and st_sparse.bench[3].star == 2
        and st_sparse.bench[5] is not None and st_sparse.bench[5].unit_id == u_c.id
        and all(st_sparse.bench[k] is None for k in (0, 2, 4, 6, 7)),
        f"Enriched GameState failed sparse bench parity: {st_sparse.bench}",
    )
    mask_sparse = legal_action_mask(st_sparse, cfg)
    for occ_idx in (1, 3, 5):
        _assert(mask_sparse[deploy_off + occ_idx] == 1, f"Expected DEPLOY_BENCH_SLOT_{occ_idx + 1} legal")
    for empty_idx in (0, 2, 4, 6, 7):
        _assert(mask_sparse[deploy_off + empty_idx] == 0, f"Expected empty DEPLOY_BENCH_SLOT_{empty_idx + 1} illegal")
    desc_slot4 = describe_action(deploy_off + 3, st_sparse, cfg)
    _assert(
        "DEPLOY_BENCH_SLOT_4" in desc_slot4 and u_b.name in desc_slot4,
        f"Expected DEPLOY_BENCH_SLOT_4 targeting {u_b.name}, got {desc_slot4!r}",
    )

    # 2. Card Identity & Disambiguation (exact Blue/Purple/Orange, ambiguous tier/dual, unknown)
    m_blue = adapter.match_card_offer("Glittering Jewels I")
    m_purple = adapter.match_card_offer("Purest Power II")
    m_orange = adapter.match_card_offer("Dimensional Shot III")
    m_ambig_tier = adapter.match_card_offer("Dimensional Shot")
    m_ambig_dual = adapter.match_card_offer("Alice's Power")
    m_dual_self = adapter.match_card_offer("Alice's Power", commander_id="alice")
    m_dual_other = adapter.match_card_offer("Alice's Power", commander_id="layla")
    m_unknown = adapter.match_card_offer("Zzz Completely Unknown Card 999")
    _assert(m_blue["card_id"] == "glittering_jewels_i" and not m_blue["ambiguous"], f"Blue match failed: {m_blue}")
    _assert(m_purple["card_id"] == "purest_power_ii" and not m_purple["ambiguous"], f"Purple match failed: {m_purple}")
    _assert(m_orange["card_id"] == "dimensional_shot_iii" and not m_orange["ambiguous"], f"Orange match failed: {m_orange}")
    _assert(m_ambig_tier["card_id"] is None and m_ambig_tier["ambiguous"], f"Ambiguous tier must not guess ID: {m_ambig_tier}")
    _assert(m_ambig_dual["card_id"] is None and m_ambig_dual["ambiguous"], f"Ambiguous dual card must not guess ID: {m_ambig_dual}")
    _assert(m_dual_self["card_id"] == "alices_power", f"Commander-context self card failed: {m_dual_self}")
    _assert(m_dual_other["card_id"] == "alices_power_shared", f"Commander-context shared card failed: {m_dual_other}")
    _assert(m_unknown["card_id"] is None, f"Unknown card must not invent ID: {m_unknown}")

    # 3. Simulator-to-CV v3.0.0 Feature Parity (exact np.allclose across all 1759 dims + nonzero 12-dim card blocks)
    cfg_v3 = copy.deepcopy(cfg)
    cfg_v3.raw["obs_schema_version"] = "3.0.0"
    _assert(get_observation_size(cfg_v3) == 1759 and get_action_space_size(cfg_v3) == 65, "Canonical v3.0.0 schema dims failed")

    card_frame = FrameParseResult(
        screen_mode="GOGO_CARD_SELECT",
        latency_ms=9.2,
        client_size=(1280, 720),
        stage_round_label="II-3",
        round_num=7,
        gold=22,
        level=5,
        card_phase_active=True,
        card_titles=[m_blue["name"], m_orange["name"]],
        card_archetypes=[m_blue["archetype"], m_orange["archetype"]],
        card_offer_ids=[m_blue["card_id"], m_orange["card_id"]],
        card_offer_confidences=[m_blue["confidence"], m_orange["confidence"]],
        card_rerolls_left=2,
    )
    raw_card = tracker.update(card_frame)
    _assert(
        raw_card["card_offers"] == [m_blue["archetype"], m_orange["archetype"]]
        and raw_card["card_offer_ids"] == ["glittering_jewels_i", "dimensional_shot_iii"],
        f"raw_obs card_offers/card_offer_ids mismatch: {raw_card}",
    )
    cv_state, cv_meta = enrich_cv_game_state(raw_card, cfg_v3, roi_cfg=adapter.roi_cfg)
    _assert(
        not cv_meta["low_card_ocr"] and cv_state.card_offers == ["glittering_jewels_i", "dimensional_shot_iii"],
        f"Enriched card state failed: {cv_state.card_offers}, {cv_meta}",
    )

    # Construct matching simulator GameState independently with identical semantic fields
    sim_bench: List[Optional[UnitInstance]] = [None] * int(cfg_v3.board["bench_size"])
    sim_bench[1] = UnitInstance(u_a.id, star=1)
    sim_bench[3] = UnitInstance(u_b.id, star=2)
    sim_bench[5] = UnitInstance(u_c.id, star=1)
    sim_board = [UnitInstance(cfg_v3.units[3].id, star=2, row=1, col=3)]
    sim_state = GameState(
        round_num=7,
        hp=88,
        gold=22,
        level=5,
        xp=int(cfg_v3.economy["level_xp_thresholds"]["5"]),
        shop=[None] * int(cfg_v3.economy["shop_slots"]),
        bench=sim_bench,
        board=sim_board,
        pool_remaining=dict(cv_state.pool_remaining),
        card_phase_active=True,
        card_offers=["glittering_jewels_i", "dimensional_shot_iii"],
        card_rerolls_left=2,
        current_card_rarity="blue",
        commander_id="angela",
        emblem_id=tracker.emblem_id,
        alive_bots_count=7,
    )
    sim_state.active_synergies = compute_active_synergies(sim_state.board, cfg_v3)

    sim_obs_v3 = np.asarray(encode_observation(sim_state, cfg_v3), dtype=np.float32)
    cv_obs_v3 = np.asarray(encode_observation(cv_state, cfg_v3), dtype=np.float32)
    _assert(sim_obs_v3.shape == (1759,) and cv_obs_v3.shape == (1759,), f"Unexpected v3 obs shapes: {sim_obs_v3.shape}, {cv_obs_v3.shape}")
    max_diff_v3 = float(np.max(np.abs(sim_obs_v3 - cv_obs_v3)))
    _assert(np.allclose(sim_obs_v3, cv_obs_v3, atol=1e-6), f"Sim vs CV v3.0.0 observation mismatch: max_diff={max_diff_v3}")

    # Verify the two 12-dim card offer blocks (immediately preceding the 7-dim emblem tail) are strictly nonzero
    card_block_1 = cv_obs_v3[-31:-19]
    card_block_2 = cv_obs_v3[-19:-7]
    emblem_block = cv_obs_v3[-7:]
    _assert(float(np.abs(card_block_1).sum()) > 0.0 and float(np.abs(card_block_2).sum()) > 0.0, "v3.0.0 12-dim card offer blocks must be nonzero")
    _assert(abs(float(emblem_block.sum()) - 1.0) < 1e-6, "v3.0.0 7-dim emblem block must be one-hot")

    # Verify deterministic re-encoding length on enriched state
    _assert(len(encode_observation(cv_state, cfg_v3)) == 1759, "Expected canonical v3.0.0 obs_n=1759 on enriched state")

    # 4. Low-card-OCR uncertainty guard bypasses lookahead
    raw_uncertain = copy.deepcopy(raw_card)
    raw_uncertain["card_offer_ids"] = [None, "dimensional_shot_iii"]
    raw_uncertain["card_offer_confidences"] = [0.42, 0.99]
    unc_state, unc_meta = enrich_cv_game_state(raw_uncertain, cfg_v3, roi_cfg=adapter.roi_cfg)
    _assert(unc_meta["low_card_ocr"] is True and unc_meta["unresolved_slots"] == [0], f"Low card OCR guard failed: {unc_meta}")
    _assert(unc_state.card_offers[0] == m_blue["archetype"] and unc_state.card_offers[1] == "dimensional_shot_iii", f"Unexpected fallback slot: {unc_state.card_offers}")
    rec_unc = recommend_action_for_state(unc_state, cfg_v3, lookahead_k=3, low_card_ocr=True)
    _assert(rec_unc["low_card_ocr"] is True and rec_unc["effective_lookahead_k"] == 1, f"Lookahead not bypassed on low_card_ocr: {rec_unc}")

    # 5. Replay Extractor Parity (sparse bench + real card catalog IDs -> BC .npz under v3.0.0)
    st_r0 = _tracker_to_game_state(tracker, cfg_v3)
    _assert(
        st_r0.card_offers == ["glittering_jewels_i", "dimensional_shot_iii"]
        and st_r0.bench[3] is not None and st_r0.bench[3].unit_id == u_b.id,
        "Replay _tracker_to_game_state lost sparse bench or real card IDs",
    )
    st_r1 = copy.deepcopy(st_r0)
    st_r1.card_phase_active = False
    st_r1.card_offers = []
    st_r1.gold = st_r0.gold + 4
    with tempfile.TemporaryDirectory() as tmp_r:
        out_j = Path(tmp_r) / "trace.jsonl"
        out_n = Path(tmp_r) / "bc.npz"
        extract_trajectory_from_states(
            [(0, 0.0, "GOGO_CARD_SELECT", st_r0), (1, 0.5, "PREP", st_r1)],
            cfg_v3,
            output_jsonl=out_j,
            output_bc_npz=out_n,
        )
        with np.load(str(out_n)) as npz_d:
            _assert(npz_d["obs"].shape == (1, 1759), f"Replay v3.0.0 NPZ obs shape mismatch: {npz_d['obs'].shape}")
            _assert(np.allclose(npz_d["obs"][0], sim_obs_v3, atol=1e-6), "Replay v3.0.0 NPZ obs drifted from simulator obs")

    return {
        "status": "passed",
        "sparse_bench_indices_and_slot4_action_verified": True,
        "card_identity_exact_and_ambiguity_guard_verified": True,
        "sim_to_cv_v300_max_abs_diff": max_diff_v3,
        "v300_card_blocks_nonzero_and_emblem_onehot_verified": True,
        "low_card_ocr_lookahead_bypass_verified": True,
        "replay_extractor_v300_sparse_and_card_id_parity_verified": True,
    }


@register_suite(name="v282c_visual_db_and_hud", domain="cv_overlay", tier="fast_gate", parallel_safe=True)
def verify_v282c_visual_db_and_hud(project_root: Path) -> Dict[str, Any]:
    """Verify MCGG v2.8.2c Image-First Visual DB, ONNX auto-detect, temporal guards, ROI cache, HUD, and F10 fallback."""
    import tempfile
    import numpy as np
    from src.config_loader import load_config
    from src.cv_adapter import apply_v282c_temporal_guards
    from src.overlay_advisor import format_v282c_status_lines, should_skip_lookahead, write_fresh_debug_snapshot
    from src.visual_db import (
        CardVisualDB,
        DualRapidOCRAdapter,
        ROIChangeCache,
        SynergyIconDB,
        build_hero_lookup_by_cost_synergies,
        detect_onnx_obs_schema,
        load_visual_db_config,
        resolve_hero_by_cost_and_synergies,
    )

    cfg = load_config(project_root / "configs" / "mcgg_config.json")
    _assert(cfg.raw.get("project_version") in ("2.8.3", "3.1.0", "3.1.1"), f"Expected project_version 3.1.0/3.1.1, got {cfg.raw.get('project_version')}")
    vcfg = load_visual_db_config(project_root)

    # 1. ONNX auto-detect & explicit mismatch error
    info_300 = detect_onnx_obs_schema(None, config=None, known_in_dim=1759, known_out_dim=65)
    _assert(info_300["obs_schema_version"] == "3.0.0" and info_300["num_commanders"] == 37, f"Bad 1759 detect: {info_300}")
    _assert(info_300["hud_badge"] == "[ONNX v3.0.0 | 37cmd]", f"Bad badge: {info_300['hud_badge']}")
    _det_1712_rejected = False
    try:
        detect_onnx_obs_schema(None, config=None, known_in_dim=1712, known_out_dim=65)
    except ValueError:
        _det_1712_rejected = True
    _assert(_det_1712_rejected, "detect_onnx_obs_schema must raise ValueError on obsolete 1712 input dim")
    mismatch_raised = False
    try:
        detect_onnx_obs_schema(None, config=None, explicit_version="3.0.1-mismatch", known_in_dim=1759, known_out_dim=65)
    except ValueError:
        mismatch_raised = True
    _assert(mismatch_raised, "Explicit --obs-schema-version mismatch must raise ValueError")

    # 2. SynergyIconDB alias + fuzzy + active/inactive + multi-scale match
    syn_ids = [s.id for s in cfg.synergies]
    sdb = SynergyIconDB(syn_ids, visual_cfg=vcfg)
    _assert(sdb.resolve_synergy_name("wm_icon") == "weapon_master", "Alias resolution failed for wm_icon")
    _assert(sdb.resolve_synergy_name("Fairytail_sidebar") == "fairy_tail", "Alias resolution failed for Fairytail_sidebar")
    tpl = np.zeros((32, 32, 3), dtype=np.uint8)
    tpl[8:24, 12:20] = (40, 220, 240)
    sdb.register_template("weapon_master", tpl)
    sid, score, is_act = sdb.match_icon(tpl, context="sidebar")
    _assert(sid == "weapon_master" and score >= 0.62, f"Synergy match failed: {(sid, score, is_act)}")
    dim_icon = np.full((32, 32, 3), 40, dtype=np.uint8)
    _assert(not sdb.classify_active_state(dim_icon), "Dim icon must be classified inactive")
    bright_icon = np.full((32, 32, 3), (30, 190, 240), dtype=np.uint8)
    _assert(sdb.classify_active_state(bright_icon), "Bright saturated icon must be classified active")

    # 3. (cost, frozenset(synergies)) hero lookup -> 53/53 unique
    lookup = build_hero_lookup_by_cost_synergies(cfg)
    _assert(len(lookup) == len(cfg.units) == 53, f"Expected 53/53 unique hero keys, got {len(lookup)}/{len(cfg.units)}")
    sample_u = cfg.units[0]
    hit_u = resolve_hero_by_cost_and_synergies(lookup, sample_u.cost, sample_u.synergies)
    _assert(hit_u == sample_u.id, f"Hero lookup mismatch: {hit_u} != {sample_u.id}")

    # 4. CardVisualDB cache-miss -> OCR -> 0-OCR cache hit
    cdb = CardVisualDB(db_dir=None, visual_cfg=vcfg)
    rng = np.random.default_rng(123)
    card_img = rng.integers(0, 255, size=(64, 48, 3), dtype=np.uint8)
    ocr_calls = {"n": 0}
    def _fake_ocr(_img: np.ndarray) -> str:
        ocr_calls["n"] += 1
        return "card_test_01"
    c1, src1, _ = cdb.recognize(card_img, ocr_fn=_fake_ocr)
    c2, src2, _ = cdb.recognize(card_img, ocr_fn=_fake_ocr)
    _assert(c1 == "card_test_01" and src1 == "ocr_fallback" and ocr_calls["n"] == 1, f"Card miss failed: {(c1, src1, ocr_calls)}")
    _assert(c2 == "card_test_01" and src2 == "visual_db" and ocr_calls["n"] == 1, f"Card cache hit failed: {(c2, src2, ocr_calls)}")

    # 5. State temporal guards
    prev = {"hp": 80, "gold": 32, "round_num": 10}
    g_shop, _ = apply_v282c_temporal_guards(prev, "SHOP_OPEN", raw_hp=10, raw_gold=28, raw_round=8)
    _assert(g_shop["hp"] == 80 and g_shop["gold"] == 28 and g_shop["round_num"] == 10, f"Shop guard failed: {g_shop}")
    g_box, _ = apply_v282c_temporal_guards(prev, "GO_GO_BOX", raw_hp=1, raw_gold=0, raw_round=99)
    _assert(g_box["hp"] == 80 and g_box["gold"] == 32 and g_box["round_num"] == 10, f"Box guard failed: {g_box}")
    g_flash, streak = apply_v282c_temporal_guards(prev, "PREP", raw_hp=75, raw_gold=0, raw_round=11, gold_zero_streak=0)
    _assert(g_flash["gold"] == 32 and streak == 1, f"Single-frame gold flash guard failed: {g_flash}")
    g_real0, streak2 = apply_v282c_temporal_guards(prev, "PREP", raw_hp=75, raw_gold=0, raw_round=11, gold_zero_streak=streak)
    _assert(g_real0["gold"] == 0 and streak2 == 2, f"Consecutive zero gold should commit: {g_real0}")

    # 6. ROIChangeCache MAD + TTL
    rc = ROIChangeCache(diff_threshold=3.5, max_cache_age_ms=500.0)
    roi_img = np.full((32, 64, 3), 100, dtype=np.uint8)
    rc.put("gold", roi_img, 42, now_ms=1000.0)
    hit1, val1 = rc.get("gold", roi_img, now_ms=1200.0)
    _assert(hit1 and val1 == 42, "ROIChangeCache should hit within TTL and diff threshold")
    hit2, _ = rc.get("gold", roi_img, now_ms=1600.0)
    _assert(not hit2, "ROIChangeCache should miss after TTL expiry")
    noisy_img = np.full((32, 64, 3), 140, dtype=np.uint8)
    hit3, _ = rc.get("gold", noisy_img, now_ms=1200.0)
    _assert(not hit3, "ROIChangeCache should miss when MAD exceeds diff_threshold")

    # 7. DualRapidOCRAdapter config invariant + lookahead skip + 2-line HUD
    adapter = DualRapidOCRAdapter(use_cls=False, ocr_threads=2)
    _assert(adapter.use_cls is False and adapter.ocr_threads == 2, "DualRapidOCRAdapter defaults mismatch")
    _assert(should_skip_lookahead(0.85, 0.50) and not should_skip_lookahead(0.85, 0.90), "Lookahead skip gate failed")
    l1, l2 = format_v282c_status_lines("IDLE", 12, 85, 30, "[ONNX v3.0.0 | 37cmd]", ["starbelle"], ["mage"])
    _assert("[ONNX v3.0.0 | 37cmd]" in l1 and "IDLE / MATCH ENDED" in l1 and "Active:" in l2 and "Inactive:" in l2, f"HUD lines bad: {(l1, l2)}")

    # 8. Fresh-frame F10 snapshot + fallback writer
    with tempfile.TemporaryDirectory() as td:
        fb_dir = Path(td) / "fb_snaps"
        # Trigger fallback via nonexistent/invalid primary path on Linux (pass file as dir)
        blocker = Path(td) / "blocker_file"
        blocker.write_text("x", encoding="utf-8")
        res = write_fresh_debug_snapshot(
            project_root=project_root,
            raw_bgr=roi_img,
            annotated_bgr=roi_img,
            meta={"screen_mode": "PREP", "round_num": 5},
            primary_dir=blocker,
            fallback_dir=fb_dir,
        )
        _assert(res["used_fallback"] == "True", f"Expected fallback dir usage: {res}")
        _assert(Path(res["meta_json"]).exists(), "Snapshot _meta.json missing")

    # 9. launch_advisor.bat quoting fix
    bat = (project_root / "launch_advisor.bat").read_text(encoding="utf-8")
    _assert('set "ROOT=%~dp0"' in bat and '--project-root "%ROOT%"' in bat, "launch_advisor.bat missing trailing-backslash quote fix")

    return {
        "status": "passed",
        "project_version": str(cfg.raw.get("project_version", "3.1.1")),
        "unique_hero_keys": f"{len(lookup)}/{len(cfg.units)}",
        "checks": 9,
    }


@register_suite(name="v282c_addendum_quick_wins", domain="cv_overlay", tier="fast_gate", parallel_safe=True)
def verify_v282c_addendum_quick_wins(project_root: Path) -> Dict[str, Any]:
    """Verify v2.8.2c Addendum quick wins (zero simulator/baseline drift)."""
    import tempfile
    from src.rl_utils import resolve_default_onnx_path
    from src.synergy_experiment import build_phase2_summary_tables, build_arg_parser as build_syn_parser

    checks = 0

    # 1. resolve_default_onnx_path: prefer_best, explicit override, prefer_best=False, differing SHA256 log
    with tempfile.TemporaryDirectory() as td:
        td_root = Path(td)
        best_p = td_root / "checkpoints" / "best" / "ppo_mcgg_best.onnx"
        final_p = td_root / "checkpoints" / "ppo_mcgg.onnx"
        best_p.parent.mkdir(parents=True, exist_ok=True)
        final_p.parent.mkdir(parents=True, exist_ok=True)
        best_p.write_bytes(b"BEST_MODEL_BYTES_V1")
        final_p.write_bytes(b"FINAL_MODEL_BYTES_V2")

        logs = []
        chosen_best = resolve_default_onnx_path(td_root, explicit_onnx=None, prefer_best=True, logger=logs.append)
        assert chosen_best == best_p, f"Expected best path, got {chosen_best}"
        assert len(logs) == 1 and "ppo_mcgg_best.onnx" in logs[0] and "sha256=" in logs[0]
        checks += 1

        logs_no_pref = []
        chosen_final = resolve_default_onnx_path(td_root, explicit_onnx=None, prefer_best=False, logger=logs_no_pref.append)
        assert chosen_final == final_p, f"Expected final path, got {chosen_final}"
        assert len(logs_no_pref) == 1 and "ppo_mcgg.onnx" in logs_no_pref[0]
        checks += 1

        explicit_p = td_root / "custom.onnx"
        chosen_exp = resolve_default_onnx_path(td_root, explicit_onnx=explicit_p, prefer_best=True, logger=logs.append)
        assert chosen_exp == explicit_p
        checks += 1

    # 2. synergy_experiment build_phase2_summary_tables filtering + unfiltered_fallback + full matrix untouched
    sample_matrix = [
        {"commander_id": "cmd_a", "target_synergy": "s1", "avg_placement": 2.0, "delta_vs_free": 0.5, "t_stat_vs_free": 2.1, "avg_reward": 20.0, "target_active_rate": 0.8},
        {"commander_id": "cmd_a", "target_synergy": "s2", "avg_placement": 1.2, "delta_vs_free": 0.9, "t_stat_vs_free": 0.4, "avg_reward": 25.0, "target_active_rate": 0.1},
        {"commander_id": "cmd_b", "target_synergy": "s1", "avg_placement": 3.5, "delta_vs_free": 0.1, "t_stat_vs_free": -0.5, "avg_reward": 5.0, "target_active_rate": 0.2},
    ]
    orig_len = len(sample_matrix)
    tables = build_phase2_summary_tables(
        sample_matrix,
        cmd_ids=["cmd_a", "cmd_b"],
        syn_ids=["s1", "s2"],
        summary_min_active=0.40,
        summary_min_tstat=0.0,
        summary_min_tstat_uplift=1.50,
    )
    assert len(sample_matrix) == orig_len
    assert len(tables["phase2_best_overall_combos_top25"]) == 1
    assert tables["phase2_best_overall_combos_top25"][0]["target_synergy"] == "s1"
    assert tables["phase2_best_overall_combos_top25"][0]["unfiltered_fallback"] is False
    assert len(tables["phase2_top_uplift_combos_top25"]) == 1
    assert tables["phase2_commander_best_synergies_top3"]["cmd_a"][0]["unfiltered_fallback"] is False
    assert tables["phase2_commander_best_synergies_top3"]["cmd_b"][0]["unfiltered_fallback"] is True
    checks += 1

    # 3. Verify CLI flags exposed & configs/mcgg_config.json defaults untouched
    syn_parser = build_syn_parser()
    syn_args = syn_parser.parse_args(["--no-prefer-best-model", "--summary-min-active", "0.5", "--summary-min-tstat", "0.2", "--summary-min-tstat-uplift", "1.8"])
    assert syn_args.prefer_best_model is False and syn_args.summary_min_active == 0.5 and syn_args.summary_min_tstat_uplift == 1.8
    lir_src = (project_root / "src" / "local_infer_runner.py").read_text(encoding="utf-8")
    assert "--self-play-max-prep-steps" in lir_src and "--bot-reroll-budget" in lir_src and "--prefer-best-model" in lir_src
    ov_src = (project_root / "src" / "overlay_advisor.py").read_text(encoding="utf-8")
    assert "--prefer-best-model" in ov_src and "resolve_default_onnx_path" in ov_src
    cfg_raw = json.loads((project_root / "configs" / "mcgg_config.json").read_text(encoding="utf-8"))
    assert cfg_raw["lobby_bots"]["self_play_max_prep_steps"] == 22
    assert cfg_raw["lobby_bots"]["bot_reroll_budget_per_round"] == 3
    checks += 1

    return {
        "status": "passed",
        "checks": checks,
        "default_self_play_max_prep_steps": 22,
        "default_bot_reroll_budget_per_round": 3,
    }
