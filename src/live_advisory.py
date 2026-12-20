"""Torch-free live CV enrichment and state-based advisory inference adapter.

Sits cleanly outside the immutable `src/cv_stub_and_guard.py`:
  1. Always parses `raw_obs` through protected `parse_cv_observation_stub()` first
     (enforcing `SafetyPolicy(advisory_only=True)`).
  2. Enriches the parsed `GameState` with validated real `card_catalog` IDs (from
     `raw_obs["card_offer_ids"]`), inferred `current_card_rarity`, and `emblem_id`
     so `v3.0.0` (`obs_n=1759`) receives true 12-dim card offer features and 7-dim
     emblem features under canonical `v3.0.0` (`obs_n=1759`, 37 commanders).
  3. Flags `low_card_ocr` whenever a card-selection screen has missing, ambiguous,
     or low-confidence card IDs — never inventing a false ID and bypassing 1-step
     lookahead safely.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from src.config_loader import MCGGConfig
from src.cv_stub_and_guard import (
    DEFAULT_SAFETY_POLICY,
    SafetyPolicy,
    assert_advisory_only,
    parse_cv_observation_stub,
)
from src.local_infer_runner import (
    describe_action,
    load_commander_synergy_priors,
    select_action_with_lookahead,
    smart_reroll_merge_action,
)
from src.state_schema import (
    GameState,
    encode_observation,
    legal_action_mask,
    resolve_obs_schema_for_onnx,
)


def enrich_cv_game_state(
    raw_obs: Dict[str, Any],
    config: MCGGConfig,
    policy: SafetyPolicy = DEFAULT_SAFETY_POLICY,
    roi_cfg: Optional[Dict[str, Any]] = None,
) -> Tuple[GameState, Dict[str, Any]]:
    """Parse `raw_obs` via protected `parse_cv_observation_stub()` and enrich with validated v3.0.0 metadata.

    Returns `(enriched_state, enrichment_meta)` where `enrichment_meta` reports:
      - `card_offer_ids_resolved`: list of resolved real catalog IDs (or None per slot)
      - `card_offer_confidences`: list of float confidences per slot
      - `unresolved_slots`: list of card slot indices without a confident catalog ID
      - `low_card_ocr`: bool indicating ambiguous/low-confidence card OCR during card phase
    """
    assert_advisory_only(policy)
    state = parse_cv_observation_stub(raw_obs, config, policy=policy)

    # Preserve optional valid emblem_id for v3.0.0 observation parity
    raw_emblem = str(raw_obs.get("emblem_id", "") or "").strip()
    valid_emblems = {
        str(e["id"])
        for e in config.raw.get("emblem_archetypes", [])
        if isinstance(e, dict) and e.get("id")
    }
    if raw_emblem and raw_emblem in valid_emblems:
        state.emblem_id = raw_emblem

    # Preserve optional valid current_card_rarity
    raw_rarity = str(raw_obs.get("current_card_rarity", "") or "").strip().lower()
    if raw_rarity in ("blue", "purple", "orange"):
        state.current_card_rarity = raw_rarity

    matching_cfg = (roi_cfg or {}).get("matching", {}) if isinstance(roi_cfg, dict) else {}
    min_conf = float(matching_cfg.get("card_title_match_threshold", 0.68))

    catalog_by_id: Dict[str, Dict[str, Any]] = {
        str(c["id"]): c
        for c in config.raw.get("card_catalog", [])
        if isinstance(c, dict) and c.get("id")
    }
    valid_arch_keys = set(config.raw.get("card_effect_archetypes", {}).keys())

    raw_ids = raw_obs.get("card_offer_ids")
    raw_confs = raw_obs.get("card_offer_confidences")
    resolved_ids: List[Optional[str]] = []
    confs_out: List[float] = []
    unresolved_slots: List[int] = []
    low_card_ocr = False

    if state.card_phase_active:
        n_slots = max(len(state.card_offers), len(raw_ids) if isinstance(raw_ids, list) else 0)
        n_slots = min(2, n_slots)
        enriched_offers: List[str] = []
        inferred_rarities: List[str] = []

        for idx in range(n_slots):
            fallback_arch = (
                state.card_offers[idx]
                if idx < len(state.card_offers) and state.card_offers[idx] in valid_arch_keys
                else "combat_buff"
            )
            cand_id_raw = raw_ids[idx] if (isinstance(raw_ids, list) and idx < len(raw_ids)) else None
            cand_id = str(cand_id_raw).strip() if cand_id_raw is not None else ""
            if isinstance(raw_confs, list) and idx < len(raw_confs) and raw_confs[idx] is not None:
                cand_conf = float(raw_confs[idx])
            else:
                cand_conf = 1.0 if (cand_id and cand_id in catalog_by_id) else 0.0

            if cand_id and cand_id in catalog_by_id and cand_conf >= min_conf:
                enriched_offers.append(cand_id)
                resolved_ids.append(cand_id)
                confs_out.append(round(cand_conf, 4))
                c_rar = str(catalog_by_id[cand_id].get("rarity", "")).lower()
                if c_rar in ("blue", "purple", "orange"):
                    inferred_rarities.append(c_rar)
            else:
                # Never invent a false catalog ID: keep canonical archetype fallback & flag uncertainty
                enriched_offers.append(fallback_arch)
                resolved_ids.append(None)
                confs_out.append(round(cand_conf, 4))
                unresolved_slots.append(idx)
                low_card_ocr = True

        if enriched_offers:
            state.card_offers = enriched_offers
        if raw_rarity not in ("blue", "purple", "orange") and inferred_rarities:
            state.current_card_rarity = inferred_rarities[0]

    meta: Dict[str, Any] = {
        "card_offer_ids_resolved": resolved_ids,
        "card_offer_confidences": confs_out,
        "unresolved_slots": unresolved_slots,
        "low_card_ocr": bool(low_card_ocr),
        "emblem_id": state.emblem_id,
        "current_card_rarity": state.current_card_rarity,
    }
    return state, meta


def recommend_action_for_state(
    state: GameState,
    config: MCGGConfig,
    onnx_path: Optional[Path] = None,
    onnx_session: Optional[Any] = None,
    lookahead_k: int = 1,
    lookahead_margin: float = 0.50,
    synergy_prior_weight: float = 0.0,
    commander_synergy_priors: Optional[Dict[str, List[Dict[str, Any]]]] = None,
    prior_min_tstat: float = 1.50,
    prior_min_delta: float = 0.15,
    prior_min_active: float = 0.40,
    low_card_ocr: bool = False,
    policy: SafetyPolicy = DEFAULT_SAFETY_POLICY,
) -> Dict[str, Any]:
    """Run advisory-only inference directly on an enriched `GameState` (reusing ONNX + lookahead + priors)."""
    assert_advisory_only(policy)
    mask = legal_action_mask(state, config)
    obs_vec = encode_observation(state, config)

    # Bypass 1-step lookahead whenever card phase OCR is uncertain
    eff_lookahead_k = 1 if (state.card_phase_active and low_card_ocr) else max(1, int(lookahead_k))

    backend = "heuristic_fallback"
    chosen_action = smart_reroll_merge_action(state, mask, config)
    top_actions: List[Tuple[int, float]] = [(chosen_action, 1.0)]

    if onnx_session is not None or (onnx_path is not None and onnx_path.exists()):
        try:
            import numpy as np  # type: ignore

            sess = onnx_session
            if sess is None:
                import onnxruntime as ort  # type: ignore

                sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])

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
                    lookahead_k=eff_lookahead_k,
                    lookahead_margin=lookahead_margin,
                    synergy_prior_weight=synergy_prior_weight,
                    commander_synergy_priors=priors,
                )
                backend = (
                    "onnxruntime_lookahead"
                    if (eff_lookahead_k > 1 or synergy_prior_weight > 0.0)
                    else "onnxruntime"
                )
        except Exception as exc:
            logger.debug("live_advisory suppressed error: %s", exc)

    if backend == "heuristic_fallback":
        others = [i for i, m in enumerate(mask) if m == 1 and i != chosen_action][:2]
        top_actions = [(chosen_action, 1.0)] + [(idx, 0.0) for idx in others]

    return {
        "advisory_only": True,
        "backend": backend,
        "obs_schema_version": config.obs_schema_version,
        "obs_n": len(obs_vec),
        "low_card_ocr": bool(low_card_ocr),
        "effective_lookahead_k": eff_lookahead_k,
        "action_id": chosen_action,
        "recommendation": describe_action(chosen_action, state, config),
        "top_3_recommendations": [
            {
                "action_id": act_id,
                "recommendation": describe_action(act_id, state, config),
                "probability": round(prob, 4),
            }
            for act_id, prob in top_actions
        ],
    }


def recommend_action_enriched(
    raw_obs: Dict[str, Any],
    config: MCGGConfig,
    onnx_path: Optional[Path] = None,
    onnx_session: Optional[Any] = None,
    lookahead_k: int = 1,
    lookahead_margin: float = 0.50,
    synergy_prior_weight: float = 0.0,
    commander_synergy_priors: Optional[Dict[str, List[Dict[str, Any]]]] = None,
    prior_min_tstat: float = 1.50,
    prior_min_delta: float = 0.15,
    prior_min_active: float = 0.40,
    roi_cfg: Optional[Dict[str, Any]] = None,
    policy: SafetyPolicy = DEFAULT_SAFETY_POLICY,
) -> Dict[str, Any]:
    """Convenience wrapper: `enrich_cv_game_state` -> `recommend_action_for_state`."""
    state, meta = enrich_cv_game_state(raw_obs, config, policy=policy, roi_cfg=roi_cfg)
    rec = recommend_action_for_state(
        state=state,
        config=config,
        onnx_path=onnx_path,
        onnx_session=onnx_session,
        lookahead_k=lookahead_k,
        lookahead_margin=lookahead_margin,
        synergy_prior_weight=synergy_prior_weight,
        commander_synergy_priors=commander_synergy_priors,
        prior_min_tstat=prior_min_tstat,
        prior_min_delta=prior_min_delta,
        prior_min_active=prior_min_active,
        low_card_ocr=bool(meta["low_card_ocr"]),
        policy=policy,
    )
    rec["enrichment"] = meta
    return rec
