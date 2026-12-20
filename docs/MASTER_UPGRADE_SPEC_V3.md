> **Current Release:** `v3.1.0` (Remediation & Hardening Complete) | **Canonical Schema:** `v3.0.0` (`obs_n=1759`, `action_n=65`, `37` Commanders, `914` Shared Pool) | **Verification:** `32/32` Suites (`verification/verify_pipeline.py`, incl. `verify_v310_remediation_integrity`) | **Safety Guard:** `src/cv_stub_and_guard.py` unmodified (`advisory_only=True`).

# MCGG RL Pipeline — Master Engineering & Evolution Specification (v2.8.3 → v3.1.0)

## 0. Non-Negotiable Safety & Architectural Invariants

1. **Advisory-Only Boundary:** `src/cv_stub_and_guard.py` MUST NOT be modified. All inference and overlay paths enforce `SafetyPolicy(advisory_only=True)` with zero memory reading, DLL/binary unpacking, or synthetic mouse/keyboard input.
2. **Frozen External Contracts:**
   - Observation schemas: `"2.6.3"` (`obs_n == 1712`, 21 legacy commanders) and `"3.0.0"` (`obs_n == 1759`, 37 commanders + 2x12 Go Go Card offers + 7 emblems).
   - Action space: `action_n == 65` (unified `USE_COMMANDER_SKILL` at index `64`).
   - Shared pool conservation: `sum(pool_remaining.values()) + total_held_copies - total_minted_clone_copies == 914` and `0 <= pool_remaining[uid] <= pool_sizes_by_cost[cost]` at every step.
   - ONNX I/O contract: input `"obs"` (`float32[batch, obs_n]`), output `"action_logits"` (`float32[batch, 65]`), opset 17, max logit diff vs PyTorch `<= 1e-4`.
3. **Strict Parameterization Principle:** Every balance constant, feature normalization denominator, curriculum parameter, league gating rule, model architecture dimension, and CV smoothing threshold MUST be config-driven via `configs/mcgg_config.json` (and optional `configs/train_config.json` / `configs/cv_rois.json`) with clean registry/factory abstractions for full reusability.
4. **Verification Independence:** All test suites remain strictly independent of trained checkpoints or telemetry artifacts; no existing assertion may be weakened or removed.

---

## 1. Phase 1 (v2.8.3) — P0 Bug Fixes & Parameterized Foundations

### 1.1 Declarative v3.0.0 Go Go Card Offer Encoding (`src/state_schema.py`, `configs/mcgg_config.json`)
- **Defect:** `encode_observation()` currently queries nonexistent keys (`target_synergy`, `hero_modifiers`), leaving `cfeat[11]` permanently `0.0` across all `195/195` active cards, omitting `grant_specific_crystal_synergy` (28 cards), `grant_specific_unit_id` (12 cards), `mirror_clone_count`, `gold_per_round_bonus`, `random_gold_choices`, `commander_shield_gain`, and `synergy_modifier`, causing `32/195` cards to emit an all-zero `cfeat[3..11]` payload.
- **Specification:** Add `card_obs_encoding` to `configs/mcgg_config.json` and implement `encode_card_offer_features(cdef, state, syn_counts, copies_owned_map, config) -> List[float]` preserving exact length `12`:
  - `cfeat[0..2]`: rarity one-hot (`blue`, `purple`, `orange`).
  - `cfeat[3]`: expected total gold equivalent (`gold_gain + mean(random_gold_choices) + w_gpr * gold_per_round_bonus + temp_gold_per_round * temp_gold_rounds + w_int * max_interest_bonus`) normalized by `gold_norm` (`35.0`).
  - `cfeat[4]`: `exp_gain / exp_norm` (`40.0`).
  - `cfeat[5]`: `extra_capacity / cap_norm` (`2.0`).
  - `cfeat[6]`: `free_items / item_norm` (`3.0`).
  - `cfeat[7]`: `(free_crystals + (1.0 if grant_specific_crystal_synergy else 0.0)) / crystal_norm` (`2.0`).
  - `cfeat[8]`: `(free_heroes_count + specific_unit_weight + mirror_weight * mirror_clone_count) / hero_norm` (`4.0`).
  - `cfeat[9]`: weighted reroll value (`instant_free_rerolls + 3 * free_rerolls_per_round + 4 * reroll_cost_discount`) / `16.0`.
  - `cfeat[10]`: composite combat/survivability value (team buff percentages + weighted `synergy_modifier`/`hero_modifier` stats + `commander_shield_gain / 100.0` + `commander_heal / 40.0`) / `0.50`.
  - `cfeat[11]`: dynamic board-fit alignment `[0.0, 1.0]` computed against current `state.board`/`state.bench` for synergy-targeted and unit-targeted cards (`1.0` on threshold crossing, `0.75` on active `>=2`, `0.45` on `1`, `0.15` on unmatched targeted card, `0.0` on untargeted card).
- **Acceptance Test:** `0/195` `sim_enabled` cards have all-zero `cfeat[3..11]`; `cfeat[11]` strictly differentiates matching vs. non-matching board synergies; Live CV `sim_to_cv_v300_max_abs_diff == 0.0` remains unbroken.

### 1.2 Callback Reliability & Schema Isolation (`src/train_ppo.py`)
- Fix `AdaptiveCommanderCurriculumCallback`:
  - Track `_last_update_episodes` and update when `(self.total_episodes - self._last_update_episodes) >= self.update_every_episodes`.
  - Support parameterized `stat_mode` (`"window"` with `deque(maxlen=window_size)` or `"ema"` with `ema_alpha`).
  - Initialize commander IDs via `resolve_commander_pool(config)` to preserve `2.6.3` (21-commander) isolation.
- Replace silent `except Exception: pass` around `env_method(...)` in both `AdaptiveCommanderCurriculumCallback` and `AuxRewardAnnealCallback` with fail-loud error counting and explicit diagnostics.

### 1.3 Gated & Anchored PFSP Self-Play League (`src/rl_utils.py`, `src/train_ppo.py`)
- Implement torch-free `SelfPlayLeagueManager` managing `checkpoints/self_play_pool/league_manifest.json`:
  - Gate snapshot admission on `eval_avg_placement <= best_avg_placement + max_regression_margin` (config default `0.15`).
  - Permanently pin `best/ppo_mcgg_best.onnx` as an un-evictable anchor slot in the opponent pool.
  - Sample opponents via configurable PFSP mixture (`anchor_prob`, `latest_prob`, `historical_prob`).

### 1.4 Config Key Parity & Hygiene (`src/sim_env.py`, `configs/mcgg_config.json`, `docs/`)
- Fix Vexana key reads in `src/sim_env.py` to prioritize `bonus_box_picks_stages` and `gold_per_box_stage`.
- Remove dead commander keys (`hp_bonus_pct`, `atk_bonus_pct`, `aspd_per_round`) and unused `unspent_xp_bonus`.
- Align `lobby_bots.self_play_max_prep_steps` with `economy.max_prep_actions_per_round` (`22`, or inherit dynamically when `null`).
- Unify `project_version` across `configs/mcgg_config.json`, `colab_bootstrap.ipynb`, `src/train_ppo.py`, and `docs/`.

---

## 2. Phase 2 (v2.9.0) — 3-Track Evaluation, Long-Horizon Credit Assignment & Sim-to-Real Hardening

### 2.1 3-Track Evaluation Framework
- Parameterize `_evaluate_policy(..., opponent_profile, obs_occlusion_mode)`:
  - **Track 1 (`heuristic`):** 111-ep commander-stratified evaluation vs. exact-spatial heuristic lobby.
  - **Track 2 (`frozen_ai_league`):** 111-ep commander-stratified evaluation vs. 7 bots ALL powered by a frozen anchor ONNX (`--eval-self-play-anchor`). Expected parity baseline is `4.50` avg placement / `12.5%` 1st-place rate.
  - **Track 3 (`cv_occluded`):** 111-ep evaluation with `pool_remaining_norm` and opponent scouting channels deterministically neutralized (`0.5` / `0.0`), directly quantifying Sim-to-Real degradation.
- Support `--best-selection-metric heuristic|league|composite` and log normalized keys (`final_eval_summary`, `league_eval_summary`, `cv_occluded_eval_summary`) alongside legacy keys.

### 2.2 Long-Horizon Credit Assignment
- Externalize `gamma` (default `0.996`), `gae_lambda` (default `0.96`), `vf_coef`, `max_grad_norm`, and `discount_mode` (`"step"` | `"round_boundary"`) into `configs/mcgg_config.json["training"]`.
- Implement optional `RoundAwareMaskableRolloutBuffer` applying `prep_gamma = 1.0` on intra-round prep steps and `round_gamma = 0.96` on round-end transitions (`info["round_ended"] == True`), eliminating credit distortion from variable prep action counts.
- Default Stage 2 `aux_reward_scale_end` to `0.45` (configurable) to prevent mid-game 2-star tempo collapse.

### 2.3 Episode-Level CV Domain Randomization
- Add `training.cv_episode_dropout_prob` (default `0.35`) to `MCGGSimEnv`: on `reset()`, sample whether the entire episode operates in CV-occluded observation mode (neutralizing hidden pool counts and opponent scouting channels continuously), complementing step-level `structured_obs_dropout`.

---

## 3. Phase 3 (v3.0.1) — 4–7x Exact Throughput Acceleration & Modular Decomposition

### 3.1 Pre-Allocated NumPy Observation Encoder (`src/state_schema.py`)
- Add `encode_observation_np(state, config, out=None) -> np.ndarray` writing directly into a pre-allocated `float32[obs_n]` buffer using cached index/cost/pool arrays in `_get_cached_meta(config)`. Keep `encode_observation()` as a backward-compatible `.tolist()` wrapper with `0.0` numeric drift.

### 3.2 Native Exact-Spatial Combat Backend (`src/combat_sim_fast.py`)
- Introduce `spatial_combat.backend` (`"auto" | "numba" | "python"`).
- Keep `_build_actors()` in Python (preserving all 37 commanders, 20 synergies, 17 exclusive items, 4 item passives without duplication), serialize actors into fixed-size Structure-of-Arrays (SoA) NumPy buffers, and execute the 60-tick movement/targeting/sub-tick-ASPD/skill/overtime kernel in `@njit(cache=True, nogil=True)`.
- Enforce a bit-exact parity verification suite against the Python reference kernel using a shared pre-generated random buffer; fall back cleanly to `"python"` when `numba` is absent.

### 3.3 Batched ONNX Self-Play Rollouts (`src/lobby_bots.py`, `src/train_ppo.py`)
- Add optional `bot_policy_batch_fn(obs_batch: np.ndarray, mask_batch: np.ndarray) -> List[int]` to `LobbyManager`.
- Refactor `step_bots_prep` to advance all Self-Play bots sharing an ONNX session in lock-step round-robin batches `(K, obs_n)`, reducing ONNX Runtime invocation overhead by 3–4x per round.

### 3.4 Modular Codebase Refactoring
- Decompose `src/train_ppo.py` into `src/models/`, `src/training/callbacks.py`, `src/training/bc_pretrain.py`, `src/training/evaluator.py`, and `src/training/onnx_exporter.py` while keeping `src/train_ppo.py` as a backward-compatible CLI entry point and re-export facade.
- Decompose `verification/verify_pipeline.py` into `verification/suites/*.py` orchestrated by `verification/verify_pipeline.py` with identical CLI flags and `verify_report.json` schema.

---

## 4. Phase 4 (v3.1.0) — Entity-Transformer Policy & Live CV Temporal Stabilization

### 4.1 Parameterized Entity-Transformer & Pointer-Style Slot Policy (`src/models/entity_transformer.py`)
- Register `"slot_shared"` and `"entity_transformer"` in `EXTRACTOR_REGISTRY`, selectable via `configs/mcgg_config.json["model"]` and `--architecture`.
- Tokenize observations into 30 entity tokens (`5 Shop + 8 Bench + 14 Board + 2 Card Offers + 1 Global`) projected to `d_model` (default `128`) with a shared unit-identity projection (`53 -> 32`) across Shop/Bench/Board.
- Apply `num_layers` (default `2`) Pre-LN Transformer Encoder blocks (`nhead=4`, `d_ff=256`) using explicit ONNX-opset-17-safe Scaled Dot-Product Attention with additive empty-slot masking.
- Support optional `EntityPointerMaskablePolicy` routing discrete slot logits (`BUY_SHOP_i`, `DEPLOY/SELL_BENCH_j`, `RECALL/SELL_BOARD_k`, `PICK_CARD_0/1`) directly from their corresponding entity tokens while preserving the exact `(batch, obs_n) -> (batch, 65)` ONNX contract.

### 4.2 Live CV Temporal Smoothing & Auto-Commander Hint (`src/cv_adapter.py`, `configs/cv_rois.json`)
- Add `configs/cv_rois.json["temporal_smoothing"]` (`scalar_window_frames=3`, `card_confirm_frames=2`) into `LiveGameTracker` using median/majority voting for `gold`, `hp`, `level`, and `round_num` (flushed automatically on confirmed round advancement) to suppress single-frame OCR spikes and false `[LOW CV CONF]`/`[LOW CARD OCR]` flickers.
