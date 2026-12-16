# MCGG RL Pipeline v2.6.9 (Clean-Experiment Single-Teacher Episode-Split AdamW BC + Freeze-Aligned Cosine LR + Same-Seed 50-Ep Arbitration) — System Audit & Training Readiness

> Purpose: Provide an unfiltered, verified engineering summary of the **v2.6.9** (`schema_version = "2.6.3"`, `obs_n=1712`, `action_n=65` unchanged) simulator, 21 Commanders, Fire/Water Battle Spells, 7 Emblems, exact Magic Crystal rules, live CV/overlay, offline passive replay trajectory extractor (`src/replay_extractor.py`), and clean-experiment BC→PPO training pipeline.

---

## 1. Verified Subsystems in v2.6.9

| Subsystem | Implementation Status | Verified Invariants |
| :--- | :--- | :--- |
| **Economy, Leveling & 8-Player Parity** | Starting Lv.3 (`xp=4`), 2G start, starting units (`2×2G + 1×1G`), base income `5G`, interest (`+2/10G`, cap `4G`), win/loss streaks (`3/4/5+ -> +1/+2/+3G`), victory `+1G`, auto-XP `+2/round`, 100% exact unit sell refund (`sell_refund_full_cost=true`), exact Round-1 XP/Gold parity, economy-bot & bot-vs-bot commander/crystal/synergy parity | `bot.xp == agent.xp == 4` at Round 1; 60-ep symmetric lobby `AvgPlace=4.817`, `1st=11.7%`; zero hardcoded balance constants |
| **Shared Pool & Data Integrity** | 53 heroes with official display names and 21 commanders (incl. `Ling`). 52/52 non-Alpha heroes have verified 1★/2★/3★ stats, 53/53 have real `initial_mana / mana_cap`, `Front Row = 36 DEF` / `Back Row = 24 DEF`, `shop_rollable=false` isolates 7G `Alpha` to `SPECTRE` ladder | Full 21-commander episode stress test: **0 pool leaks (`914/914`)**; `atk >= 50` & `mana_cap <= 150` (non-Kimmy) across all star tiers |
| **All 21 Commanders (`commander_engine.py`)** | 10 Active via unified `USE_COMMANDER_SKILL` (`action=64`): `Aamon`, `Alice` (exact charges `[1,5,12]`), `Dyrroth`, `Franco`, `Gusion`, `Harley`, `Lunox`, `Minotaur`, `Paquito`, `Vale`. 11 Passive/Combat: `Chou`, `Guinevere`, `Kagura`, `Lancelot`, `Layla`, `Ling` (PvP win-only stacking, skips Creep/losses), `Moskov`, `Nana`, `Ruby` (Cloak+Scythe), `Valir` (II-3 double card + rarity EXP), `Wanwan` | All 21 verified across combat & full-episode pool conservation; `allow_on_creep=false` for `Ling`/`Franco`/`Wanwan` |
| **Battle Spells, Emblems & Magic Crystals** | Shared match element (`fire`/`water`) rolled per game; `I-1` Creep grants 1-of-3 Battle Spells auto-upgrading in Stage II (`round >= 5`) with full Water team auras (`team_aspd_aura_mult`, `team_shield_pct`); `exclusive_items` mapped via `obs_archetype_id` into `item_bag` obs (no RL blind spot). Stage II/III/IV Choice Magic Crystals (`[5, 12, 19]`, no IV-3 double-grant) use `crystal_offer_source="target_unit"` (up to 2 eligible unit synergies + 1 random) strictly excluding `mistbender`/`shadeweaver`/`frostrider`/`scavenger`/`phasewarper`. All 7 Emblems in `db/emblems_db.json` & `combat_sim.py` | `battle_spell_obs_distinct_verified=true`, `water_battle_spell_team_aura_verified=true`, `crystal_exclusion_verified=true` |
| **Parameterized Combat & Ultra-Synergies** | All 20 synergies driven by config `tier_modifiers` + `special_mechanics` (incl. `10-FAIRY TAIL` elemental rain, `10-Starbelle` 3-beam sweep, all 6 `Titan` Super Mecha unit traits, `Phasewarper`/`Echomancer`/`Frostrider`/`Mistbender` exact rules) | Collision-free 7×6 grid; 22 distinct combat mechanics verified in `verify_pipeline.py` |
| **RL Representation, Anti-Forgetting BC→PPO, Auto-HW & Quality Gates** | `obs_n = 1712`, `action_n = 65`; **`SlotSharedMCGGExtractor` with `nn.LayerNorm` (8 blocks) + Occupancy-Masked Pooling (`mask_empty_slots=True`, zeroing empty-slot LayerNorm bias leakage across `mean`/`amax`/`slot_proj`) + `"activation_fn": nn.ReLU`**; **Decoupled Actor/Critic Feature Extractors (`--no-share-features-extractor`, default `False`)** initialized from BC-pretrained `pi_features_extractor`; **v2.6.9 Clean-Experiment BC**: single-source-of-truth `_heuristic_fallback_action` for `greedy_economy`, default consistent single teacher `smart_reroll` (plus optional `--bc-filter-top-placement` Filtered BC), deterministic **episode-level train/val split (`--bc-val-ratio 0.1`, zero trajectory leakage)**, **`AdamW` (`--bc-weight-decay 1e-4`)**, best-val actor weight restoration before critic warm-up, `train_category_accuracies` + `val_category_accuracies`, Pre-PPO BC Quality Gate (`--bc-min-avg-place 5.5`) with `_maybe_unassign_colab` compute-leak guard; **Freeze-Aligned Cosine LR Schedule** (holds `base_lr` during `actor_freeze_steps`, decays `base_lr -> 0.1*base_lr` over unfrozen phase) & freeze-aware periodic eval skip; **Same-Seed 50-Episode Final Arbitration (`base_seed=5000`)** for `best/`; **Self-Play Quality Gate (`--self-play-min-avg-place 4.8`)** | `best_eval_50_episodes`, `bc_warmstart` (`best_val_loss`/`acc`, `train`/`val_category_accuracies`, `episodes_kept`/`collected`), `lr_freeze_frac`, `skipped_frozen_evals`, and `baseline_comparison_50_episodes` logged to `train_metrics.json`; occupancy masking, episode split, freeze-aligned LR & ONNX `opset 17` logit parity `<= 1e-4` verified in `verify_pipeline.py` |
| **Offline Passive Replay Extractor (`replay_extractor.py`)** | Strictly offline, `SafetyPolicy(advisory_only=True)` passive video (`.mp4`) & frame-directory trajectory extractor reusing `MCGGCVAdapter`, `LiveGameTracker`, `encode_observation`, and `legal_action_mask`; deterministic state-diff action inference (`0..64`: card pick/reroll, buy shop, reroll shop, buy XP, deploy/sell bench, sell/recall board, combat `END_PREP`), strict legality & confidence validation, JSONL + match summary JSON + `--output-bc-npz` export compatible with `train_ppo.py --bc-replay-npz` | State-diff inference + `.jsonl` / summary JSON / `.npz` export + `_load_bc_replay_npz` round-trip verified in `verify_pipeline.py` |
| **Live CV Adapter & Overlay HUD** | `cv_adapter.py`: 53/53 synergy icons, `13/13` `round_pill` OCR, `PREP`/`COMBAT`/`GO_GO_BOX` modes, connected-component 1★/2★/3★ star pip detector (verified on real 1★/2★/3★ frames), repaired `--calibrate-stars` CLI, `commander_skill_button` readiness hint, `GO_GO_BOX` board retention. `overlay_advisor.py`: Win32 click-through (`F8`), Commander selector, `[CMD READY]` tag, `GO GO BOX — SELECT REWARD` banner, `[ITEM PICK]` banner | Verified on real screenshots (`24/24` 1★, `Angela=2★`, `Cici=3★`, `GO_GO_BOX`, `test_01` equipment popup, `test_10` bench persistence) |

---

## 2. What Remains Approximated vs. Real MCGG (Honest Scope)

1. **212 Individual Go Go Cards vs. 6 Archetypes:** All 212 cards in `db/cards_db.json` map into 6 archetypes (`economy`, `exp_or_capacity`, `equipment`, `hero_recruit`, `synergy`, `combat_buff`) scaled by Blue/Purple/Orange rarity (`1.0× / 1.35× / 1.75×`). Card-specific conditional build-around triggers are represented by their archetype effects.
2. **Exact Skill Geometry & Individual Item Actives:** 53 heroes use 6 parameterized skill templates (`single_burst`, `aoe_dmg`, `shield`, `heal`, `atk_buff`, `cc_burst`) on a `0.5s` tick grid rather than frame-accurate projectile travel or stasis actives.
3. **Pre-Match Commander Emblems:** All 7 Emblems are parameterized in `db/emblems_db.json`, `mcgg_config.json`, and `combat_sim.py` (`player_emblem_cfg`), but intentionally omitted from `obs_n` during RL training since Emblems are fixed pre-match and symmetric across all 8 players.

---

## 3. Verified v2.6.9 Benchmarks (`verify_pipeline.py` Exit Code `0`)

- **Command:** `python verification/verify_pipeline.py --project-root "<project_root>"` → **Exit Code `0`**
- **Dimensions:** `schema_version = "2.6.3"` (unchanged) | `obs_n = 1712` | `action_n = 65` | `pool_total_conserved = 914`

| Policy (30 Episodes, Mixed Lobby `smart_bot_ratio=0.6`, 21 Commanders) | Avg Placement | Top-4% | 1st% | Avg 3★ | Avg 2★ | Avg Round | Avg Wins | Avg Reward |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `RandomMaskedPolicy` | 7.933 | 0.0% | 0.0% | 0.000 | 0.267 | 13.43 | 3.13 | -15.007 |
| `GreedyEconomyMergeBaseline` | 4.400 | 56.7% | 10.0% | 0.000 | 6.300 | 20.67 | 11.37 | 13.158 |
| `SmartRerollMergeBaseline` | **3.833** | **66.7%** | **23.3%** | **1.033** | **12.567** | **21.57** | **11.97** | **26.188** |

- **60-Episode True 8-Way Symmetry Test (`SmartReroll` vs 7 `SmartReroll` bots, `smart_bot_ratio=1.0`):**
  - `AvgPlace = 4.817` | `Top4 = 43.3%` | `1st = 11.7%` | `Avg3★ = 0.850` (consistent with 8-player theoretical `4.50 / 50.0% / 12.5%`).

---

## 4. Ready-to-Execute Colab Training & Recovery Sequence (v2.6.9)

1. **Instant Recovery / Eval-Only (Colab Cell 1b — export ONNX & 50-ep `train_metrics.json` for an existing `.zip` without retraining):**
   `python -m src.train_ppo --project-root "$DRIVE_ROOT" --eval-only --checkpoint "$DRIVE_ROOT/checkpoints/ppo_mcgg.zip"`
2. **Stage 1 (Colab L4/A100 GPU — Hands-Free Auto-Archive + Decoupled Occupancy-Masked LayerNorm/ReLU + Single-Teacher `smart_reroll` Episode-Split AdamW BC 600-ep + Pre-PPO Gate + 100k Actor-Freeze + Freeze-Aligned Cosine PPO + Same-Seed 50-Ep Best Arbitration via `colab_bootstrap.ipynb` Cell 2):**
   `python -m src.train_ppo --project-root "$DRIVE_ROOT" --timesteps 1000000 --checkpoint-freq 50000 --eval-freq 100000 --eval-episodes 30 --no-share-features-extractor --bc-teacher smart_reroll --bc-episodes 600 --bc-epochs 25 --bc-critic-epochs 12 --bc-val-ratio 0.1 --bc-weight-decay 1e-4 --bc-end-prep-weight 1.0 --bc-min-avg-place 5.5 --actor-freeze-steps 100000 --lr 8e-5 --lr-schedule cosine --clip-range 0.15 --ent-coef 0.005 --target-kl 0.015 --n-epochs 4 --obs-noise 0.01 --device auto --auto-hw --seed 42`
3. **Stage 2 (Iterative ONNX Self-Play, `+500,000` steps resuming directly from Stage 1 peak `best/ppo_mcgg_best.zip` guarded by `--self-play-min-avg-place 4.8` via `colab_bootstrap.ipynb` Cell 3):**
   `python -m src.train_ppo --project-root "$DRIVE_ROOT" --resume --resume-checkpoint "$DRIVE_ROOT/checkpoints/best/ppo_mcgg_best.zip" --timesteps 500000 --checkpoint-freq 50000 --eval-freq 100000 --eval-episodes 20 --self-play-model "$DRIVE_ROOT/checkpoints/best/ppo_mcgg_best.onnx" --self-play-ratio 0.5 --self-play-refresh-freq 100000 --self-play-min-avg-place 4.8 --lr 5e-5 --lr-schedule cosine --clip-range 0.15 --ent-coef 0.005 --target-kl 0.015 --n-epochs 4 --obs-noise 0.01 --device auto --auto-hw --auto-unassign --seed 42`
4. **Offline Replay Video Extraction (optional local BC data augmentation):**
   `python -m src.replay_extractor --video path/to/match.mp4 --sample-fps 2.0 --output-jsonl data/replay_traces/match1.jsonl --output-bc-npz data/replay_traces/match1_bc.npz`
5. **Local Advisory Overlay:** Copy `checkpoints/best/ppo_mcgg_best.onnx` (as `ppo_mcgg.onnx`, `obs_n=1712`, `action_n=65`) into `<project_root>\checkpoints\` and launch `launch_advisor.bat` (`python -m src.overlay_advisor`).
