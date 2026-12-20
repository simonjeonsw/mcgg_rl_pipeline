> **Current Release:** `v3.1.0` (Remediation & Hardening Complete) | **Canonical Schema:** `v3.0.0` (`obs_n=1759`, `action_n=65`, `37` Commanders, `914` Shared Pool) | **Verification:** `32/32` Suites (`verification/verify_pipeline.py`, incl. `verify_v310_remediation_integrity`) | **Safety Guard:** `src/cv_stub_and_guard.py` unmodified (`advisory_only=True`).

# Magic Chess: Go Go (MCGG) RL Assistant & Simulation Pipeline — 아키텍처, 현황 및 객관적 평가 보고서 (v2.8.2a)

> **작성 기준:** `<project_root>` 실제 구현 코드(`v2.8.2a` Exact-Spatial Training + Strict Verification Attestation: 37명 지휘관 + 17종 전용 아이템, `235 XP` 경제 패리티, 물리/마법 공격력·아이템 완전 분리, 서브틱 ASPD 누적기, `195/212` 활성 Go Go Cards, 이중 관측 스키마 `v2.6.3: 1712` / `v3.0.0: 1759`, 100% 정확 공간 전투 학습 + 빠른 전투 코드 레벨 보정 게이트, 자체 증명 `verify_report.json` + 무스킵/이중 ONNX 패리티 강제, 지휘관 층화 평가 + 불확실성 텔레메트리 + 엄격 `auto` 게이트(`0.0`/`0.45`) + Live CV 희소 벤치/실제 카드 ID 1,759차원 0.0 오차 일치), 마스터 DB, 및 `verification/verify_pipeline.py` (**23/23 Suites Exit Code `0`**) 기준

---

## 1. 프로젝트 개요 및 안전 경계 (Safety & Design Principles)

* **목적:** Magic Chess: Go Go(MCGG)의 실제 규칙과 데이터를 기반으로 Google Colab에서 강화학습(`MaskablePPO` + BC Warm-Start + Multi-Checkpoint Self-Play) 에이전트를 학습시키고, 로컬에서는 게임 프로세스 메모리/바이너리를 건드리지 않는 **읽기 전용 어드바이저(실시간 추천 HUD 오버레이)**로 활용하는 End-to-End 파이프라인 구축.
* **엄격한 안전 경계:**
  * 게임 클라이언트 바이너리(`.dll`, `.exe`, `.unity3d`) 역분석·언패킹·후킹·메모리 읽기 절대 금지.
  * 마우스/키보드 자동 입력 금지(`advisory_only=True`: 추천 행동 텍스트/ID만 표시, `src/cv_stub_and_guard.py`의 `SafetyPolicy`로 강제 — `src/cv_stub_and_guard.py` 수정 금지).
  * 모든 밸런스 수치·게이트 마진·해석 전투 파라미터·경로 정규화 규칙은 코드에 하드코딩하지 않고 `configs/mcgg_config.json` 및 `db/`에서 로드.
  * 동결 스키마/불변식: `project_version = "2.8.3"`, `schema_version = "2.6.3"`, `obs_schema_version = "2.6.3"` → `obs_n = 1712` / `"3.0.0"` → `obs_n = 1759`, `action_n = 65`, 총 공유 풀 불변식 `sum(pool_remaining) + held - minted_clone_copies == 914`.

---

## 2. 시스템 구성 (파일별 최신 현황, v2.8.2a)

### A. 데이터베이스 (`db/`) & 설정 (`configs/`)
* **`configs/mcgg_config.json`**: `project_version = "2.8.3"`, 전체 규칙, 피처 플래그, **37명 지휘관** 파라미터(``(removed)`` 21명 분리), **17종 전용 아이템**, **정밀 보정된 212장 Go Go Card 카탈로그**(`sim_enabled=195/212`, `purest_power_ii=0.15` 큐레이션, `glittering_jewels_i=5`, 28종 지정 크리스탈 Badge/Blessing, 36장 지휘관 게이트 카드, 유한 `Payday`), `level_xp_thresholds` (`1:0..10:235`) ↔ `upgrade_gold_cost_by_level` 완전 일치, 물리/마법 ATK·아이템 완전 분리, `training.{bc_gate_margin: 0.0, self_play_gate_margin: 0.45, episode_step_margin: 4}`, `combat.max_round_tiebreak`, `lobby_bots.fast_combat` (기본 `fast_bot_vs_bot_combat = false`, `calibration.{0.15, 0.75, 0.08, min_speedup: 1.25}`) 및 `db_path_normalization` 규칙 저장.
* **`configs/meta_comps.json`**: 시즌 8 메타 덱 10종 (`MetaCompBot`과 실시간 오버레이 목표 덱 가이드 공유).
* **`configs/cv_rois.json`**: 화면 해상도 비율 기반 ROI 좌표, `matching.card_title_match_threshold (0.68)`, `matching.card_ambiguous_margin (0.05)` 및 창 타이틀 키워드 (중복 키 제거, 상대 경로).
* **`db/`**: `units_db.json`(53유닛, 52/52 비-Alpha 1/2/3★ + 53/53 마나, OCR `"0/0"` 완전 제거), `synergies_db.json`(20종, 상대 `icon_path`), `commanders_db.json`(37명, 상대 `source_image`), `emblems_db.json`(7종), `cards_db.json`(212장), `items_db.json`(155건), `shop_odds.csv`, `encyclopedia_rules.yaml`. **모든 JSON/CSV에서 OS 절대경로 0건.**

### B. 시뮬레이션, 전투 & RL 엔진 (`src/`)
* **`src/config_loader.py` & `src/rl_utils.py`**: `get_fast_bot_combat()` (`False` 기본값), 필수 `rewards` 및 `lobby_bots.fast_combat.calibration` 키 엄격 검증, 그리고 torch-free 유틸리티(`SUPPORTED_OBS_SCHEMAS`, `compute_fast_combat_config_fingerprint`, `assert_fast_combat_calibrated`, `collect_skipped_suites`, `evaluate_verify_enforcement`, `compute_commander_uncertainty_stats`, `resolve_commander_pool`, `resolve_max_episode_steps`, `write/assert_verify_ok_marker`, `resolve_baseline_relative_gate`, `compute_baseline_cache_key`, `_build_lr_schedule`, `_split_bc_train_val_indices`, `inspect_teacher_privileged_step`).
* **`src/state_schema.py`**: 이중 동결 관측 스키마(`2.6.3`→`1712`, `3.0.0`→`1759`: 37지휘관 + 2×12 카드 오퍼 + 7엠블럼), `resolve_obs_schema_for_onnx`, `action_n = 65`, `legal_action_mask`, `select_optimal_item_target`, `apply_team_formation`.
* **`src/sim_env.py`**: 8인 공유 풀(`914`장 보존 + 4G/5G 3★ 미러 클론 오버플로우 추적), 엄격한 `rewards[...]` 읽기, `combat.max_round_tiebreak` (`optimistic`/`pessimistic`), `resolve_commander_pool` 기반 스키마 안전 샘플링, 본인 3★ 상점 개인 제외.
* **`src/combat_sim.py`**: `7×6` 충돌 없는 공간 틱(`0.5s`) 전투, **물리(`physical_atk`) vs 마법(`magic_atk`) 공격력 및 스킬 피해 타입 완전 분리**, **연속 서브틱 공격 누적기(`attack_accum`, `max_attacks_per_tick=6`)**, `DEF/(DEF+120)`, `>= 20.0s` 오버타임 가속 + 치유 50% 감쇠, 포커스 파이어, 4대 코어 아이템 패시브, `angela`/`freya`/`miya`/`odette`/`lukas`/`kagura` 포함 37지휘관 전투 훅.
* **`src/commander_engine.py` & `src/card_engine.py`**: 37명 전 지휘관(액티브 16 + 패시브 21) 및 212장 Go Go Card(`195`장 활성, `score_card_offer`) 생명주기 관리.
* **`src/lobby_bots.py` & `src/meta_comps.py`**: EconomyBot + MetaCompBot + ONNX Self-Play 봇 혼합 로비; `fast_combat` 해석 상수 config화 및 기본 `exact spatial` 강제.
* **`src/train_ppo.py`**: `SlotSharedMCGGExtractor`(LayerNorm + 점유 마스킹 + ReLU), 분리형 Actor/Critic 추출기, 실험용 `--fast-bot-combat` 코드 레벨 보정 게이트(`assert_fast_combat_calibrated`, 우회 시 `--allow-uncalibrated-fast-combat`), 층화 37지휘관 BC(`--bc-episodes 1110`, `teacher_observability_report`), 베이스라인 상대 `auto` 품질 게이트(`baseline_cache.json` 캐싱), 지휘관 층화 주기 평가(`37`판) 및 최종 중재(`--final-eval-episodes 111`, `worst_commander_avg_place` + `per_commander_n`/`per_commander_se`/`worst_commander_noise_floor` 기록), 멀티 체크포인트 Self-Play 풀(`pool_size=4`), `project_version`/`git_commit` 내장 `opset 17` ONNX export.
* **`scripts/calibrate_fast_combat.py` & `scripts/normalize_db_paths.py`**: 오프라인 300판 정확전투 vs 빠른전투 통계 보정(95% CI + 2-표본 KS + `speedup_ok` + `config_fingerprint`) 및 config 기반 경로 정규화기.

### C. 로컬 추론, 실시간 CV & 오버레이 (`src/`)
* **`src/live_advisory.py`**: `[torch-free]` 보호된 `parse_cv_observation_stub()`을 우선 호출한 뒤 검증된 `card_catalog` ID·`current_card_rarity`·`emblem_id`를 `GameState`에 주입(`enrich_cv_game_state`), `v3.0.0` 1,759차원 시뮬레이터 대비 `0.0` 오차 일치 달성 및 `low_card_ocr` 시 1-Step Lookahead 우회(`recommend_action_for_state`).
* **`src/local_infer_runner.py` & `src/synergy_experiment.py`**: `--obs-schema-version` 지원 + ONNX 자동감지, 1-Step Lookahead + 3중 게이트 신뢰도 시너지 프라이어, 2-Stage CRN 병렬 시너지 실험기.
* **`src/cv_adapter.py`, `src/overlay_advisor.py`, `src/replay_extractor.py`**: 희소 8슬롯 물리 벤치 보존, 모호성 방어 카드 ID 매칭(`match_card_offer`), 헤드리스 `cv2` 안전 가드, 53유닛/20시너지 매칭, 라운드 OCR, 연결요소 1★/2★/3★ 판별, Win32 클릭스루(`F8`) HUD 오버레이(`[LOW CV CONF]` + `[LOW CARD OCR]` 게이트, 37지휘관 선택기, `--obs-schema-version` 지원), 오프라인 리플레이 추출기(`enrich_cv_game_state` 통합).
* **`verification/verify_pipeline.py`**: **23개 스위트** 통합 검증 (`checkpoints/verify_report.json` 자체 증명, `--require-rl-deps`, `--strict-skips`, `"2.6.3"`/`"3.0.0"` 양쪽 PyTorch/ONNX `opset 17` 패리티 루프, 체크포인트/학습 텔레메트리 비의존).

---

## 3. 실전 게임 적용 워크플로우 (End-to-End Blueprint, v2.8.2a / v3.0.0)

```text
[1. Offline Data & Rules]
  db/ (53 Heroes, 20 Synergies, 37 Commanders, 7 Emblems, 212 Cards, 155 Items — 0 absolute paths)
  configs/ (mcgg_config.json [v2.8.2a], meta_comps.json, cv_rois.json)
                                   │
                                   ▼
[2. Colab GPU RL Training (colab_bootstrap.ipynb — 100% Exact Spatial + Strict Zero-Skip Attestation)]
  MCGGSimEnv (obs_schema_version="3.0.0" -> obs=1759, act=65, 914 pool, 37 Commanders)
    ──▶ Verify Cell (23/23 --require-rl-deps --strict-skips -> verify_report.json + attested .verify_ok.json)
    ──▶ Stage 1: Stratified MetaHybrid BC (1110 ep = 37×30) ──▶ auto BC Gate (GreedyEcon + 0.0)
                 ──▶ 120k Actor-Freeze + Cosine MaskablePPO (1.8M steps, 100% exact spatial combat,
                     --eval-episodes 37, --final-eval-episodes 111)
    ──▶ Stage 2: Multi-Checkpoint Self-Play League (+800k steps, 100% exact spatial combat, pool=4,
                 --self-play-min-avg-place auto [SmartReroll - 0.45], --aux-reward-scale-end 0.25,
                 --final-eval-episodes 111, --auto-unassign)
    ──▶ checkpoints/best/ppo_mcgg_best.onnx (metadata_props: project_version + git_commit)
                                   │
                                   ▼
[3. Post-Training Validation (20-30 eps/cmd) & Local Advisory-Only Live HUD (launch_advisor.bat)]
  local_infer_runner --benchmark-commanders --episodes-per-commander 30 (worst_commander <= 3.80 KPI 최종 검증)
  synergy_experiment.py (CRN Commander×Synergy) ──▶ checkpoints/synergy_experiment.json
  Live Game Screen ──▶ cv_adapter.py (Sparse 8-Slot Bench + Card Catalog ID Disambiguation)
                   ──▶ live_advisory.py ──▶ cv_stub_and_guard.py (advisory_only=True)
                   ──▶ recommend_action_for_state (ONNX auto-schema + Lookahead + LOW CARD OCR guard)
                   ──▶ overlay_advisor.py (Win32 Click-Through HUD + [LOW CV CONF] / [LOW CARD OCR])
```

---

## 4. 객관적 완성도 평가 및 정직한 Sim-to-Real 한계 (v2.8.2a)

| 영역 | 구현 및 검증 상태 | 남은 근사 / 보완 과제 |
| :--- | :--- | :--- |
| **정적 게임 DB (`db/`, `configs/`)** | 53유닛(52/52 1/2/3★ + 53/53 마나, OCR `"0/0"` 제거), 20시너지, **37지휘관**, **17전용아이템**, 7엠블럼, 212카드(`195` 활성), 155아이템, 시즌 8 메타 덱 10종 구축 완료. OS 절대경로 0건. | 공식 밸런스 패치 발생 시 `scripts/sync_*.py` 재실행 필요. |
| **경제·풀·지휘관·카드 (`sim_env`, `commander_engine`, `card_engine`)** | `235 XP` 경제 패리티, 914 공유풀 + 4G/5G 미러 오버플로우, 본인 3★ 상점 제외, **37명 전 지휘관** 훅 검증, `195/212` 활성 카드 + `score_card_offer`. | `212`장 중 `17`장 특수/비로스터 카드는 `sim_enabled=false`; `v3.0.0`은 2×12 카드 오퍼 피처·7엠블럼·37지휘관을 직접 인코딩하되 개별 영웅/시너지 타깃 세부 효과는 요약 피처 사용 (`teacher_observability_report`로 진단). |
| **전투 시뮬레이션 (`combat_sim.py`)** | `7×6` 공간 틱, 물/마 공격력·스킬 피해 타입 분리, 연속 서브틱 ASPD 누적기, `DEF/(DEF+120)`, `>=20s` 오버타임, 포커스 파이어, 4대 코어 아이템 패시브, 22+ 메커니즘 검증. | 53유닛 개별 투사체/범위 기하 대신 파라미터화 스킬 템플릿 + `0.5s` 이동 그리드 근사. 빠른 봇전은 통계 보정 불합격(`passed=false`)으로 실험 전용 격리. |
| **학습·평가·증명 (`train_ppo`, `rl_utils`, `verify_pipeline`, `calibrate_fast_combat`)** | Colab 무스킵 자체 증명(`verify_report.json` + `.verify_ok.json`), 이중 스키마(`1712`/`1759`) ONNX 패리티, 100% 정확 공간 전투 Stage 1/2, 빠른 전투 코드 레벨 보정 게이트, 베이스라인 상대 `auto` 품질 게이트, 지휘관 층화 평가 + `per_commander_se`/`worst_commander_noise_floor` 텔레메트리 완비. | 111판(지휘관당 3판)은 `SE ~ 1.2`로 지휘관별 KPI 검증에 부족하므로 `v3.0.0` 학습 완료 후 **지휘관당 20~30판** 오프라인 지휘관 벤치마크 CLI로 최종 `worst_commander <= 3.80` KPI 검증 및 `requirements-colab.txt` 버전 고정 필요. |
| **실시간 CV & 오버레이 (`cv_adapter`, `overlay_advisor`, `replay_extractor`)** | 희소 8슬롯 벤치 보존, `card_catalog` 모호성 방어 매칭, `v3.0.0` 1,759차원 시뮬레이터 대비 `0.0` 오차 일치, 53유닛/20시너지 매칭, 라운드 OCR, 1★/2★/3★ 판별, `[LOW CV CONF]` + `[LOW CARD OCR]` 게이트, ONNX 스키마 자동감지, 클릭스루 HUD, 오프라인 리플레이 추출기 검증. | 다양한 해상도/DPI/스킨 환경에서의 실전 인게임 스트레스 테스트 필요. |

---

## 5. 참고: 역사적 v2.7.5~v2.7.6 Ablation 실측 (구형 `v2.7.1` 21지휘관 ONNX 기준)

> *참고: 아래 표는 `v2.8.0` 37지휘관/`235 XP` 개편 이전의 레거시 `v2.7.1` ONNX (`obs_n=1712`) 실측 기록입니다. 신규 `v3.0.0` (`obs_n=1759`) Colab 학습 완료 후 37지휘관 기준으로 재측정합니다.*

| 설정 (`seed=5000..5029`, 21명 × 30판 = 630판/런) | AvgPlace | Top4% | Win1% | Avg2★ | Avg3★ | AvgRew |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **v2.7.5 Run A: Base (`k=1, prior=0.0`)** | 2.662 | 84.1% | 31.9% | 9.15 | 0.078 | +26.668 |
| **v2.7.5 Run B: LA Only (`k=3, m=0.65`)** | 2.622 | **85.4%** | 30.5% | 9.54 | **0.143** | +27.660 |
| **v2.7.5 Run C: LA+Gated (`k=3, m=0.65, p=0.55`)** | **2.618** | 84.6% | **32.1%** | **9.63** | 0.141 | **+27.751** |
| **v2.7.6 Run D: LA Only (`k=3, m=0.50`)** | 2.659 | 84.0% | 31.6% | 9.47 | 0.110 | +27.135 |
