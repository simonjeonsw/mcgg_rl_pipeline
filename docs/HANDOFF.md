# MCGG RL Pipeline — 차기 세션/AI 인수인계 문서 (Handoff Guide, v2.8.2 Pre-Launch Hardening & Live CV v3.0 Integrity)

> **프로젝트 루트:** `<project_root>` (이식형 상대 경로 전면 적용 — `configs/*.json` 및 `db/*.json` 내 절대경로 0건)
> **Colab Drive 루트 (`DRIVE_ROOT`):** `/content/drive/MyDrive/mcgg_rl_pipeline`
> **현재 버전:** **`v2.8.2` (v3.0-READY Pre-Launch Hardening + Live CV v3.0 Observation Integrity)** (`project_version = "2.8.2"`, `schema_version = "2.6.3"`, `obs_schema_version = "2.6.3"` → `obs_n = 1712` 동결 / `"3.0.0"` → `obs_n = 1759` 동결, `action_n = 65`, 공유 풀 불변식 `914`장 동결, **37명 지휘관·17종 전용 아이템·195/212 활성 카드·지휘관 층화 평가·엄격 Auto 품질 게이트(`0.0`/`0.45`)·Colab `.verify_ok.json` 하드게이트·Live CV 희소 벤치/실제 카드 ID 1,759차원 0.0 오차 일치**)
> **최종 검증 상태:** `python verification/verify_pipeline.py` → **Exit Code `0` (22/22 Suites All Passed)**

---

## 1. 최종 목표 (Project Goal)
Magic Chess: Go Go(MCGG)의 실제 게임 규칙·데이터를 기반으로 **Google Colab(`MaskablePPO`, BC Warm-Start + Multi-Checkpoint Self-Play)에서 강화학습(RL) 에이전트를 학습**하고, 로컬 PC에서는 학습된 `.onnx` 모델(`onnxruntime`)과 실시간 화면 캡처(CV)를 결합한 **읽기 전용 어드바이저(추천 HUD 오버레이)**를 구축·고도화하는 것이 최종 목표입니다.

---

## 2. 절대 준수 규칙 & 동결 불변식 (Strict Constraints & Frozen Invariants)

### 보안 및 정책 경계 (절대 위반 금지)
1. **프로세스 메모리 읽기/후킹 금지**: `ReadProcessMemory`, DLL 인젝션, `GameAssembly.dll`/`logic.unity3d`/`.unity3d` 역분석·언패킹·디컴파일을 절대 시도하지 마세요.
2. **자동 입력 금지 (`advisory_only=True`)**: 로컬 추론기 및 오버레이는 추천 행동 텍스트/ID만 출력하며 마우스/키보드 자동 클릭·매크로를 구현하지 않습니다 (`src/cv_stub_and_guard.py`의 `SafetyPolicy`로 강제 — **`src/cv_stub_and_guard.py`는 절대 수정 금지**).
3. **하드코딩 금지**: 모든 게임 밸런스 수치(골드, 확률, 스탯, 배율, 라운드 수, 보상 가중치, 게이트 마진, 빠른 전투 가중치, 경로 정규화 규칙)는 `configs/mcgg_config.json` 및 `db/`에서 로드해야 합니다.
4. **검증 독립성 및 임포트 경계 (P2-6)**: `verification/verify_pipeline.py`는 순수(torch-free) 유틸리티(`src/rl_utils.py`) 및 테스트 대상 심볼(`src/train_ppo.py`의 공개 인터페이스)을 단위 검증용으로 임포트할 수 있으나, **학습 산출물(체크포인트/텔레메트리)에 절대 의존하지 않으며** 어떤 기존 assertion도 임의로 삭제하거나 완화(relax)하지 마세요.
5. **Windows UAC 경로 주의**: `C:\Program Files (x86)\MagicChessGoGo`는 UAC 보호로 쓰기가 거부될 수 있습니다. 모든 작업·산출물·DB는 반드시 작업 리포지토리 루트(`<project_root>`) 내부의 프로젝트 상대 POSIX 경로로 기록하세요.
6. **로컬 vs Colab Python 환경**:
   - 로컬 Windows Python 3.12에는 `numpy`, `onnxruntime`, `yaml` 등이 설치되어 있어 **로컬 ONNX 추론, CV 어댑터, 오버레이, 시너지/지휘관 벤치마크, `calibrate_fast_combat.py`, `verify_pipeline.py`** 실행이 가능합니다.
   - `torch`, `stable-baselines3`, `sb3-contrib`, `gymnasium`은 미설치 상태이므로 실제 `MaskablePPO` 학습 및 `.onnx` export는 `colab_bootstrap.ipynb` (`requirements-colab.txt`)로 Colab GPU(L4/A100)에서 실행합니다.

### 절대 동결 불변식 (NON-NEGOTIABLE)
- `schema_version == "2.6.3"` / `project_version == "2.8.2"`
- 관측 스키마(이중 동결):
  - `obs_schema_version == "2.6.3"` → `obs_n == 1712` (레거시 21명 지휘관 풀 유지)
  - `obs_schema_version == "3.0.0"` → `obs_n == 1759` (전체 37명 지휘관 + 2×12 Go Go Card 오퍼 + 7엠블럼)
- `action_n == 65` (통합 지휘관 액티브 스킬 `action == 64`)
- 공유 풀 불변식: `sum(pool_remaining.values()) + total_held_copies - total_minted_clone_copies == 914` 및 `0 <= pool_remaining[uid] <= pool_sizes_by_cost[cost]` 상시 유지.

---

## 3. 현재 디렉토리 및 파일 구성 (v2.8.2)

```text
<project_root>/
├── colab_bootstrap.ipynb              # Colab 마운트, git_sync, requirements-colab.txt, 하드게이트 Verify(.verify_ok.json), Stage 1(1.8M), Stage 2(800k)
├── requirements-colab.txt             # Colab 의존성 목록 (첫 성공 런 후 checkpoints/env_versions.json 기반 버전 고정)
├── launch_advisor.bat                 # 로컬 읽기 전용 실시간 HUD 오버레이 원클릭 실행기 (F7/F8/F9/F10)
├── MCGG_FULL_CODE_AND_DB_BUNDLE.txt   # 전체 소스/설정/DB 통합 번들 (외부 감사/공유용)
├── checkpoints/                       # (.gitignore) .onnx/.zip 모델, .verify_ok.json, env_versions.json, baseline_cache.json, train_metrics.json, fast_combat_calibration.json
├── configs/
│   ├── mcgg_config.json               # 마스터 규칙(project_version=2.8.1b, 37지휘관, 17전용템, 212카드/195활성, 235-XP, 물/마 분리, fast_combat/training/tiebreak 설정)
│   ├── meta_comps.json                # 시즌 8 메타 덱 10종 (MetaCompBot & Overlay 목표 덱 가이드 공유)
│   ├── cv_rois.json                   # 실시간 게임 창 ROI 좌표 및 창 타이틀 키워드
│   └── synergy_guide.md, image_extracted_notes.md, extracted_raw_summary.json, rename_unit_stats.ps1
├── db/                                # 마스터 DB (JSON + CSV/YAML/XML/INI, 전 항목 상대 POSIX 경로)
│   ├── units_db.json                  # 53유닛 (52/52 비-Alpha 1/2/3★ 검증, 53/53 마나 검증, OCR "0/0" 완전 제거)
│   ├── synergies_db.json              # 20시너지 (Faction 10 + Role 10, 상대 icon_path)
│   ├── commanders_db.json             # 37명 지휘관 (액티브 16 + 패시브 21, 상대 source_image)
│   ├── emblems_db.json                # 7종 지휘관 엠블럼
│   ├── cards_db.json                  # 212장 Go Go Cards 카탈로그 (195/212 sim_enabled)
│   ├── items_db.json                  # 155건 아이템/배틀스펠/매직크리스탈
│   └── encyclopedia_rules.yaml, shop_odds.csv, db_manifest.xml, db_status.ini, unmapped_stat_tables.json
├── scripts/
│   ├── sync_commanders_and_items.py   # 37지휘관·17전용아이템·상대 source_image 동기화기
│   ├── sync_units_skills.py           # 영웅 스킬/물마분리/scale_by_star/아이템 분리 동기화기
│   ├── sync_cards_catalog.py          # 212장 카드 카탈로그·단조성·듀얼변형 동기화기
│   ├── normalize_db_paths.py          # config 기반 DB/config 절대경로→상대 POSIX 정규화기
│   └── calibrate_fast_combat.py       # 오프라인 300판 정확전투 vs 빠른전투 통계 보정(95% CI + KS) 스크립트
├── docs/
│   ├── HANDOFF.md                     # (본 문서) 최신 v2.8.1b 인수인계서
│   ├── ARCHITECTURE_AND_EVALUATION.md # 시스템 아키텍처, 완성도 평가, Sim-to-Real 분석 보고서
│   └── REALISM_AUDIT_AND_ROADMAP.md   # v2.7.1~v2.8.1b 세부 감사 기록, 벤치마크 및 학습/운용 절차
├── src/
│   ├── __init__.py
│   ├── config_loader.py               # mcgg_config.json 로더, get_fast_bot_combat(기본 False), 필수 reward 키 엄격 검증
│   ├── rl_utils.py                    # [torch-free] 지휘관 풀, 스텝 상한, LR 스케줄, BC 분할, Auto 게이트, .verify_ok.json, 특권 관측 진단
│   ├── safe_data_extractor.py         # 평문(.json/.csv/.xml/.ini/.yaml) 전용 안전 추출기
│   ├── state_schema.py                # GameState, obs_n=1712/1759, action_n=65, resolve_obs_schema_for_onnx, legal_action_mask
│   ├── sim_env.py                     # MCGGSimEnv (8인 공유풀 914 불변식, 엄격한 reward 읽기, max_round_tiebreak, 235-XP)
│   ├── combat_sim.py                  # 7x6 공간 틱 전투, 물/마 공격력 분리, 서브틱 ASPD 누적기, 오버타임, 4대 코어 아이템 패시브
│   ├── commander_engine.py            # 37명 지휘관 액티브/패시브 엔진 (Yu Zhong R14, Brody 1★가드, Angela/Freya/Miya/Odette/Lukas 등)
│   ├── card_engine.py                 # 212장 Go Go Card 엔진 (195장 활성, 28종 지정 크리스탈, 유한 Payday, score_card_offer)
│   ├── lobby_bots.py                  # 8인 공유풀 7개 봇 (config 기반 fast_combat 파라미터, 기본값 exact spatial)
│   ├── meta_comps.py                  # 시즌 8 메타 덱 매처 & MetaCompBot 정책 (max_prep=22)
│   ├── train_ppo.py                   # SlotSharedMCGGExtractor + Decoupled Actor/Critic + 층화 평가 + Auto 게이트 + 111판 최종 중재 + ONNX 메타데이터
│   ├── synergy_experiment.py          # 2-Stage CRN 병렬 시너지 실험기 (--obs-schema-version 지원)
│   ├── local_infer_runner.py          # ONNX 추론 + 1-Step Lookahead + 3중 게이트 시너지 프라이어 + 지휘관 벤치마크 (--obs-schema-version 지원)
│   ├── cv_stub_and_guard.py           # [수정 금지] SafetyPolicy(advisory_only=True) 가드 & 스냅샷 파서
│   ├── live_advisory.py               # [torch-free] enrich_cv_game_state + recommend_action_for_state (실제 카드 ID 주입 & LOW CARD OCR 가드)
│   ├── cv_adapter.py                  # 실시간 ROI 캡처, 희소 8슬롯 벤치 보존, card_catalog ID 모호성 방어 매칭, 1★/2★/3★ 판별기
│   ├── overlay_advisor.py             # Win32 클릭스루(F8) 실시간 HUD 오버레이 ([LOW CV CONF] & [LOW CARD OCR] 게이트, --obs-schema-version 지원)
│   └── replay_extractor.py            # 오프라인 .mp4/프레임 리플레이 → enrich_cv_game_state 통합 → BC .npz 생성기 (--obs-schema-version 지원)
└── verification/
    └── verify_pipeline.py             # 통합 검증 스위트 (22개 스위트 전체 Exit Code 0)
```

---

## 4. 핵심 시뮬레이터, Pre-Launch Hardening & Live CV v3.0 무결성 요약 (v2.8.2)

* **경제 & 로비 패리티**: `Lv.3(xp=4)` 시작, `level_xp_thresholds` (`1:0..10:235`) ↔ `upgrade_gold_cost_by_level` 완전 일치, `max_prep_actions_per_round = 22`, `combat.max_round_tiebreak` (`optimistic` 기본 / `pessimistic` 선택 가능), `lobby_bots.fast_bot_vs_bot_combat = false` 안전 기본값(`get_fast_bot_combat()` 기본 `False`, 모든 해석 전투 상수 `lobby_bots.fast_combat` 설정화).
* **전투 & 37명 지휘관·195/212 카드**:
  * 물리/마법 공격력(`physical_atk` / `magic_atk`) 및 아이템 완전 분리, 연속 서브틱 공격 누적기(`attack_accum`), `DEF/(DEF+120)`, `>= 20.0s` 오버타임, 포커스 파이어, 4대 코어 아이템 패시브, 7종 엠블럼, 불/물 배틀스펠.
  * 37명 지휘관 전수 감사 완료(`brody` 노옵 루프 제거, `angela`/`freya`/`miya`/`odette`/`lukas` 전투 훅 수정, `yu_zhong` R14 동기화, 17종 전용 아이템 연동), 212장 고유 ID 중 `195`장 활성(`purest_power_ii` `0.15` 큐레이션 교정 완료).
* **v2.8.2 Pre-Launch Hardening & Live CV v3.0 무결성 (`rl_utils.py`, `live_advisory.py`, `cv_adapter.py`, `train_ppo.py`, `colab_bootstrap.ipynb`)**:
  * **Colab 검증 하드 게이트**: 셀 4가 `verify_pipeline.py` 실패 시 예외를 발생시켜 "Run all"을 즉시 중단하고, 성공 시 `checkpoints/.verify_ok.json`(`project_version`, `git_commit`, `utc_time`, `obs_schema_versions_verified`)을 기록합니다. Stage 1/2는 해당 마커의 `git_commit == HEAD`를 강제 검증합니다.
  * **엄격 베이스라인 상대 `auto` 품질 게이트**: `--bc-min-avg-place auto` (`GreedyEconomy + bc_gate_margin(0.0)`) 및 `--self-play-min-avg-place auto` (`SmartReroll - self_play_gate_margin(0.45)`) 지원, `checkpoints/baseline_cache.json` 캐싱 및 `cache_hit` 기록.
  * **지휘관 층화 평가 & 스키마 연동 최종 중재**: `_evaluate_policy` / `_evaluate_baselines`가 `resolve_commander_pool(config)`로 에피소드 `i -> pool[i % len(pool)]`을 정책과 베이스라인에 동일하게 배정하고 `per_commander_avg_placement`, `worst_commander_avg_place`, `eval_cap_hits`를 `train_metrics.json`에 기록합니다. `--final-eval-episodes` 기본값은 스키마 자동 연동(`v3.0.0` → `111` [3×37], `v2.6.3` → `63` [3×21]).
  * **Live CV & Replay v3.0 관측 무결성 (Group B)**: `LiveGameTracker.to_raw_obs()`가 물리적 8슬롯 희소 벤치(`None` 포함)를 보존하고, `MCGGCVAdapter.match_card_offer()`가 `card_catalog` 기반 실제 카드 ID를 모호성 방어(`card_title_match_threshold=0.68`, `card_ambiguous_margin=0.05`)로 매칭합니다. `src/live_advisory.py`의 `enrich_cv_game_state()`가 보호된 `parse_cv_observation_stub()`을 거친 뒤 검증된 실제 카드 ID·`current_card_rarity`·`emblem_id`를 주입해 시뮬레이터 대비 **`v3.0.0` (`1759`차원) 최대 절대 오차 `0.0`**을 달성했고, 불확실 시 `[LOW CARD OCR]` 표시 및 1-Step Lookahead 우회를 수행합니다.

---

## 5. 검증 명령 & 기준선 벤치마크 (v2.8.2, `fast_bot_vs_bot_combat=false`, 37지휘관)

* **통합 검증 명령 (항상 작업 전후 실행 — 22/22 스위트 Exit Code `0`)**:
  ```powershell
  python verification/verify_pipeline.py --project-root "."
  ```
* **오프라인 빠른 전투 보정 (300판/모드, 95% CI + KS 통계량)**:
  ```powershell
  python scripts/calibrate_fast_combat.py --project-root "." --episodes 300
  ```
* **신규 111-Episode 지휘관 층화 기준선 (`seed=5000..5110`, 37명 × 3판, `obs_schema_version="3.0.0"`, 정확 공간 봇전)**:
  * `MetaHybridBaseline`: **`AvgPlace 3.838 | Top4 62.2% | 1st 12.6% | AvgRew +14.715 | worst=guinevere(6.667)`**
  * `SmartRerollMergeBaseline`: `AvgPlace 4.658 | Top4 45.1% | 1st 9.0% | AvgRew +5.591 | worst=paquito(7.000)`
  * `GreedyEconomyMergeBaseline`: `AvgPlace 4.793 | Top4 38.7% | 1st 9.9% | AvgRew +2.464 | worst=aamon(7.000)`
* **50-Seed 비층화 동등성 확인 (`seed=5000..5049`)**: `MetaHybrid 3.800 / SmartReroll 4.460 / GreedyEconomy 4.680` (`v2.8.1a`의 `purest_power_ii` 0.28→0.15 교정 제외 시 `3.740 / 4.480 / 4.640` 리팩터링 드리프트 `0.000`).

---

## 6. 다음 세션 실행 과제 (Next Execution Steps)
1. **Colab L4/A100 Clean Fresh `v3.0.0` Training (`Stage 1 → Stage 2`, `v2.8.2`)**:
   - `colab_bootstrap.ipynb`에서 `git_sync_cell_01` → 패키지 설치(`requirements-colab.txt` + `env_versions.json`) → 하드게이트 검증(`.verify_ok.json`) → **Stage 1** (`OBS_SCHEMA_VERSION='3.0.0'`, `1.8M` steps, `--bc-episodes 1110`, `--eval-episodes 37`, `--final-eval-episodes 111`, `--bc-min-avg-place auto`, `--fast-bot-combat` 학습 전용) → **Stage 2** (`+800k` steps, `--self-play-pool-size 4`, `--self-play-min-avg-place auto`, `--aux-reward-scale-end 0.25`, `--final-eval-episodes 111`, `--auto-unassign`) 실행.
2. **Colab 산출물 회수 및 패키지 버전 고정**: 첫 성공 런의 `checkpoints/env_versions.json`으로 `requirements-colab.txt` 버전을 고정하고, `train_metrics.json`의 BC 범주별 정확도·`worst_commander_avg_place`·ONNX 패리티(`<= 1e-4`) 점검.
3. **신규 `v3.0.0` ONNX 기반 `synergy_experiment.py` 갱신 및 실전 CV/오버레이 검증**: 새 `v3.0.0` ONNX(`obs_n=1759`)로 37×20 시너지 실험 갱신 후 `launch_advisor.bat` 실전 확인.
