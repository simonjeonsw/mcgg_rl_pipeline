> **Current Release:** `v3.1.1` (Workstream E P0/P1 Audit Remediation & Pre-Colab Hardening Complete) | **Canonical Schema:** `v3.0.0` (`obs_n=1759`, `action_n=65`, `37` Commanders, `914` Shared Pool) | **Verification:** `32/32` Suites (`verification/verify_pipeline.py`, incl. `verify_v310_remediation_integrity`) | **Safety Guard:** `src/cv_stub_and_guard.py` unmodified (`advisory_only=True`).

# MCGG RL Pipeline — 차기 세션/AI 인수인계 문서 (Handoff Guide, v2.8.2a Exact-Spatial Launch + Strict Attestation)

> **프로젝트 루트:** `<project_root>` (이식형 상대 경로 전면 적용 — `configs/*.json` 및 `db/*.json` 내 절대경로 0건)
> **Colab Drive 루트 (`DRIVE_ROOT`):** `/content/drive/MyDrive/mcgg_rl_pipeline`
> **현재 버전:** **`v2.8.2a` (v3.0-READY Exact-Spatial Training + Strict Verification Attestation)** (`project_version = "2.8.3"`, `schema_version = "2.6.3"`, `obs_schema_version = "2.6.3"` → `obs_n = 1712` 동결 / `"3.0.0"` → `obs_n = 1759` 동결, `action_n = 65`, 공유 풀 불변식 `914`장 동결, **37명 지휘관·17종 전용 아이템·195/212 활성 카드·100% 정확 공간 전투 학습·빠른 전투 코드 레벨 보정 게이트·자체 증명 `verify_report.json` + 무스킵/이중 ONNX 패리티(`1712`+`1759`) 강제·지휘관 불확실성 텔레메트리·Live CV 희소 벤치/실제 카드 ID 1,759차원 0.0 오차 일치**)
> **최종 검증 상태:** `python verification/verify_pipeline.py --project-root "." --strict-skips --allowed-skips v264_training_and_onnx` → **Exit Code `0` (23/23 Suites All Passed; Colab Cell 4에서 `--require-rl-deps --strict-skips`로 PyTorch/ONNX `1712`+`1759` 패리티 필수 검증)**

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
- `schema_version == "2.6.3"` / `project_version == "2.8.3"`
- 관측 스키마(이중 동결, `SUPPORTED_OBS_SCHEMAS = ("2.6.3", "3.0.0")`):
  - `obs_schema_version == "2.6.3"` → `obs_n == 1712` (레거시 21명 지휘관 풀 유지)
  - `obs_schema_version == "3.0.0"` → `obs_n == 1759` (전체 37명 지휘관 + 2×12 Go Go Card 오퍼 + 7엠블럼)
- `action_n == 65` (통합 지휘관 액티브 스킬 `action == 64`)
- 공유 풀 불변식: `sum(pool_remaining.values()) + total_held_copies - total_minted_clone_copies == 914` 및 `0 <= pool_remaining[uid] <= pool_sizes_by_cost[cost]` 상시 유지.

---

## 3. 현재 디렉토리 및 파일 구성 (v2.8.2a)

```text
<project_root>/
├── colab_bootstrap.ipynb              # Colab 마운트, git_sync, requirements-colab.txt, 엄격 무스킵 Verify(verify_report.json + .verify_ok.json), 100% 정확 공간 전투 Stage 1(1.8M) & Stage 2(800k)
├── requirements-colab.txt             # Colab 의존성 목록 (opencv-python-headless/pillow 포함; 첫 성공 런 후 checkpoints/env_versions.json 기반 버전 고정)
├── launch_advisor.bat                 # 로컬 읽기 전용 실시간 HUD 오버레이 원클릭 실행기 (F7/F8/F9/F10)
├── MCGG_FULL_CODE_AND_DB_BUNDLE.txt   # 전체 소스/설정/DB 통합 번들 (외부 감사/공유용, 43개 파일)
├── checkpoints/                       # (.gitignore) .onnx/.zip 모델, verify_report.json, .verify_ok.json, env_versions.json, baseline_cache.json, train_metrics.json, fast_combat_calibration.json
├── configs/
│   ├── mcgg_config.json               # 마스터 규칙(project_version=2.8.2a, 37지휘관, 17전용템, 212카드/195활성, 235-XP, 물/마 분리, fast_combat.calibration.min_speedup=1.25, training/tiebreak 설정)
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
│   └── calibrate_fast_combat.py       # 오프라인 300판 정확전투 vs 빠른전투 통계 보정(95% CI + KS + speedup_ok + config_fingerprint) 스크립트
├── docs/
│   ├── HANDOFF.md                     # (본 문서) 최신 v2.8.2a 인수인계서
│   ├── ARCHITECTURE_AND_EVALUATION.md # 시스템 아키텍처, 완성도 평가, Sim-to-Real 분석 보고서
│   └── REALISM_AUDIT_AND_ROADMAP.md   # v2.7.1~v2.8.2a 세부 감사 기록, 벤치마크 및 학습/운용 절차
├── src/
│   ├── __init__.py
│   ├── config_loader.py               # mcgg_config.json 로더, get_fast_bot_combat(기본 False), 필수 reward 및 fast_combat.calibration 키 엄격 검증
│   ├── rl_utils.py                    # [torch-free] SUPPORTED_OBS_SCHEMAS, fast-combat 보정 게이트, 재귀 스킵 수집기, 엄격 .verify_ok.json 증명, 지휘관 불확실성 통계, Auto 게이트, 특권 관측 진단
│   ├── safe_data_extractor.py         # 평문(.json/.csv/.xml/.ini/.yaml) 전용 안전 추출기
│   ├── state_schema.py                # GameState, obs_n=1712/1759, action_n=65, resolve_obs_schema_for_onnx, legal_action_mask
│   ├── sim_env.py                     # MCGGSimEnv (8인 공유풀 914 불변식, 엄격한 reward 읽기, max_round_tiebreak, 235-XP)
│   ├── combat_sim.py                  # 7x6 공간 틱 전투, 물/마 공격력 분리, 서브틱 ASPD 누적기, 오버타임, 4대 코어 아이템 패시브
│   ├── commander_engine.py            # 37명 지휘관 액티브/패시브 엔진 (Yu Zhong R14, Brody 1★가드, Angela/Freya/Miya/Odette/Lukas 등)
│   ├── card_engine.py                 # 212장 Go Go Card 엔진 (195장 활성, 28종 지정 크리스탈, 유한 Payday, score_card_offer)
│   ├── lobby_bots.py                  # 8인 공유풀 7개 봇 (config 기반 fast_combat 파라미터, 기본값 exact spatial)
│   ├── meta_comps.py                  # 시즌 8 메타 덱 매처 & MetaCompBot 정책 (max_prep=22)
│   ├── train_ppo.py                   # SlotSharedMCGGExtractor + Decoupled Actor/Critic + 빠른전투 보정 게이트 + 층화 평가/불확실성 텔레메트리 + Auto 게이트 + 111판 최종 중재 + ONNX 메타데이터
│   ├── synergy_experiment.py          # 2-Stage CRN 병렬 시너지 실험기 (--obs-schema-version 지원)
│   ├── local_infer_runner.py          # ONNX 추론 + 1-Step Lookahead + 3중 게이트 시너지 프라이어 + 지휘관 벤치마크 (--obs-schema-version 지원)
│   ├── cv_stub_and_guard.py           # [수정 금지] SafetyPolicy(advisory_only=True) 가드 & 스냅샷 파서
│   ├── live_advisory.py               # [torch-free] enrich_cv_game_state + recommend_action_for_state (실제 카드 ID 주입 & LOW CARD OCR 가드)
│   ├── cv_adapter.py                  # 실시간 ROI 캡처, 희소 8슬롯 벤치 보존, card_catalog ID 모호성 방어 매칭, 헤드리스 안전 가드, 1★/2★/3★ 판별기
│   ├── overlay_advisor.py             # Win32 클릭스루(F8) 실시간 HUD 오버레이 ([LOW CV CONF] & [LOW CARD OCR] 게이트, --obs-schema-version 지원)
│   └── replay_extractor.py            # 오프라인 .mp4/프레임 리플레이 → enrich_cv_game_state 통합 → BC .npz 생성기 (--obs-schema-version 지원)
└── verification/
    └── verify_pipeline.py             # 통합 검증 스위트 (23개 스위트, verify_report.json, --require-rl-deps, --strict-skips, 이중 1712/1759 ONNX 패리티)
```

---

## 4. 핵심 시뮬레이터, v2.8.2a 엄격 검증 증명 & Live CV v3.0 무결성 요약

* **경제 & 로비 패리티**: `Lv.3(xp=4)` 시작, `level_xp_thresholds` (`1:0..10:235`) ↔ `upgrade_gold_cost_by_level` 완전 일치, `max_prep_actions_per_round = 22`, `combat.max_round_tiebreak` (`optimistic` 기본 / `pessimistic` 선택 가능), `lobby_bots.fast_bot_vs_bot_combat = false` 안전 기본값.
* **빠른 봇전(`--fast-bot-combat`) 런치 경로 퇴역 & 코드 레벨 보정 게이트**:
  * 독립 300판 보정(`seed=9000`, `3.0.0`, CPU 경합 0건)에서 속도(`1.434x >= 1.25`)와 에이전트 순위(`+0.0633 <= 0.15`)는 통과했으나, 평균 라운드(`+0.9267 > 0.75`) 및 봇 탈락 라운드 분포(`KS=0.1581 > 0.08`, 탈락 봇 기준 `+1.7494 / KS=0.2465`)가 불합격(`passed=false`)하여 `colab_bootstrap.ipynb` Stage 1·2에서 `--fast-bot-combat`을 전면 제거했습니다(**100% 정확 공간 전투 학습**).
  * 실험용 CLI 플래그로 `--fast-bot-combat`을 지정하면 학습 환경 생성 전 `assert_fast_combat_calibrated()`가 `fast_combat_calibration.json`의 `passed=True`, `git_commit == HEAD`, `config_fingerprint` 일치, `checks.speedup_ok=True`를 강제 검증합니다(실험용 우회 시 `--allow-uncalibrated-fast-combat` 명시 필요).
* **전투 & 37명 지휘관·195/212 카드**:
  * 물리/마법 공격력(`physical_atk` / `magic_atk`) 및 아이템 완전 분리, 연속 서브틱 공격 누적기(`attack_accum`), `DEF/(DEF+120)`, `>= 20.0s` 오버타임, 포커스 파이어, 4대 코어 아이템 패시브, 7종 엠블럼, 불/물 배틀스펠.
  * 37명 지휘관 전수 감사 완료(`brody` 노옵 루프 제거, `angela`/`freya`/`miya`/`odette`/`lukas` 전투 훅 수정, `yu_zhong` R14 동기화, 17종 전용 아이템 연동), 212장 고유 ID 중 `195`장 활성(`purest_power_ii` `0.15` 큐레이션 교정 완료).
* **v2.8.2a 엄격 검증 증명(`verify_report.json` / `.verify_ok.json`) & 불확실성 텔레메트리**:
  * **Colab 자체 증명 검증 게이트**: 셀 4가 `verify_pipeline.py --require-rl-deps --strict-skips --report-path checkpoints/verify_report.json`을 실행하여 `"2.6.3"` (`1712`) 및 `"3.0.0"` (`1759`) 양쪽 스키마의 PyTorch/ONNX `opset 17` 패리티(`< 1e-4`)와 재귀적 무스킵(`skipped_suites == []`)을 강제합니다. `write_verify_ok_marker`는 하드코딩 기본값을 제거하고 `verify_report.json`에서 읽은 실제 검증 스키마와 스킵 목록을 기록하며, Stage 1/2는 `git_commit == HEAD`, `skipped_suites == []`, `OBS_SCHEMA_VERSION` 및 전체 `SUPPORTED_OBS_SCHEMAS` 검증 여부를 강제 확인합니다.
  * **엄격 베이스라인 상대 `auto` 품질 게이트**: `--bc-min-avg-place auto` (`GreedyEconomy + bc_gate_margin(0.0)`) 및 `--self-play-min-avg-place auto` (`SmartReroll - self_play_gate_margin(0.45)`) 지원, `checkpoints/baseline_cache.json` 캐싱 및 `cache_hit` 기록.
  * **지휘관 층화 평가 & 통계적 불확실성 주의**: `train_metrics.json`에 `per_commander_n`, `per_commander_se`, `worst_commander_noise_floor`를 기록합니다. **중요:** 111판 층화 평가(지휘관당 `3`판)는 개별 지휘관 표준오차가 `SE ~ 1.2`로 높아 최악 지휘관 노이즈 하한이 평균 대비 약 `+2.5`순위 이상 부풀려집니다. 따라서 `worst_commander <= 3.80` KPI 최종 검증은 반드시 **지휘관당 20~30판** 오프라인 지휘관 벤치마크 CLI(`python -m src.local_infer_runner --obs-schema-version 3.0.0 --benchmark-commanders --episodes-per-commander 30`)로 수행해야 합니다.
  * **Live CV & Replay v3.0 관측 무결성 (Group B)**: `LiveGameTracker.to_raw_obs()`가 물리적 8슬롯 희소 벤치(`None` 포함)를 보존하고, `MCGGCVAdapter.match_card_offer()`가 `card_catalog` 기반 실제 카드 ID를 모호성 방어(`card_title_match_threshold=0.68`, `card_ambiguous_margin=0.05`)로 매칭합니다. `src/live_advisory.py`의 `enrich_cv_game_state()`가 보호된 `parse_cv_observation_stub()`을 거친 뒤 검증된 실제 카드 ID·`current_card_rarity`·`emblem_id`를 주입해 시뮬레이터 대비 **`v3.0.0` (`1759`차원) 최대 절대 오차 `0.0`**을 달성했고, 불확실 시 `[LOW CARD OCR]` 표시 및 1-Step Lookahead 우회를 수행합니다.

---

## 5. 검증 명령 & 기준선 벤치마크 (v2.8.2a, `fast_bot_vs_bot_combat=false`, 37지휘관)

* **로컬 Windows 통합 검증 명령 (torch 미설치 환경 — 23/23 스위트 Exit Code `0`)**:
  ```powershell
  python verification/verify_pipeline.py --project-root "." --strict-skips --allowed-skips v264_training_and_onnx
  ```
  *(주의: 로컬 Windows 실행은 PyTorch/ONNX `1712`/`1759` 패리티를 수행하지 않으며 `checkpoints/verify_report.json`에 `onnx_parity_schemas_passed: []`로 정직하게 기록됩니다. Colab Cell 4의 `--require-rl-deps --strict-skips` 통과가 Stage 1 진입 필수 조건입니다.)*
* **오프라인 실험용 빠른 전투 보정 (300판/모드, 95% CI + KS + speedup_ok)**:
  ```powershell
  python scripts/calibrate_fast_combat.py --project-root "." --episodes 300 --obs-schema-version 3.0.0
  ```
* **신규 111-Episode 지휘관 층화 기준선 (`seed=5000..5110`, 37명 × 3판, `obs_schema_version="3.0.0"`, 정확 공간 봇전)**:
  * `MetaHybridBaseline`: **`AvgPlace 3.838 | Top4 62.2% | 1st 12.6% | AvgRew +14.715 | worst=guinevere(6.667)`**
  * `SmartRerollMergeBaseline`: `AvgPlace 4.658 | Top4 45.1% | 1st 9.0% | AvgRew +5.591 | worst=paquito(7.000)`
  * `GreedyEconomyMergeBaseline`: `AvgPlace 4.793 | Top4 38.7% | 1st 9.9% | AvgRew +2.464 | worst=aamon(7.000)`
* **50-Seed 비층화 동등성 확인 (`seed=5000..5049`)**: `MetaHybrid 3.800 / SmartReroll 4.460 / GreedyEconomy 4.680` (`v2.8.2` 대비 `0.000` 드리프트).

---

## 6. 다음 세션 실행 과제 (Next Execution Steps)
1. **Colab L4/A100 Clean Fresh `v3.0.0` Training (`Stage 1 → Stage 2`, `v2.8.2a` — 100% 정확 공간 전투)**:
   - `colab_bootstrap.ipynb`에서 `git_sync_cell_01` → 패키지 설치(`requirements-colab.txt` + `env_versions.json`) → 엄격 무스킵 검증(`--require-rl-deps --strict-skips` → `verify_report.json` + `.verify_ok.json`) → **Stage 1** (`OBS_SCHEMA_VERSION='3.0.0'`, 정확 공간 전투, `1.8M` steps, `--bc-episodes 1110`, `--eval-episodes 37`, `--final-eval-episodes 111`, `--bc-min-avg-place auto`) → **Stage 2** (`+800k` steps, 정확 공간 전투, `--self-play-pool-size 4`, `--self-play-min-avg-place auto`, `--aux-reward-scale-end 0.25`, `--final-eval-episodes 111`, `--auto-unassign`) 실행.
2. **Colab 산출물 회수, 패키지 버전 고정 및 20~30판/지휘관 오프라인 KPI 검증**: 첫 성공 런의 `checkpoints/env_versions.json`으로 `requirements-colab.txt` 버전을 고정하고, `train_metrics.json` 점검 후 `local_infer_runner --benchmark-commanders --episodes-per-commander 30`으로 최종 `worst_commander <= 3.80` KPI를 검증.
3. **신규 `v3.0.0` ONNX 기반 `synergy_experiment.py` 갱신 및 실전 CV/오버레이 검증**: 새 `v3.0.0` ONNX(`obs_n=1759`)로 37×20 시너지 실험 갱신 후 `launch_advisor.bat` 실전 확인.

---

## v2.8.2c (Image-First Visual DB & DPI-Safe HUD)
- **project_version:** `2.8.2c` (frozen invariants preserved: `schema_version=2.6.3`, `obs_n=1712/1759`, `action_n=65`, `shared_pool=914`, `src/cv_stub_and_guard.py` SHA256 unchanged).
- **New modules:** `src/visual_db.py`, `configs/visual_db_config.json`, `scripts/extract_visual_assets.py`.
- **ONNX Schema Auto-Detector:** Shared `detect_onnx_obs_schema()` across `local_infer_runner.py` and `overlay_advisor.py` (`1759 -> 3.0.0 / 37cmd`, `1712 -> 2.6.3 / 21cmd`, loud error on explicit mismatch).
- **Visual DB & Performance:** `SynergyIconDB` (alias/fuzzy/circular mask/multi-scale/HSV active classifier), `CardVisualDB` (self-populating hash DB + OCR fallback), `DigitTemplateDB`, `ROIChangeCache` (64x32 grayscale MAD + TTL), `DualRapidOCRAdapter` (`use_cls=False`, configurable `--ocr-threads`), `StageLatencyProfiler`, `--lookahead-skip-prob 0.85`.
- **Temporal Guards & HUD:** `apply_v282c_temporal_guards()` (HP freeze in `SHOP_OPEN`/`GOGO_CARD_SELECT`, full freeze in `GO_GO_BOX`, monotonic round, single-frame `GOLD=0` flash guard), Per-Monitor DPI awareness before Tk init, 2-line status bar, fresh-frame `F10` snapshot writer with temp fallback, and `launch_advisor.bat` trailing-backslash quote fix.

---

## v3.1.0 Remediation Summary (32/32 Verification Suites)
- **Track-2 Frozen AI League:** Implemented reusable `OnnxPolicyRunner` (`src/local_infer_runner.py`), `MCGGSimEnv.set_self_play_policy()` (`src/sim_env.py`), and fail-loud batched league evaluation in `src/training/evaluator.py`.
- **Entity-Transformer & Pointer Policy Parity:** Added stateless `forward_tokens_with_mask`, dynamic `build_pointer_action_spec`, and polymorphic `get_actor_modules`/`get_critic_modules`/`forward_actor_logits`/`forward_critic_values` (`src/training/onnx_exporter.py`), unifying BC Actor, BC Critic, `ActorFreezeWarmupCallback`, and ONNX opset-17 export across both `slot_shared` and `entity_transformer`.
- **BC Critic Holdout & Best-Val Restoration:** BC Critic warm-up now trains strictly on episode-split `train_idx`, evaluates `val_idx` MSE/EV per epoch, and restores the best validation-MSE critic snapshot (`critic_best_val_mse`).
- **Round-Boundary GAE Buffer (`src/training/buffers.py`):** Promoted `RoundAwareMaskableRolloutBuffer` to a top-level picklable class and fixed the 1-step off-by-one GAE timing via `update_last_step_gammas_from_infos()`.
- **Hyperparameters, Curriculum, League & Speed:** Forwarded `gae_lambda`/`vf_coef`/`max_grad_norm` to `MaskablePPO`, wired `AdaptiveCommanderCurriculumCallback.from_config()`, enabled atomic `SelfPlayLeagueManager` manifest writes + PFSP worker sampling + batched `bot_policy_batch_fn`, restored native Python combat fast-path when `numba` is absent, added thread-safe `_tracker_lock` + F7 emblem preservation + F10 temp fallback in `overlay_advisor.py`, extended `validate_config_dict()` for v3.1.0 keys, stripped UTF-8 BOMs, cleaned `colab_bootstrap.ipynb`, and added Suite 32 `verify_v310_remediation_integrity`.
---

## v3.1.1 Workstream E — P0/P1 Audit Remediation & Colab Hardening

| ID | 대상 파일 | 수정 요약 |
|---|---|---|
| P0-1, P1-5 | `src/train_ppo.py` | `SelfPlayLeagueManager` 최상위 import 추가, `_maybe_reload_onnx()` 내 만료 `pool_cache` 정리(`_prune_stale_pool_cache`), non-ONNX `.zip` 폴백을 `set_self_play_policy()` + `_load_maskable_ppo()`로 교체 |
| P0-2, P0-3 | `src/train_ppo.py` | `_build_load_custom_objects(discount_mode, round_gamma, prep_gamma, extra)`가 `round_boundary`일 때만 `RoundAwareMaskableRolloutBuffer` 주입(`step`은 표준 `MaskableRolloutBuffer` 명시). 모든 `MaskablePPO.load()` 호출부를 `_load_maskable_ppo()` 단일 헬퍼로 통합 및 `--resume` 버퍼 런타임 assert 추가 |
| P0-4, P1-1 | `src/train_ppo.py` | BC step-0 Best 저장 시 `best_selection_score` 동기화, `_load_existing_best_state()`·`train_metrics.json`에 `best_selection_score`/`best_selection_metric` 저장/복원, `evaluate_checkpoint()`의 `league`/`composite` 비교 기준 수정, `--eval-only` 하드코딩 `50` 제거(`--final-eval-episodes` → 명시적 `--eval-episodes` → `3 × 37 = 111`) |
| P1-2 | `src/training/evaluator.py` | `_normalize_eval_summary()`에서 `win_rate`를 `stats.get("win_rate", stats.get("win1_rate"))`로 보완하고 `win1_rate` 명시 포함 |
| P0-5, P1-3 | `src/train_ppo.py` | `SlotSharedMCGGExtractor.forward()`의 하드코딩 `16, 12, 8`을 `self.*_proj_dim`으로 교체하고 `extractor_kwargs`에 `slot_proj_dims` 전달. `_collect_bc_dataset()`/`_pretrain_behavior_cloning()`에 `discount_mode`/`round_gamma`/`prep_gamma` 지원(라운드 경계 MC return) 추가 |
| P1-4, P1-6 | `src/models/entity_transformer.py`, `src/training/onnx_exporter.py` | `EntityTransformerExtractor` 정적 `type_ids` 버퍼 등록, `EntityPointerMaskablePolicy` SB3 호환 orthogonal init(`0.01`/`1.0`/`sqrt(2)`) 및 미사용 `mlp_extractor`/`action_net`/`value_net`/`fuse` `requires_grad=False` + 옵티마이저 제외, `OnnxablePointerActor.forward()`가 `forward_tokens_with_mask(obs)[:5]` 사용 |
| P0-6 | `src/combat_sim_fast.py`, `src/train_ppo.py`, `requirements-colab.txt`, `colab_bootstrap.ipynb` | `NUMBA_CACHE_DIR`를 `/tmp/mcgg_numba_cache`로 기본 설정, `warmup_numba_combat_kernels()` 추가 및 `SubprocVecEnv` 전 호출, 의존성 보수적 버전 상한 지정, 노트북에 `clean_drive_duplicates(dry_run=True)`·`RUN_CONFIG`·`build_train_cmd()`·Numba warmup 출력 추가 |
| Suite 32 | `verification/verify_pipeline.py` | `verify_v310_remediation_integrity`에 E-1~E-6 회귀 검증 및 기존 `src/cv_stub_and_guard.py` SHA256 불변 검증 유지 |
| P0-A, P0-7, P0-8 | `src/combat_sim_fast.py`, `src/rl_utils.py`, `src/train_ppo.py` | `warmup_numba_combat_kernels(force_soa_python_check=True)`를 정확한 `UnitInstance` + 양 팀 `_build_actors` 시그니처로 수정, `SelfPlayLeagueManager`에 `read_only=True`/재시도/`get_active_paths()` 및 `_atomic_copy_file()` 적용, 워커 캐시 정리 스키마 불일치 해소 및 사전 비원자적 복사 제거 |
| P1-7, P1-8, P1-9 | `src/overlay_advisor.py`, `src/sim_env.py`, `configs/mcgg_config.json`, `colab_bootstrap.ipynb`, `scripts/unpack_bundle.py` | 오버레이 중복 `_tracker_lock` 제거 + 단일 락 내 `tracker_snap` 원자 캡처, `sim_env` `_obs_layout_cache` 재사용 및 `round_advanced_this_step` 정확한 `round_ended` 판정, `project_version="3.1.1"` 정렬, 노트북 `apply_run_mode_preset()` (`dry_run`/`ablation`/`production`) + `eval_only` 연동, 결정적 번들 언패커 `scripts/unpack_bundle.py` 추가 |
