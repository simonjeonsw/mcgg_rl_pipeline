# Magic Chess: Go Go (MCGG) RL Assistant & Simulation Pipeline — 아키텍처, 현황 및 객관적 평가 보고서 (v2.7.9)

> **작성 기준:** `C:\Users\User\Documents\mcgg_rl_pipeline` 실제 구현 코드(`v2.7.9`, Pre-Fresh-Training 카드 정밀 보정 + 28종 시너지 지정 크리스탈 + 21/21 지휘관 전용·변환 카드 + 12/16 공식 패치 + BC 카드 평가기 + resume 코사인 LR 핫픽스), 마스터 DB, `verification/verify_pipeline.py` (Exit Code `0`), 및 `v2.7.5`~`v2.7.6` Ablation(630판×4) 실측 결과 기준

---

## 1. 프로젝트 개요 및 안전 경계 (Safety & Design Principles)

* **목적:** Magic Chess: Go Go(MCGG)의 실제 규칙과 데이터를 기반으로 Google Colab에서 강화학습(`MaskablePPO` + BC Warm-Start + Self-Play) 에이전트를 학습시키고, 로컬에서는 게임 프로세스 메모리/바이너리를 건드리지 않는 **읽기 전용 어드바이저(실시간 추천 HUD 오버레이)**로 활용하는 End-to-End 파이프라인 구축.
* **엄격한 안전 경계:**
  * 게임 클라이언트 바이너리(`.dll`, `.exe`, `.unity3d`) 역분석·언패킹·후킹·메모리 읽기 절대 금지.
  * 마우스/키보드 자동 입력 금지(`advisory_only=True`: 추천 행동 텍스트/ID만 표시, `src/cv_stub_and_guard.py`의 `SafetyPolicy`로 강제).
  * 모든 밸런스 수치는 코드에 하드코딩하지 않고 `configs/mcgg_config.json` 및 `db/`에서 로드.
  * 동결 스키마/불변식: `schema_version = "2.6.3"`, `obs_n = 1712`, `action_n = 65`, 총 공유 풀 불변식 `sum(pool_remaining) + held - minted_clone_copies == 914`.

---

## 2. 시스템 구성 (파일별 최신 현황, v2.7.9)

### A. 데이터베이스 (`db/`) & 설정 (`configs/`)
* **`configs/mcgg_config.json`**: 전체 규칙, 7+ 피처 플래그, 21명 지휘관 파라미터(12/16 패치: `Gusion` 설명 동기화, `Ruby` 낫 `1.9`/`0.45`), **정밀 보정된 212장 Go Go Card 카탈로그**(`sim_enabled=176`, `ocr_corrupted=0`, 28종 `grant_specific_crystal_synergy` Badge/Blessing, 유한 2라운드 `temp_gold_per_round`, `commander_shield_gain`, `random_gold_choices`, 21/21 대칭 `exclusive_commander_id` + `Alice`/`Lunox`/`Ruby` `exclude_commander_id` 일반→전용 변환, `min_round=7`, 13종 `synergy_modifier`, 12종 `hero_modifier`), 보정된 성급별 영웅 스킬 계수(`Aldous` `shield_basis="atk"`, `Karina` `3.88/4.39`, `Irithel` `3.21`, 1★ 무변경), `Titan` 4/6티어 조정, 6종 아이템 아키타입 + 4대 코어 아이템 패시브, 불/물 배틀스펠, `max_prep_actions_per_round = 22`, 배치-정렬 보상 저장.
* **`configs/meta_comps.json`**: 시즌 8 메타 덱 10종(핵심/플렉스 유닛, 목표 시너지, 메인 캐리, 권장 배치). `MetaCompBot`과 실시간 오버레이 목표 덱 가이드가 공유.
* **`configs/cv_rois.json`**: 화면 해상도 비율 기반 ROI 좌표(상점 5칸, 벤치 8칸, 보드, 라운드 필, 골드/HP/레벨, 장비 선택 팝업, 지휘관 스킬 버튼).
* **`db/`**: `units_db.json`(53유닛, 52/52 비-Alpha 1/2/3★ 실측, 53/53 마나 실측, 공식 영문 명칭), `synergies_db.json`(20종), `commanders_db.json`(21명, Ling 포함), `emblems_db.json`(7종), `cards_db.json`(212장), `items_db.json`(155건), `shop_odds.csv`, `encyclopedia_rules.yaml`.

### B. 시뮬레이션, 전투 & RL 엔진 (`src/`)
* **`src/state_schema.py`**: `obs_n = 1712`, `action_n = 65` 동결 스키마, `legal_action_mask`(풀벤치 자동합체, 보드 회수/매도, 포메이션 전환, 장비/크리스탈/카드/지휘관 액티브 스킬 `action=64`, Alice `2★+` `alice_stackable` 판정), 공용 캐리 3템 몰아주기 선택기(`select_optimal_item_target`), 방진 포메이션 배치기(`apply_team_formation`, 대-암살자 미끼 `(0,6)` / 캐리 `(0,0)`).
* **`src/sim_env.py`**: 8인 공유 풀(`914`장 보존 + 4G/5G 3★ 미러 클론 오버플로우 추적), 본인 3★ 보유 유닛 상점 개인 제외, Stage II/III/IV 초이스 매직 크리스탈(제한 5시너지 제외 + 구간 돌파 우선), Alice `1★` 합체 우선 및 `2★+` 직접 스택 규칙.
* **`src/combat_sim.py`**: `7×6` 충돌 없는 공간 틱(`0.5s`) 전투, `DEF/(DEF+120)` 방어 공식, `>= 20.0s` 오버타임 가속 + 치유 50% 감쇠, 안정 인덱스 `locked_target_idx` 포커스 파이어, 22+ 검증 전투 메커니즘(10-FAIRY TAIL 원소비, 10-Starbelle 3빔, 6종 Titan 슈퍼메카 특성, 4대 코어 아이템 패시브, Kagura 유닛/지휘관 피해 양쪽 치명타 우산 1 HP 생존).
* **`src/commander_engine.py` & `src/card_engine.py`**: 21명 전 지휘관(액티브 10 + 패시브 11) 및 212장 Go Go Card(`176`장 활성, 시너지 지정 크리스탈, 유한 Payday, 지휘관 실드, 일반→전용 카드 변환, 공용 설정 기반 카드 평가기 `score_card_offer`) 생명주기 관리.
* **`src/lobby_bots.py` & `src/meta_comps.py`**: EconomyBot(페어 유지 + 대-암살자 스카우팅) + MetaCompBot(시즌 8 메타 덱 추구) + ONNX Self-Play 봇 혼합 로비.
* **`src/train_ppo.py`**: `SlotSharedMCGGExtractor`(LayerNorm + 점유 마스킹 + ReLU), 분리형 Actor/Critic 추출기, 에피소드 분할 `AdamW` BC Warm-Start(`MetaHybridBaseline` 기본 티처) + Pre-PPO 품질 게이트 + Actor-Freeze 코사인 LR + 50판 동일 시드 Best 중재 + ONNX Self-Play 품질 게이트 + `opset 17` ONNX export.
* **`src/synergy_experiment.py`**: 2-Stage CRN 병렬 지휘관×시너지(21×20 = 420셀, 14,910판) 실험기.

### C. 로컬 추론, 실시간 CV & 오버레이 (`src/`)
* **`src/local_infer_runner.py`**: `onnxruntime` 추론 + 1-Step 결정론적 준비 단계 Lookahead(`--lookahead-k`, `--lookahead-margin`) + **v2.7.5 3중 게이트 신뢰도 시너지 프라이어**(`target_active_rate >= 0.40`, `delta_vs_free >= 0.15`, `t_stat_vs_free >= 1.50`, `conf_scale = min(1.0, t_stat/2.5)`, 매도 스래싱 가드 `-0.5 * eff_w`) + 21명 동일시드 지휘관 벤치마크 CLI.
* **`src/cv_adapter.py` & `src/overlay_advisor.py`**: 53유닛/20시너지 템플릿 매칭, 라운드/골드/HP/레벨 OCR, 연결요소 기반 `1★/2★/3★` 성급 판별(실제 스크린샷 `24/24` 1★, `Angela 2★`, `Cici 3★` 검증), `PREP`/`COMBAT`/`GO_GO_BOX` 모드 전환, Win32 클릭스루(`F8`) HUD 오버레이(활성률 `>= 40%` Top-3 시너지 + `[+Δ]` 유의 태그, 목표 메타 덱 및 배치 가이드, 장비/지휘관 스킬 알림).
* **`src/replay_extractor.py`**: 오프라인 `.mp4`/프레임 수동 리플레이에서 상태 차분으로 합법 행동(`0..64`)을 역추론해 BC 학습용 `.jsonl`/`.npz` 추출.
* **`verification/verify_pipeline.py`**: 학습 코드와 완전히 분리된 통합 검증 스위트 (현재 **Exit Code `0`**).

---

## 3. 실전 게임 적용 워크플로우 (End-to-End Blueprint)

```text
[1. Offline Data & Rules]
  db/ (53 Heroes, 20 Synergies, 21 Commanders, 7 Emblems, 212 Cards, 155 Items)
  configs/ (mcgg_config.json, meta_comps.json, cv_rois.json)
                                   │
                                   ▼
[2. Colab GPU RL Training (colab_bootstrap.ipynb)]
  MCGGSimEnv (obs=1712, act=65, 914 pool)
    ──▶ Stage 1: MetaHybrid BC (600 ep) ──▶ Actor-Freeze + Cosine MaskablePPO (1M steps)
    ──▶ Stage 2: ONNX Self-Play (+500k steps, Quality-Gated)
    ──▶ checkpoints/best/ppo_mcgg_best.onnx (50-ep AvgPlace 2.34 / Top4 84% / Win1 52%)
                                   │
                                   ▼
[3. Zero-Retraining Inference Boost & Experimentation]
  synergy_experiment.py (14,910-ep 2-Stage CRN) ──▶ checkpoints/synergy_experiment.json
  local_infer_runner.py (ONNX + k=3 Lookahead + 3-Gate Confidence Priors)
                                   │
                                   ▼
[4. Local Advisory-Only Live HUD (launch_advisor.bat)]
  Live Game Screen ──▶ cv_adapter.py (ROI/OCR/Star Detector)
                   ──▶ cv_stub_and_guard.py (No Memory Read / No Auto-Input)
                   ──▶ local_infer_runner.py (onnxruntime)
                   ──▶ overlay_advisor.py (Win32 Click-Through HUD: Top-3 Actions + Meta Comp + Top-3 Synergies)
```

---

## 4. 객관적 완성도 평가 및 정직한 Sim-to-Real 한계 (v2.7.9)

| 영역 | 완성도 | 구현 완료 및 검증 사항 | 남은 근사 / 보완 과제 |
| :--- | :---: | :--- | :--- |
| **정적 게임 DB (`db/`, `configs/`)** | **95%** | 53유닛(52/52 1/2/3★ + 53/53 마나), 20시너지, 21지휘관, 7엠블럼, 212카드, 155아이템, 시즌 8 메타 덱 10종 구축 완료. | 일부 특수 카드 세부 수치 및 패치 변동 시 주기적 갱신 필요. |
| **경제·풀·지휘관·카드 (`sim_env`, `commander_engine`, `card_engine`)** | **95%** | Lv.3 시작, 914 공유풀 + 4G/5G·3★ 영웅증강 미러 오버플로우, 본인 3★ 상점 제외, 21명 전 지휘관(Alice 1★ 합체 우선 포함), **전체 212장 Go Go Card 카탈로그** + `hero_card_modifiers`, 7엠블럼, 불/물 배틀스펠, 초이스 크리스탈 구현. | 212장 전체 카드를 6대 표준 `obs_archetype_id`로 매핑해 `obs_n=1712` 동결; 일부 특수 지휘관 전용 카드는 동급 골드/스탯 파라미터로 근사; 7엠블럼은 전투 반영하되 관측 벡터 제외. |
| **전투 시뮬레이션 (`combat_sim.py`)** | **85%** | `7×6` 공간 틱, `DEF/(DEF+120)`, `>=20s` 오버타임, 포커스 파이어, 4대 코어 아이템 패시브, Kagura 유닛/지휘관 피해 우산 생존, 22+ 메커니즘 검증. | 53유닛 개별 투사체/범위 기하 대신 6종 스킬 템플릿(`single_burst`, `aoe_dmg`, `shield`, `heal`, `atk_buff`, `cc_burst`) + `0.5s` 틱 근사. |
| **상대 모델 (`lobby_bots.py`, `meta_comps.py`)** | **88%** | 8인 공유 풀, EconomyBot(페어/대-암살자 스카우팅) + MetaCompBot(시즌 8 10덱) + ONNX Self-Play 봇 패리티 구현. | 인간 상위 티어의 실시간 상대 보드 역스카우팅/후반 배치 심리전은 2종 포메이션(기본/대-암살자) 수준으로 근사. |
| **학습·추론·실험 (`train_ppo`, `local_infer_runner`, `synergy_experiment`)** | **95%** | Colab L4 Stage 1+2 완료(`ppo_mcgg.onnx`), 14,910판 CRN 실험, 1-Step Lookahead + 3중 게이트 신뢰도 프라이어 + 3-Way Ablation 검증 완료. | 현재 체크포인트(`ppo_mcgg.onnx`)는 v2.7.1 환경 학습본 → v2.7.5 환경 재학습 및 Lookahead의 `Alice`/`Franco`/`Wanwan` 평가 가중치 보정 여지 존재. |
| **실시간 CV & 오버레이 (`cv_adapter`, `overlay_advisor`, `replay_extractor`)** | **85%** | 53유닛/20시너지 매칭, 라운드 OCR, 1★/2★/3★ 성급 판별, 장비 팝업/Go Go Box/드래그 오클루전 방어, 클릭스루 HUD, 오프라인 리플레이 추출기 검증. | 다양한 해상도/DPI/스킨 환경에서의 장시간 실전 인게임 스트레스 테스트 및 자동 ROI 보정 고도화. |

---

## 5. v2.7.5~v2.7.6 Ablation 실측 요약 (630판/런, 동일 시드 `5000..5029`)

| 설정 | AvgPlace | Top4% | Win1% | Avg2★ | Avg3★ | AvgRew | 핵심 관찰 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **v2.7.5 Run A: Base (`k=1, prior=0.0`)** | 2.662 | 84.1% | 31.9% | 9.15 | 0.078 | +26.668 | Alice `1★` 합체 수정으로 `3.533 → 2.667` (+0.866, 21위→10위) |
| **v2.7.5 Run B: LA Only (`k=3, m=0.65`)** | 2.622 | **85.4%** | 30.5% | 9.54 | **0.143** | +27.660 | `Avg3★ +83%`, `Aamon(+0.700)`/`Kagura(+0.400)`/`Layla(+0.367)` 강세 |
| **v2.7.5 Run C: LA+Gated (`k=3, m=0.65, p=0.55`)** | **2.618** | 84.6% | **32.1%** | **9.63** | 0.141 | **+27.751** | 미통과 10명 `B→C = 0.000` 무회귀, `Alice(+0.467)`/`Franco(+0.200)`/`Layla(1.367)` 개선 |
| **v2.7.6 Run D: LA Only (`k=3, m=0.50`)** | 2.659 | 84.0% | 31.6% | 9.47 | 0.110 | +27.135 | `Wanwan(+0.533)`/`Minotaur(+0.634)`/`Alice(+0.467)`/`Lancelot(+0.166)` 회복; 구형 `v2.7.1` 정책의 액티브 스킬 오발로 `Aamon`/`Dyrroth`/`Franco` 하락 → Stage 3 Colab 적응 학습 필요 |
