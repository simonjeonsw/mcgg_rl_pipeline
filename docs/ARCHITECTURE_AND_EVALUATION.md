# Magic Chess: Go Go (MCGG) RL Assistant & Simulation Pipeline — 아키텍처, 현황 및 객관적 평가 보고서

> **작성 기준:** `C:\Users\User\Documents\mcgg_rl_pipeline` 실제 구현 코드, DB, 및 `verification/verify_pipeline.py` 실행 결과 기준 (과장/추정 없이 미구현 및 한계점 포함)

---

## 1. 프로젝트 개요 및 안전 경계 (Safety & Design Principles)

* **목적:** Magic Chess: Go Go(MCGG)의 실제 규칙과 데이터를 기반으로 Google Colab에서 강화학습(`MaskablePPO`) 에이전트를 학습시키고, 로컬에서는 게임 프로세스 메모리/바이너리를 건드리지 않는 **읽기 전용 어드바이저(추천 오버레이)** 형태로 활용할 수 있는 파이프라인 구축.
* **엄격한 경계:**
  * 게임 클라이언트 바이너리(`.dll`, `.exe`, `.unity3d`) 역분석·언패킹·후킹·메모리 읽기 금지 (`cv_stub_and_guard.py`의 `SafetyPolicy`로 강제).
  * 마우스/키보드 자동 입력 금지(`advisory_only=True`: 추천 행동 텍스트/ID만 출력).
  * 모든 게임 밸런스 수치는 코드에 하드코딩하지 않고 `configs/mcgg_config.json`에서 로드.

---

## 2. 현재까지 구축된 시스템 구성 (파일별 현황)

### A. 데이터베이스 (`db/`) & 설정 (`configs/`)
* **`configs/mcgg_config.json`**: 시뮬레이션용 핵심 규칙·밸런스 파라미터 저장.
  * 시작 조건: `Lv.3`, 초기 골드 `2`, 스타팅 유닛 `2G×2 + 1G×1`, 벤치 `8칸`, 체스판 `7×6` (내 진영 `7×3` / 상대 `7×3`), 총 `32라운드` (`I-1..I-4`, `II-1..II-7`, `III-1..III-7`, `IV-1..IV-7`, `V-1..V-7`).
  * 경제: 기본 수입 `5`, 승리 보상 `+1`, 이자 `10골드당 +2(최대 +4)`, 연승·연패 동일 보너스(`3:+1, 4:+2, 5+:+3`), 레벨업 골드 비용(`3→4:3` .. `9→10:74`).
  * 풀 수량: `1G:25, 2G:21, 3G:18, 4G:14, 5G:9, 7G:18`.
  * 승급: `1~5G` 3장 합체, `7G(Alpha)` 4장 합체(1★→2★ 및 2★→3★).
  * 방어력 공식: `Damage Reduction = DEF / (DEF + 120)` (11개 실측 표본으로 오차 0% 검증).
  * 2★/3★ 성장 배율: `2★` 전 코스트 공통 `HP 1.80x / ATK 1.50x`, `3★` 코스트별 실측 배율(`5G`의 경우 `HP 12.40x / ATK 3.23x`).
  * 매 판 랜덤 시너지: `Dragonslayer` 1골드 랜덤 1명 + 5골드 랜덤 1명 매 판 `reset()` 시 동적 부여.
* **`db/` (12개 구조화 파일)**:
  * `units_db.json / .csv` (53명: 1★ 실측 전수 + 23명 1/2/3★ 상세표 + `Hero_Images` 250개 아이콘 연결)
  * `synergies_db.json / .csv` (20종: 10 Faction + 10 Role, `Templates_Captured` 26개 아이콘 연결)
  * `cards_db.json / .csv` (220 슬롯: Blue/Purple/Orange Go Go Cards OCR 추출, `needs_manual_check: 11`)
  * `items_db.json / .csv` (155건: Items 121 + 배틀스펠/매직크리스탈 34, `needs_manual_check: 2`)
  * `commanders_db.json / .csv` (20명 커맨더 스킬 OCR 추출)
  * `encyclopedia_rules.yaml`, `shop_odds.csv`, `db_manifest.xml`, `db_status.ini`

### B. 시뮬레이션 및 RL 엔진 (`src/`)
* **`src/state_schema.py`**:
  * 동적 관측 벡터: **`obs_n = 340`** (라운드/HP/골드/레벨/EXP/유닛수/수용량 + 상점 5슬롯 원핫 + 벤치 8칸 + 보드 최대 10칸 + 20개 시너지 카운트 + 아이템/크리스탈 가방 상태 + Go Go Card 페이즈 상태).
  * 동적 이산 행동 공간: **`action_n = 34`**:
    * `0`: `END_PREP`
    * `1..5`: `BUY_SHOP_SLOT_1..5`
    * `6`: `REROLL_SHOP`
    * `7`: `BUY_XP`
    * `8..15`: `DEPLOY_BENCH_1..8`
    * `16..23`: `SELL_BENCH_1..8`
    * `24..29`: `EQUIP_ITEM_1..6` (최대 3슬롯 장착)
    * `30`: `USE_CHOICE_MAGIC_CRYSTAL` (Stage II/III/IV 및 `IV-3` 획득 크리스탈 적용)
    * `31..33`: `PICK_GOGO_CARD_1`, `PICK_GOGO_CARD_2`, `REROLL_GOGO_CARDS` (`I-2`, `II-3`, `III-3`에서 로비 동일 랜덤 등급, 2장 제시, 리롤 2회, 택 1)
* **`src/sim_env.py`**: Gymnasium 호환 `MCGGSimEnv` (로컬 순수 Python fallback 포함).
* **`src/train_ppo.py`**: Google Colab용 `sb3_contrib.MaskablePPO` + `ActionMasker` + `CheckpointCallback`(주기 저장) + `ppo_mcgg.onnx` export.
* **`src/local_infer_runner.py`**: 경량 추론기 (`onnxruntime` 우선 → `MaskablePPO` `.zip` → `heuristic_fallback`), 항상 `legal_action_mask` 마스킹 및 `advisory_only: true` 출력.
* **`src/cv_stub_and_guard.py`**: 메모리 읽기/자동 입력 차단 가드 + JSON 스냅샷 파서 스텁.
* **`verification/verify_pipeline.py`**: 학습/정책과 완전히 독립된 검증 스크립트 (현재 모든 테스트 **exit code `0`** 통과).

---

## 3. 실전 게임 화면 연동 및 플레이 적용 가능 여부 (객관적 평가)

### Q1. "실전 게임 화면을 감안해서 만든 건가?"
* **부분적으로 맞음 (데이터/템플릿 준비 완료, 실시간 캡처 루프 미연결):**
  * `Hero_Images/` (250개 초상화)와 `Templates_Captured/` (20개 시너지 아이콘 + `Refresh1.png`, `free_refresh.png`, `item.png` 등 6개 UI 버튼), 그리고 화면 비율(벤치 8칸, 체스판 `7×6`) 및 스탯창 구조(`defend*.png`, `Unit_stats/*.png`)를 기준으로 상태 스키마와 CV 스텁을 설계했습니다.
  * **단, 현재 실제 화면을 실시간 캡처(`mss`/`DXCam`)해 `Hero_Images` 템플릿 매칭과 숫자 OCR(골드/HP/레벨/라운드)을 수행해 `raw_obs` JSON을 자동으로 뽑아주는 실시간 CV 어댑터 스크립트는 아직 작성되지 않았습니다.** 현재 `cv_stub_and_guard.py`는 JSON 스냅샷을 입력받는 인터페이스까지만 구현되어 있습니다.

### Q2. "학습시키고 실제 게임 플레이에 적용 가능한가? 어떻게 적용되는가?"
* **적용 방식 (권장 워크플로우):**
  1. **Colab 학습**: `colab_bootstrap.ipynb`로 Google Drive에 마운트 후 `MaskablePPO` 학습(예: 50만~100만 스텝) → `checkpoints/ppo_mcgg.onnx` 생성.
  2. **로컬 추론**: 학습된 `ppo_mcgg.onnx`만 로컬 PC로 가져와 `onnxruntime`으로 수 밀리초(ms) 단위로 추론 (`local_infer_runner.py`).
  3. **화면 어드바이저(예정)**: 로컬 화면 캡처(ROI OCR + 템플릿 매칭) → `parse_cv_observation_stub()` → `recommend_action()` → 화면 한쪽 투명 오버레이에 *"추천: 상점 2번 구매 / 리롤 / 경험치 구매"* 표시. (자동 클릭/메모리 접근 없음)

---

## 4. 객관적 완성도 평가 및 현재 한계점 (Sim-to-Real Gap)

| 영역 | 현재 완성도 | 객관적 한계 및 보완 필요 사항 |
| :--- | :---: | :--- |
| **정적 게임 DB (`db/`, `configs/`)** | **85%** | 53유닛, 20시너지, 20커맨더, 220카드 슬롯, 155아이템/스펠, 방어력·성장배율 DB화 완료.<br>단, 35개 상세표 중 12유닛의 2★/3★ 표는 OCR 누락(평균 배율 보간), 유닛별 `def` 및 스킬 상세 계수는 미연결. |
| **경제·상점·페이즈 규칙 (`sim_env.py`)** | **80%** | Lv.3 시작, 20골드 이자, 연승/연패, 7G 4합체, 크립 드랍, 크리스탈, Go Go Card 페이즈 구현 완료.<br>단, Go Go Box(`I-4`~`V-7` 체력순 선점) 인터랙티브 선택과 커맨더 패시브/액티브 스킬 효과는 아직 미구현. |
| **전투 시뮬레이션 (`_compute_board_power`)** | **40%** | 현재는 **총합 전투력 공식 비교(`sqrt(effective_hp * dps)`)** 방식. 실제 `7×3` 전열/후열 배치, 어그로, 사거리 이동, 마나 수급 및 스킬 발동/CC기는 시뮬레이션하지 않음. |
| **상대 모델 (Opponent Modeling)** | **35%** | 현재는 1인 환경에서 라운드 비례 합성 파워와 대결. 실제 8인 로비의 **공유 풀 고갈 경쟁, 겹치는 덱 피벗, Go Go Box 선점**이 반영되지 않음. |
| **학습/추론 파이프라인 (`train_ppo.py`)** | **90%** | `MaskablePPO`, `ActionMasker`, 주기적 체크포인트, `.onnx` export 및 `onnxruntime` 추론 구조 완성. (Colab 실전 대규모 학습 실행 전 단계) |
| **실시간 화면 인식 (`CV Adapter`)** | **25%** | `Hero_Images`·`Templates_Captured` 템플릿과 `SafetyPolicy` 가드는 준비됐으나, 실제 게임 창 ROI 캡처 + 템플릿 매칭 + OCR 파이프라인은 미구현. |

---

## 5. 전체 시스템 블루프린트 (End-to-End Blueprint)

```text
[1. Offline Data & Rules]
  Screenshot_data/ (578 files) ──▶ db/ (*.json, *.csv, *.yaml, *.xml, *.ini)
                                          │
                                          ▼
[2. Colab RL Training]          configs/mcgg_config.json (Feature Flags + Rules)
  MCGGSimEnv (obs=340, act=34) ──▶ ActionMasker ──▶ MaskablePPO (sb3-contrib)
                                                         │
                                    CheckpointCallback ◀─┼─▶ torch.onnx.export
                                    (Drive periodic)     │       (ppo_mcgg.onnx)
                                                         ▼
[3. Local Advisory Inference]
  Live Game Screen (7x6 board, 8 bench, 5 shop)
    ──▶ [TODO: ROI Capture + Template Matcher + OCR]
    ──▶ cv_stub_and_guard.py (No Memory Read / No Auto-Input)
    ──▶ local_infer_runner.py (onnxruntime + legal_action_mask)
    ──▶ Overlay UI: "Recommended Action" (Human decides & plays)
```

### 다음 고도화 우선순위 (권장 로드맵)
1. **단기 (바로 Colab 테스트):** 현재 상태로 `colab_bootstrap.ipynb`에서 10만~30만 스텝 학습을 돌려 보상 수렴과 `ppo_mcgg.onnx` 추론 속도 검증.
2. **중기 (시뮬레이션 정밀도 향상):**
   * `7×3` 전열/후열 배치 기반 간이 전투 루프(근접 앞라인 탱킹 + 원거리 후방 딜링 + 마나 100 도달 시 스킬 계수 발동) 추가.
   * 8인 로비 봇(공유 풀 공유 + Go Go Box 선점) 및 커맨더 스킬 패시브 적용.
3. **후기 (실전 화면 연동):** `Hero_Images` + `Templates_Captured` 기반 실시간 ROI 캡처/템플릿 매처 + 투명 오버레이 UI 구현.
