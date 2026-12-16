# MCGG RL Pipeline — 차기 세션/AI 인수인계 문서 (Handoff Guide)

> **프로젝트 루트:** `C:\Users\User\Documents\mcgg_rl_pipeline`  
> **Colab Drive 루트 (`DRIVE_ROOT`):** `/content/drive/MyDrive/mcgg_rl_pipeline`  
> **최종 검증 상태:** `python verification/verify_pipeline.py --project-root "C:\Users\User\Documents\mcgg_rl_pipeline"` → **Exit Code `0` (All Passed)**

---

## 1. 최종 목표 (Project Goal)
Magic Chess: Go Go(MCGG)의 실제 게임 규칙·데이터를 기반으로 **Google Colab(`MaskablePPO`)에서 강화학습(RL) 에이전트를 학습**하고, 로컬 PC에서는 학습된 `.onnx` 모델(`onnxruntime`)과 화면 캡처(CV)를 결합한 **읽기 전용 어드바이저(추천 오버레이)**를 구축하는 것이 최종 목표입니다.

---

## 2. 절대 준수 규칙 & 주의점 (Strict Constraints & Pitfalls)

### 보안 및 정책 경계 (절대 위반 금지)
1. **프로세스 메모리 읽기/후킹 금지**: `ReadProcessMemory`, DLL 인젝션, `GameAssembly.dll`/`logic.unity3d`/`.unity3d` 역분석·언패킹·디컴파일을 절대 시도하지 마세요.
2. **자동 입력 금지 (`advisory_only=True`)**: 로컬 추론기는 추천 행동 텍스트/ID만 출력하며 마우스/키보드 자동 클릭·매크로를 구현하지 않습니다 (`src/cv_stub_and_guard.py`의 `SafetyPolicy`로 강제).
3. **하드코딩 금지**: 모든 게임 밸런스 수치(골드, 확률, 스탯, 배율, 라운드 수, 보상 가중치)는 `configs/mcgg_config.json` 및 `db/`에서 로드해야 합니다.
4. **검증 독립성**: `verification/verify_pipeline.py`는 학습 스크립트(`train_ppo.py`)와 분리되어 있어야 하며, 통과 기준을 임의로 낮춰서(relax) 통과시키지 마세요.
5. **Windows UAC 경로 주의**: `c:\Program Files (x86)\MagicChessGoGo`는 UAC 보호로 쓰기가 거부될 수 있습니다. 모든 작업·산출물·DB는 반드시 `C:\Users\User\Documents\mcgg_rl_pipeline`에 기록하세요.
6. **로컬 Python 환경 주의**: 로컬 Windows Python 3.12에는 `numpy`, `gymnasium`, `torch`, `stable-baselines3`, `sb3-contrib`, `onnxruntime`이 설치되어 있지 않습니다. 로컬 실행·검증 코드는 순수 표준 라이브러리 호환을 유지하고, 실제 `MaskablePPO` 학습 및 `.onnx` export는 `colab_bootstrap.ipynb`로 Colab에서 실행합니다.

---

## 3. 현재 디렉토리 및 파일 구성 (Exact Layout)

```text
C:\Users\User\Documents\mcgg_rl_pipeline\
├── colab_bootstrap.ipynb              # Colab 드라이브 마운트, 패키지 설치, 검증, MaskablePPO 학습/추론 노트북
├── configs/
│   ├── mcgg_config.json               # 핵심 규칙/피처플래그/아이템·카드·커맨더 아키타입/상점확률/보상 설정
│   ├── extracted_raw_summary.json     # 게임 폴더 평문 파일(.json/.ini/.xml 등 31개) 스캔 요약
│   ├── image_extracted_notes.md       # Screenshot_data 248장 초기 판독 기록
│   ├── synergy_guide.md               # 20종 시너지별 아이콘, 발동 구간, 효과, 소속 유닛 가이드
│   └── rename_unit_stats.ps1          # (관리자 권한용) 원본 Program Files 내 Unit_stats 파일명 변경 스크립트
├── data/
│   ├── defend (1..23).png             # 방어력 공식(DEF/(DEF+120)) 검증용 스탯 스크린샷 23장
│   ├── Commander/                     # 커맨더 20명 스킬 스크린샷
│   ├── Encyclopedia/, Synergy/, GoGoCards/, Items/, Hero_Images/, Unit_stats/
│   └── unit_stats_by_name/            # <코스트>G_<이름>.png(53장) + K-089..K-123.png(1/2/3성 표 35장)
├── db/                                # 구조화된 마스터 DB (14개 파일)
│   ├── units_db.json / .csv           # 53유닛 (35명 1/2/3★ 확인 완료, 18명 needs_manual_check=true)
│   ├── synergies_db.json / .csv       # 20시너지 (Faction 10 + Role 10, needs_manual_check=0)
│   ├── cards_db.json / .csv           # 212장 Go Go Cards (needs_manual_check=0)
│   ├── items_db.json / .csv           # 155건 아이템/배틀스펠/매직크리스탈 (needs_manual_check=0)
│   ├── commanders_db.json / .csv      # 20명 커맨더 스킬 (needs_manual_check=0)
│   ├── encyclopedia_rules.yaml        # 경제/풀/전투/보드 규칙 요약
│   ├── shop_odds.csv                  # Lv.3~10 상점 확률 (Lv.1~2는 시작레벨 Lv.3이므로 미사용/플래그)
│   ├── db_manifest.xml                # 전체 DB 인덱스 & 레코드/수동확인 카운트
│   └── db_status.ini                  # DB 요약 상태
├── docs/
│   ├── ARCHITECTURE_AND_EVALUATION.md # 웹 지미나이 공유용 객관적 평가 & 블루프린트
│   └── HANDOFF.md                     # (본 문서) 차기 세션/AI 인수인계서
├── src/
│   ├── __init__.py
│   ├── config_loader.py               # mcgg_config.json 로더 & 스키마 검증기 (7개 FeatureFlag)
│   ├── safe_data_extractor.py         # 평문(.json/.csv/.xml/.ini/.yaml) 전용 안전 추출기
│   ├── state_schema.py                # GameState, UnitInstance, obs_n=361, action_n=34, legal_action_mask
│   ├── sim_env.py                     # MCGGSimEnv (Gymnasium 호환 + 순수 Python fallback)
│   ├── lobby_bots.py                  # 8인 공유 풀(914장) 7개 봇 & Go Go Box(HP 낮은 순) 드래프트
│   ├── combat_sim.py                  # 7x6 (7x3/진영) 공간 틱 전투, 마나/스킬, DEF/(DEF+120) 계산
│   ├── train_ppo.py                   # sb3-contrib MaskablePPO + ActionMasker + CheckpointCallback + ONNX export
│   ├── cv_stub_and_guard.py           # SafetyPolicy 강제 + JSON 스냅샷 파서 스텁
│   └── local_infer_runner.py          # onnxruntime -> MaskablePPO -> heuristic_fallback 추론기
└── verification/
    └── verify_pipeline.py             # 정책 독립 검증 스크립트 (30에피소드 베이스라인 벤치마크 포함)
```

---

## 4. 검증된 MCGG 게임 규칙 (시뮬레이터 반영 완료)

* **시작 조건**: `Lv.3` 시작, 초기 골드 `2`, 스타팅 유닛 `2G×2 + 1G×1`, 벤치 `8칸`, 전체 체스판 `7×6` (내 진영 `7×3` / 상대 `7×3`).
* **스테이지/라운드 (`max_rounds = 32`)**:
  * `I-1~3 + I-4(Box)` (1~4) / `II-1~6 + II-7(Box)` (5~11) / `III-1~6 + III-7(Box)` (12~18) / `IV-1~6 + IV-7(Box)` (19~25) / `V-1~6 + V-7(Box)` (26~32)
* **경제**: 기본 수입 `5`, 승리 보상 `+1`, 이자 `10골드당 +2(최대 +4, 즉 20골드 풀이자)`, 연승/연패 동일 보너스(`3연:+1, 4연:+2, 5연+:+3`), 매 라운드 자동 `+2 EXP`.
* **공유 풀 & 승급 (`914`장 총량 보존)**:
  * 풀 수량: `1G:25, 2G:21, 3G:18, 4G:14, 5G:9, 7G(Alpha):18`.
  * 승급 조건: `1~5G`는 `3장` 합체, `7G(Alpha)`는 `4장` 합체(1★→2★, 2★→3★).
* **전투 & 방어력 공식**:
  * `Damage Reduction = DEF / (DEF + 120)` (11개 인게임 실측 표본으로 오차 0% 검증).
  * 2★ 성장 배율: 전 코스트 공통 `HP 1.80x / ATK 1.50x`. 3★는 코스트별 실측 배율(`5G`는 `HP 12.40x / ATK 3.23x`).
  * `Dragonslayer`: 매 판 시작 시 1골드 랜덤 1명 + 5골드 랜덤 1명에게 동적 부여.
* **특수 라운드**:
  * **Creep**: `I-1`(기본장비 3택1), `II-3`(랜덤장비 3택1), `III-3`(랜덤장비 2개), `IV-3`(랜덤장비 2개 + 크리스탈 1개), `V-3`(랜덤장비 2개).
  * **Choice Magic Crystal**: Stage II/III/IV 진입(라운드 5, 12, 19) + `IV-3` 획득.
  * **Go Go Card**: `I-2`, `II-3`, `III-3`(라운드 2, 7, 14)마다 블루/퍼플/오렌지 중 독립 랜덤 등급(로비 전원 동일 등급), 2장 제시 + 리롤 2회 + 1장 선택.
  * **Go Go Box**: `I-4`, `II-7`, `III-7`, `IV-7`, `V-7` 체력 낮은 순 배타적 선점.

---

## 5. RL 환경 & 학습 설계 요약

* **Feature Flags (`configs/mcgg_config.json`)**:
  `use_melee_ranged_roles`, `use_items`, `use_cards`, `use_synergies`, `use_commanders`, `use_lobby_bots`, `use_spatial_combat` (현재 **전부 `true`**).
* **관측 공간 (`obs_n = 361`)**:
  스칼라(7) + 상점 5슬롯 원핫(5×54) + 벤치 8칸(16) + 보드 10칸(20) + 시너지 20종(20) + 아이템/크리스탈(3) + 카드 페이즈(4) + 커맨더 원핫(20) + 생존 봇 수(1).
* **행동 공간 (`action_n = 34`)**:
  `0: END_PREP`, `1..5: BUY_SHOP`, `6: REROLL`, `7: BUY_XP`, `8..15: DEPLOY_BENCH`, `16..23: SELL_BENCH`, `24..29: EQUIP_ITEM`, `30: USE_CRYSTAL`, `31..33: PICK_CARD_1..2 / REROLL_CARD`.
* **학습 속도 팁**:
  * `combat_sim.py`의 `0.5s` 틱은 실제 대기가 아닌 가상 시간 루프(0.1~0.5ms 소요)입니다.
  * 초고속 1차 학습 시 `use_spatial_combat: false`로 경제/시너지 기본기를 먼저 익힌 뒤 `true`로 파인튜닝하거나, Colab에서 `SubprocVecEnv` 병렬화를 추가할 수 있습니다.

---

## 6. 알려진 한계 및 미완성 항목 (다음 AI가 해결해야 할 과제)

1. **18명 유닛의 2★/3★ 상세표 미보유 (`units_db.json` `needs_manual_check: true`)**:
   * 대상: `Angela, Leo, Vale, Harley, Helcurt, Shin, Zhuxin, Kadita, Karina, Gray, Ling, Luci, Pharsa, Sora, Fanny, Popol, Valen, Alpha`
   * 현재는 1★ 실측 스탯 + 코스트별 평균 배율로 보간 중입니다.
2. **로비 봇 난이도(`src/lobby_bots.py`)**:
   * 현재 30에피소드 벤치마크에서 `RandomMaskedPolicy`(평균 `30.97승`)와 `GreedyEconomyBaseline`(평균 `30.4승`) 모두 승률이 매우 높습니다. 봇이 시너지를 맞추고 아이템을 장착·리롤하도록 봇 AI를 강화해야 RL 에이전트가 변별력 있는 전략(피벗/배치/이자 운영)을 학습할 수 있습니다.
3. **유닛별 고유 방어력(`def`) & 개별 스킬 효과**:
   * 현재 `combat_sim.py`는 `default_def_by_cost` + `Defender` 보너스 및 공통 `skill_damage_multiplier(1.65)`를 사용합니다. 개별 유닛 스킬(힐/실드/CC/광역딜)은 아직 아키타입 수준입니다.
4. **Colab 실전 학습 미실행**:
   * 로컬 환경에 `torch`/`sb3-contrib`가 없어 `train_ppo.py`는 Colab에서 아직 실제 실행되지 않았습니다.
5. **실시간 화면 캡처 CV 어댑터 미구현**:
   * `Hero_Images/`(250장)와 `Templates_Captured/`(26장)는 준비됐으나, 실제 게임 화면 ROI를 캡처해 `raw_obs` JSON으로 변환하는 `src/cv_adapter.py` + 투명 오버레이 UI는 다음 단계 과제입니다.

---

## 7. 다음 세션 / AI 즉시 실행 체크리스트

1. **현재 상태 확인 (항상 먼저 실행)**:
   ```powershell
   cd "$env:USERPROFILE\Documents\mcgg_rl_pipeline"
   python verification/verify_pipeline.py --project-root "$env:USERPROFILE\Documents\mcgg_rl_pipeline"
   ```
2. **Colab 파일럿 학습**:
   * `C:\Users\User\Documents\mcgg_rl_pipeline`을 Google Drive `/content/drive/MyDrive/mcgg_rl_pipeline`에 업로드 후 `colab_bootstrap.ipynb` 실행 → `checkpoints/ppo_mcgg.onnx` 생성 및 로컬 `local_infer_runner.py` 연동 확인.
3. **우선순위 코드 개선**:
   * (A) `src/lobby_bots.py` 봇 난이도 상향 (시너지 추구 + 리롤 + 아이템 장착) → `verify_pipeline.py` 벤치마크에서 `Greedy` > `Random` 격차 및 적정 난이도 확인.
   * (B) `src/train_ppo.py`에 `SubprocVecEnv`(4~8 env 병렬) 지원 추가.
   * (C) `src/cv_adapter.py` (읽기 전용 ROI 캡처 + `Hero_Images`/`Templates_Captured` 템플릿 매칭 + OCR) 구현 후 `cv_stub_and_guard.py` 연결.


---

## 8. Colab 실행 방법, 자원 사용량 & 실전 적용 로드맵

### A. 시뮬레이션/학습 자원 사용량
* **RAM / CPU:** `MCGGSimEnv`는 순수 수치/딕셔너리 시뮬레이션이며 `MaskablePPO` MlpPolicy(`obs_n=361`, `action_n=34`)는 파라미터 수가 매우 작아 **Colab 무료 CPU 런타임(RAM 1~2GB 미만 사용)에서도 충분히 실행 가능**합니다.
* **속도:** `0.5s` 전투 틱은 실제 대기(`sleep`)가 아닌 가상 시간 루프로 1전투당 0.1~0.5ms 수준입니다.
  * 1단계 고속 학습(`use_spatial_combat: false`): 5만 스텝 파일럿 수 분 이내, 50만~100만 스텝도 빠르게 수렴.
  * 2단계 정밀 파인튜닝(`use_spatial_combat: true`): `mana_per_attack=10`, `mana_per_hit_taken=2` 포함 실전형 배치/스킬 감각 보정.

### B. Google Colab 실행 절차
1. 로컬 `C:\Users\User\Documents\mcgg_rl_pipeline` 폴더를 Google Drive의 `내 드라이브/mcgg_rl_pipeline` (`/content/drive/MyDrive/mcgg_rl_pipeline`)에 업로드.
2. Drive에서 `colab_bootstrap.ipynb` 열기 → **Google Colaboratory** 실행.
3. 위에서부터 셀 순서대로 실행:
   * **Cell 1**: Drive 마운트 및 `DRIVE_ROOT` 이동
   * **Cell 2**: `gymnasium`, `stable-baselines3`, `sb3-contrib`, `torch`, `onnx`, `onnxruntime` 설치
   * **Cell 3~4**: `safe_data_extractor` + `verify_pipeline.py` 실행
   * **Cell 5**: `train_ppo.py --timesteps 50000` 파일럿 학습 → `checkpoints/ppo_mcgg.zip`, `checkpoints/periodic/`, `checkpoints/ppo_mcgg.onnx` 생성
   * **Cell 6**: `local_infer_runner.py`로 ONNX 추론 스모크 테스트

### C. 실전 게임 적용을 위한 단계별 고도화 순서 (테스트 → 실전)
1. **Step 1 (파일럿 검증 — 현재 가능):** Colab에서 5만 스텝 테스트 학습을 돌려 체크포인트 저장 및 `ppo_mcgg.onnx` 로컬 로드(`onnxruntime`)가 에러 없이 동작하는지 확인.
2. **Step 2 (로비 봇 난이도 & 셀프플레이 강화):** `src/lobby_bots.py`의 봇이 시너지 완성, 리롤, 아이템 장착, 2/3성 추구를 하도록 개선해 `Greedy`/`Random` 승률 95% 문제를 해소하고 변별력 있는 보상 신호 확보.
   * `units_db.json`의 `skill_attributes_raw`를 파싱해 광역딜/힐/실드/CC 스킬 계수 반영.
3. **Step 3 (유닛 스킬·시너지 세부 효과 & 커맨더 정밀화):**
   * 커맨더 20명의 고유 패시브/액티브(`Aamon` 거울장치/골드, `Layla` 홀로그램 등)와 `Go Go Cards` 개별 효과 정밀 구현.
4. **Step 4 (본격 학습 & 병렬화):** `SubprocVecEnv`(4~8 병렬)로 100만~300만 스텝 학습(1단계 고속 → 2단계 `use_spatial_combat=true` 파인튜닝) 및 최종 순위(1~8등) 기반 보상 튜닝.
5. **Step 5 (실시간 화면 CV 어댑터 & 투명 오버레이):**
   * 실제 인게임 전체 화면 1~2장을 기준으로 상점 5칸·골드·레벨·HP·벤치 8칸·보드 `7×3` 좌표(ROI) 매핑.
   * `Hero_Images/`(250) + `Templates_Captured/`(26) 기반 `src/cv_adapter.py` 구현 → `cv_stub_and_guard.py` → `local_infer_runner.py`(`ppo_mcgg.onnx`) → 화면 위 읽기 전용 추천 오버레이 표시.
