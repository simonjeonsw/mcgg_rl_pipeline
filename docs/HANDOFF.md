# MCGG RL Pipeline — 차기 세션/AI 인수인계 문서 (Handoff Guide, v2.8.1 Golden Freeze)

> **프로젝트 루트:** `<project_root>` (이식형 상대 경로 전면 적용)  
> **Colab Drive 루트 (`DRIVE_ROOT`):** `/content/drive/MyDrive/mcgg_rl_pipeline`  
> **현재 버전:** **`v2.8.1` (v3.0-READY Pre-Training Golden Freeze)** (`schema_version = "2.6.3"`, `obs_schema_version = "2.6.3"` 시 `obs_n = 1712` 동결 / `"3.0.0"` 시 `obs_n = 1759`, `action_n = 65`, 공유 풀 불변식 `914`장 동결, **37명 지휘관·17종 전용 아이템·195/212 활성 카드·완전 물/마 분리·계층화 BC·ONNX 차원 자동감지**)  
> **최종 검증 상태:** `python verification/verify_pipeline.py` → **Exit Code `0` (19/19 Suites All Passed)**

---

## 1. 최종 목표 (Project Goal)
Magic Chess: Go Go(MCGG)의 실제 게임 규칙·데이터를 기반으로 **Google Colab(`MaskablePPO`, BC Warm-Start + Self-Play)에서 강화학습(RL) 에이전트를 학습**하고, 로컬 PC에서는 학습된 `.onnx` 모델(`onnxruntime`)과 실시간 화면 캡처(CV)를 결합한 **읽기 전용 어드바이저(추천 HUD 오버레이)**를 구축·고도화하는 것이 최종 목표입니다.

---

## 2. 절대 준수 규칙 & 동결 불변식 (Strict Constraints & Frozen Invariants)

### 보안 및 정책 경계 (절대 위반 금지)
1. **프로세스 메모리 읽기/후킹 금지**: `ReadProcessMemory`, DLL 인젝션, `GameAssembly.dll`/`logic.unity3d`/`.unity3d` 역분석·언패킹·디컴파일을 절대 시도하지 마세요.
2. **자동 입력 금지 (`advisory_only=True`)**: 로컬 추론기 및 오버레이는 추천 행동 텍스트/ID만 출력하며 마우스/키보드 자동 클릭·매크로를 구현하지 않습니다 (`src/cv_stub_and_guard.py`의 `SafetyPolicy`로 강제 — **`src/cv_stub_and_guard.py`는 절대 수정 금지**).
3. **하드코딩 금지**: 모든 게임 밸런스 수치(골드, 확률, 스탯, 배율, 라운드 수, 보상 가중치)는 `configs/mcgg_config.json` 및 `db/`에서 로드해야 합니다.
4. **검증 독립성**: `verification/verify_pipeline.py`는 학습 스크립트(`train_ppo.py`)와 분리되어 있어야 하며, 통과 기준을 임의로 낮춰서(relax) 통과시키지 마세요.
5. **Windows UAC 경로 주의**: `c:\Program Files (x86)\MagicChessGoGo`는 UAC 보호로 쓰기가 거부될 수 있습니다. 모든 작업·산출물·DB는 반드시 `C:\Users\User\Documents\mcgg_rl_pipeline`에 기록하세요.
6. **로컬 vs Colab Python 환경**:
   - 로컬 Windows Python 3.12에는 `numpy`, `onnxruntime`, `cv2`, `mss`, `PIL`, `yaml`이 설치되어 있어 **로컬 ONNX 추론, CV 어댑터, 오버레이, 시너지/지휘관 벤치마크, `verify_pipeline.py`** 실행이 가능합니다.
   - `torch`, `stable-baselines3`, `sb3-contrib`, `gymnasium`은 미설치 상태이므로 실제 `MaskablePPO` 학습 및 `.onnx` export는 `colab_bootstrap.ipynb`로 Colab GPU(L4/A100)에서 실행합니다.

### 절대 동결 불변식 (NON-NEGOTIABLE)
- `schema_version == "2.6.3"`
- `obs_n == 1712`, `action_n == 65`
- 공유 풀 불변식: `sum(pool_remaining.values()) + total_held_copies - total_minted_clone_copies == 914` 및 `0 <= pool_remaining[uid] <= pool_sizes_by_cost[cost]` 상시 유지.

---

## 3. 현재 디렉토리 및 파일 구성 (v2.7.9)

```text
C:\Users\User\Documents\mcgg_rl_pipeline\
├── colab_bootstrap.ipynb              # Colab 드라이브 마운트, 패키지 설치, Stage 1 BC->PPO, Stage 2 Self-Play, Eval-Only
├── launch_advisor.bat                 # 로컬 읽기 전용 실시간 HUD 오버레이 원클릭 실행기 (F7/F8/F9/F10)
├── MCGG_FULL_CODE_AND_DB_BUNDLE.txt   # 전체 소스/설정/DB 통합 번들 (외부 AI 검토/공유용)
├── checkpoints/                       # (.gitignore) 학습된 .onnx/.zip 모델, train_metrics.json, CRN/Ablation 벤치마크
│   ├── ppo_mcgg.onnx / .zip           # Colab L4 Stage 2 Self-Play 완료 모델
│   ├── best/ppo_mcgg_best.onnx / .zip # 50판 동일시드 평가 최우수 체크포인트 (AvgPlace 2.34 / Top4 84% / Win1 52%)
│   ├── self_play_opponent.onnx        # Self-Play 상대 스냅샷
│   ├── train_metrics.json             # 최신 학습/평가 메트릭
│   ├── synergy_experiment.json/.txt   # 14,910판 2-Stage CRN 지휘관×시너지 실험 결과 (로컬 프라이어 소스)
│   ├── commander_benchmark*.json/.txt # 21명 지휘관 성능 벤치마크 리포트
│   └── ablation_v275_*.json           # v2.7.5 3-Way Ablation 결과 (base / la_only / la_gated_prior)
├── configs/
│   ├── mcgg_config.json               # 마스터 규칙/피처플래그/21지휘관/25카드/4아이템패시브/배틀스펠/보상 설정
│   ├── meta_comps.json                # 시즌 8 메타 덱 10종 (MetaCompBot & Overlay 목표 덱 가이드 공유)
│   ├── cv_rois.json                   # 실시간 게임 창 ROI 좌표 및 창 타이틀 키워드
│   └── synergy_guide.md, image_extracted_notes.md, extracted_raw_summary.json, rename_unit_stats.ps1
├── db/                                # 마스터 DB (JSON + CSV/YAML/XML/INI)
│   ├── units_db.json                  # 53유닛 (52/52 비-Alpha 1/2/3★ 검증, 53/53 마나 검증, 공식 명칭)
│   ├── synergies_db.json              # 20시너지 (Faction 10 + Role 10)
│   ├── commanders_db.json             # 21명 지휘관 (Ling 포함, 액티브 10 + 패시브 11)
│   ├── emblems_db.json                # 7종 지휘관 엠블럼
│   ├── cards_db.json                  # 212장 Go Go Cards 카탈로그
│   ├── items_db.json                  # 155건 아이템/배틀스펠/매직크리스탈
│   └── encyclopedia_rules.yaml, shop_odds.csv, db_manifest.xml, db_status.ini, unmapped_stat_tables.json
├── docs/
│   ├── HANDOFF.md                     # (본 문서) 최신 v2.7.5 인수인계서
│   ├── ARCHITECTURE_AND_EVALUATION.md # 시스템 아키텍처, 완성도 평가, Sim-to-Real 분석 보고서
│   └── REALISM_AUDIT_AND_ROADMAP.md   # v2.7.1~v2.7.5 세부 감사 기록, 벤치마크 및 학습/운용 절차
├── src/
│   ├── __init__.py
│   ├── config_loader.py               # mcgg_config.json 로더 & 스키마 검증기
│   ├── safe_data_extractor.py         # 평문(.json/.csv/.xml/.ini/.yaml) 전용 안전 추출기
│   ├── state_schema.py                # GameState, UnitInstance, obs_n=1712, action_n=65, legal_action_mask, select_optimal_item_target
│   ├── sim_env.py                     # MCGGSimEnv (8인 공유풀, 914 불변식, 배치-정렬 보상, Alice 2★+ 스택 규칙)
│   ├── combat_sim.py                  # 7x6 공간 틱 전투, 오버타임, 포커스 파이어, 4대 코어 아이템 패시브, Kagura 지휘관피해 우산 보호
│   ├── commander_engine.py            # 21명 지휘관 액티브/패시브 엔진 (Alice/Aamon/Kagura/Ling/Layla/Valir 등)
│   ├── card_engine.py                 # 212장 Go Go Card 엔진 (176장 활성, 시너지 지정 크리스탈, 유한 Payday, 지휘관 실드, score_card_offer)
│   ├── lobby_bots.py                  # 8인 공유풀 7개 봇 (EconomyBot + MetaCompBot + Self-Play ONNX 봇)
│   ├── meta_comps.py                  # 시즌 8 메타 덱 매처 & MetaCompBot 정책 (max_prep=22)
│   ├── train_ppo.py                   # SlotSharedMCGGExtractor + Decoupled Actor/Critic + AdamW BC->PPO + Self-Play + ONNX export
│   ├── synergy_experiment.py          # 2-Stage CRN 21×20 병렬 시너지 실험기 (Windows spawn-safe)
│   ├── local_infer_runner.py          # ONNX 추론 + 1-Step Lookahead + 3중 게이트 신뢰도 시너지 프라이어 + 지휘관 벤치마크 CLI
│   ├── cv_stub_and_guard.py           # [수정 금지] SafetyPolicy(advisory_only=True) 가드 & 스냅샷 파서
│   ├── cv_adapter.py                  # 실시간 ROI 캡처, 53유닛/20시너지/라운드 OCR, 연결요소 1★/2★/3★ 성급 판별기
│   ├── overlay_advisor.py             # Win32 클릭스루(F8) 실시간 HUD 오버레이 (활성률>=40% Top-3 시너지 + [+Δ] 태그)
│   └── replay_extractor.py            # 오프라인 .mp4/프레임 리플레이 → 상태차분 액션 추출 → BC .npz 생성기
└── verification/
    └── verify_pipeline.py             # 정책/학습 독립 통합 검증 스위트 (3,250+줄, v2.7.5 회귀 테스트 포함)
```

---

## 4. 핵심 시뮬레이터 & 추론기 구현 요약 (v2.7.5 기준)

* **경제 & 로비 패리티**: `Lv.3(xp=4)` 시작, 초기 `2G`, 스타팅 `2G×2 + 1G×1`, 기본 수입 `5G`, 이자 `+2/10G(최대 4G)`, 연승/연패(`3/4/5+ → +1/+2/+3G`), 승리 `+1G`, 라운드당 자동 `+2 EXP`, 100% 판매 환불, `max_prep_actions_per_round = 22`, 본인 3★ 보유 유닛 상점 개인 제외.
* **공유 풀 & 미러 오버플로우**: `914`장(`1G:25, 2G:21, 3G:18, 4G:14, 5G:9, 7G(Alpha):18`). `Alpha`는 `shop_rollable=false`로 `SPECTRE` 래더 전용. `allow_pool_overflow_on_clone=true`로 4G/5G 3★ 미러 클론 시 `cloned_copies`/`minted_clone_copies`를 분리 추적해 항상 `914` 불변식 유지.
* **전투 & 21명 지휘관**:
  * `DEF/(DEF+120)` 방어 공식, `>= 20.0s` 오버타임(공속/피해 가속 + 치유 50% 감소), `locked_target_idx` 포커스 파이어, 4대 코어 아이템 패시브(`anti_heal`, `armor_shred`, `max_hp_burn`, `revive_once`), 7종 엠블럼, 불/물 배틀스펠.
  * **v2.7.5 핵심 수정**:
    * **Alice 1★ Merge-Lock 해제**: `alice_fav_uid` 상점 구매 가로채기(`alice_stacks += 1`)를 `star >= 2`로 제한 → 1★ 축복 유닛이 스택을 보존한 채 2★ 합체 후 스택 누적.
    * **Kagura 지휘관 피해 우산 보호**: `_apply_commander_damage`에서 Layla 레이저 등 치명적 지휘관 피해에도 우산 실드(`hp=1.0` 생존)가 정상 발동.
  * **v2.7.7~v2.7.9 공식 12/16 밸런스 패치, 212장 카드 정밀 보정 & Pre-Fresh-Training 마감**:
    * **학습 핫픽스 (`train_ppo.py`, `colab_bootstrap.ipynb`)**: `--resume` + `--lr-schedule cosine` 시 `resume_start_frac` 기반 스테이지 로컬 진행률 리매핑 + `stage_freeze_frac` 전달(조기 LR 감쇠 차단), Self-Play 품질 게이트 폴백 경로 탐색(`fallback_metrics_paths`), Colab 원클릭 GitHub `git pull` 셀(`git_sync_cell_01`) + Stage 1/2 `--eval-freq 50000 --eval-episodes 30` 동기화.
  * **v2.8.0 / v3.0-PREP (37명 지휘관·전용 아이템 연동 + P0 시뮬레이터 완성 + P1 v3.0 학습 인프라)**:
    * **37명 지휘관 & 17종 전용 아이템 (`scripts/sync_commanders_and_items.py`, `commander_engine.py`, `combat_sim.py`, `state_schema.py`)**: `data/Commander/`의 신규 16명(`angela`, `brody`, `diggie`, `freya`, `johnson`, `kalea`, `karina`, `lukas`, `luo_yi`, `lylia`, `miya`, `odette`, `popol_and_kupa`, `vexana`, `yu_zhong`, `zilong`) DB/엔진/전투 훅 추가 및 `db/items_db.json` 전용 아이템 6종(`item_karina_twinblades`, `item_great_dragon_spear`, `item_essence_core`, `item_lunar_longbow`, `item_chous_sash`, `item_plunderers_claw`) 매칭·연동. 신규 지휘관 전용 Go Go Card 10장 자동 해금(`sim_enabled_cards = 186/212`, `31`장 지휘관 전용 카드 활성).
    * **Phase 1 P0 시뮬레이터 정밀화 (`scripts/sync_units_skills.py`, `combat_sim.py`, `card_engine.py`, `mcgg_config.json`, `cv_rois.json`)**: `level_xp_thresholds`(`1:0..10:235`) ↔ `upgrade_gold_cost_by_level` 완전 일치; `CombatActor` 물리(`physical_atk`)/마법(`magic_atk`) 공격력 및 `damage_type`/`scaling_stat` 완전 분리(`weapon_master`→물리, `mage`→마법); `db/units_db.json` OCR `"0/0"` 제거 + 8개 오분류 스킬(`juvia`, `masha`, `natsu`, `ling`, `bruno`, `lita`, `uranus`, `popol`) 교정 + `scale_by_star`/3★ 마나/`start_adjacent_buff`(`grock`/`jaw`/`vale`/`miya`) 반영; 연속 서브틱 공격 누적기(`attack_accum`, `max_attacks_per_tick=6`, Kimmy `3.067`/초 검증); Go Go Card 역전 수정(`reinforcement_plus` 2★ 4G, `premium_client_ii`/`golden_era` 상향, Purple `Purest Power II` 명칭 교정); 중복 `commander_emblems`/HSV 키 제거 및 모든 절대경로 상대경로화.
    * **Phase 2 P1 v3.0-PREP 학습·오버레이 인프라 (`state_schema.py`, `sim_env.py`, `lobby_bots.py`, `train_ppo.py`, `overlay_advisor.py`)**: `--obs-schema-version` (`"2.6.3"` `obs_n=1712` 동결 / `"3.0.0"` `obs_n=1759`: 37지휘관 + 2×12 카드 오퍼 + 7엠블럼), `--structured-obs-dropout`, `--aux-reward-scale-end` (`AuxRewardAnnealCallback`), `--self-play-pool-size` (멀티 체크포인트 스냅샷 풀), `--commander-sampling adaptive` (`AdaptiveCommanderCurriculumCallback`), 보정된 `fast_bot_vs_bot_combat` (`50판 드리프트 0.140 <= 0.15`, `+35.8%` 속도 향상), 라이브 오버레이 CV 신뢰도 게이트(`[LOW CV CONF]` 시 1-Step Lookahead 우회).
  * **v2.8.1 (v3.0-READY Pre-Training Golden Freeze)**:
    * **Task 1~2 정밀 보정**: `yu_zhong` `upgrade_rounds=[2, 7, 14]`(`upgrade_all_card_rounds=true`), `ling`/`juvia`/`bruno`/`rithe`/`masha`/`natsu` 스킬 잔여키 완전 제거, `karina`(`aoe_dmg`, `max_targets=3`)·`elza`(`physical`/`physical_atk`)·`masha`(`0.65`/`0.05`)·5G(`thamuz`/`fanny`/`terizla`) 교정, `item_mana_cast`(`mag_atk_pct`)·`item_lifesteal_crit`(`phys_atk_pct`)·`item_ruby_scythe`(`hybrid_atk_pct`) 완전 분리, `glittering_jewels_i(5)` vs Purple 리롤 카드 보정, `johnsons_power` 정상화 및 4종 듀얼-변형(`Johnson`/`Karina`/`Diggie`/`Odette`)+`Yu Zhong`/`Kalea` 카드 활성화(`sim_enabled=195/212`, 고유 212장 유지).
    * **Task 3~5 지휘관 훅·교사·학습/평가 분리**: `brody` 무효 스킬 루프(158.9회→6.1회/판) 수정, `angela`/`freya`/`miya`/`odette` 전투 훅 매칭·`lukas` 소환수 공격력·전용 아이템 `hp_pct` 수정, `MetaHybridBaseline` 235-XP 곡선 및 6명 신규 액티브 지휘관 플레이북 반영(50판 정확 공간 봇전 `4.340 → 3.740`, Top4 `64%`, `SmartReroll 4.480` / `GreedyEcon 4.640` 단조 우위), `fast_bot_vs_bot_combat=false` 안전 기본값 + `--fast-bot-combat` 학습 전용 분리, `resolve_obs_schema_for_onnx` 전 모듈 자동감지, 계층화 BC(`1110`판 = 37×30) 및 `colab_bootstrap.ipynb` v3.0.0 (`1.8M + 800k`) 동기화 완료.
    * **지휘관/시너지/영웅 보정 & 전투 안전 클램프**: `Gusion` 설명 동기화, `Ruby` 낫(`190%` / 부활 공증 `+45%`), `Titan` 4/6티어 하향, `Aldous` `shield_basis="atk"`(`3★` 실드 `594.0 HP`, Max HP의 `6.8%`), `Karina`(`2★/3★: 3.88/4.39`)·`Irithel`(`3★: 3.21`) 정규화 보정(1★ 무변경), `combat_sim._build_actors` HP/ATK/ASPD 하한 클램프(`>= 0.25x`).
    * **212장 Go Go Card 정밀 보정 (`scripts/sync_cards_catalog.py`, `card_engine.py`, `local_infer_runner.py`, `meta_comps.py`, `lobby_bots.py`)**: 수동 검수 완료 `db/cards_db.csv` → `db/cards_db.json` → `card_catalog=212` (`sim_enabled=176`, `ocr_corrupted=0`, `blue 25/25`, `purple 74/78`, `orange 77/109`). `victorys_blessing`(`commander_shield_gain=8`, 크리스탈 0), `rising_fury_i/ii/iii`(`0.08/0.13/0.22`), 유한 2라운드 `payday`/`payday_iii`(`temp_gold_per_round`), 지휘관 실드 카드 4종, **28종 Badge/Blessing 시너지 지정 크리스탈**(`grant_specific_crystal_synergy`, Orange 14종 모두 `free_items=1`), `exclusive_fan`(`starbelle` 한정), `jump_the_gun(8)`/`+(11)`, `uncertain_fortune([7, 15])`, **21/21 전 지휘관 대칭 `exclusive_commander_id` + `Alice`/`Lunox`/`Ruby` 일반→전용 변환(`exclude_commander_id` ↔ `exclusive_commander_id`)**, 그리고 공용 설정 기반 카드 평가기 `score_card_offer(...)`로 BC 티처 및 봇 카드 선택 고도화.
* **무재학습 추론 부스트 (`local_infer_runner.py` v2.7.5~v2.7.6)**:
  * **1-Step Prep Lookahead (`--lookahead-k 3`, `--lookahead-margin 0.65`)**: 상위 로짓 격차가 작을 때 결정론적 1스텝 준비 단계 시뮬레이션으로 타이브레이크.
  * **3중 게이트 신뢰도 시너지 프라이어 (`--synergy-prior-weight 0.55`)**: `checkpoints/synergy_experiment.json`의 `phase2_full_matrix`에서 `target_active_rate >= 0.40`, `delta_vs_free >= 0.15`, `t_stat_vs_free >= 1.50` 통과 조합만 `conf_scale = min(1.0, t_stat / 2.5)`로 스케일링 적용 + 벤치/보드 매도 스래싱 가드(`-0.5 * eff_w`). 미통과 10명 지휘관은 정확히 `0.0` 적용.

---

## 5. 최신 검증 및 v2.7.5 3-Way Ablation 결과

* **검증 명령 (항상 작업 전후 실행)**:
  ```powershell
  cd "$env:USERPROFILE\Documents\mcgg_rl_pipeline"
  python verification/verify_pipeline.py --project-root "$env:USERPROFILE\Documents\mcgg_rl_pipeline"
  ```
* **v2.7.5 3-Way Ablation (동일 시드 `5000..5029`, 21명 × 30판 = 630판/런, `ppo_mcgg.onnx`)**:
  * **Run A (`ablation_v275_base.json`, `k=1, prior=0.0`)**: `AvgPlace 2.662 | Top4 84.1% | Win1 31.9% | Avg2★ 9.15 | Avg3★ 0.078 | AvgRew +26.668` (Alice `3.533 → 2.667`, +0.866 급반등)
  * **Run B (`ablation_v275_la_only.json`, `k=3, prior=0.0`)**: `AvgPlace 2.622 (+0.040) | Top4 85.4% | Win1 30.5% | Avg2★ 9.54 | Avg3★ 0.143 (+83%) | AvgRew +27.660`
  * **Run C (`ablation_v275_la_gated_prior.json`, `k=3, prior=0.55`)**: **`AvgPlace 2.618 (+0.044) | Top4 84.6% | Win1 32.1% | Avg2★ 9.63 | Avg3★ 0.141 | AvgRew +27.751`** (미통과 10명 `B→C` 델타 `0.000`, `Alice +0.467`, `Franco +0.200`, `Lancelot +0.200`, `Layla 1.367 / Top4 100%`)
  * **v2.7.6 Lookahead-Only (`ablation_v276_la_only.json`, `k=3, margin=0.50, prior=0.0`)**: `AvgPlace 2.659 | Top4 84.0% | Win1 31.6% | Avg2★ 9.47 | Avg3★ 0.110 | AvgRew +27.135` (`Wanwan +0.533→2.367`, `Minotaur +0.634→2.533`, `Alice +0.467→3.033`, `Lancelot +0.166→2.467`, `Ling +0.100→2.533` 회복; 반면 구형 `v2.7.1` ONNX의 액티브 스킬 오발이 `cmd_skill_idx` 보호와 결합되며 `Aamon`/`Dyrroth`/`Franco` 하락 → Stage 3 재학습 필요성 확정)

---

## 6. 다음 세션 권장 과제 (Next Opportunities)
1. **Colab L4/A100 Clean Fresh Training (`Stage 1 → Stage 2`, v2.7.9)**: `colab_bootstrap.ipynb`의 `git_sync_cell_01`으로 `origin/main` `v2.7.9`를 즉시 `git pull`한 뒤, 176장 정밀 보정 카드 + 12/16 패치 + `score_card_offer` BC 티처 환경에서 Stage 1 (`1M` steps, `--eval-freq 50000 --eval-episodes 30`) → Stage 2 Self-Play (`+500k` steps, 스테이지 로컬 코사인 LR) 신규 학습 실행.
2. **신규 Stage 2 ONNX 기반 `synergy_experiment.py` 1회 갱신**: 새 ONNX로 2-Stage CRN 시너지 실험을 재측정해 `checkpoints/synergy_experiment.json` 최신화.
3. **실전 화면 CV/오버레이 현장 검증**: `launch_advisor.bat` 실행 후 실제 인게임 `PREP`/`COMBAT`/`GO_GO_BOX` 프레임에서 `F10` 디버그 스냅샷 및 오프라인 리플레이(`replay_extractor.py`) 수집.
