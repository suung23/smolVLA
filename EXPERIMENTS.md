# Experiments

svdt의 실험 계획서입니다. 무엇을, 어떤 순서로, 어떤 기준으로 돌리고 판정하는지 정리합니다. 방법과 코드 설명은 [README.md](README.md)에 있습니다.

- 최종 수정: 2026-12-14
- 데이터 확정: 팀 v1 데이터셋 `robotvision-vla/aloha-cabinet-v1-*` (태그 `v3.0`)와 closed-loop용 `lerobot/aloha_sim_*_human`
- 원칙:
  - 수작업 라벨을 쓰지 않습니다.
  - 오염 정답(manifest)은 평가에만 씁니다.
  - 튜닝은 validation에서만 합니다.
  - 비용이 큰 GPU 학습은 시작 전에 따로 승인을 받습니다.

---

## 0. 한눈에 보기

| 단계 | 실험 | 질문 | 학습 | 규모 | 상태 |
|---|---|---|---|---|---|
| P0 | 준비·검증 | 파이프라인이 실제 데이터와 GPU에서 도는가 | smoke만 | 짧은 run 4–5회 | 진행 중 |
| P1 | **E1** 점수 타당성, **E4** confidence의 추가 정보 | 점수가 맞는 오염에 반응하는가 | 없음 | 점수 산출 4조건 | E1 `train_both` 완료 (2026-12-12) |
| P2 | **E2** 본 비교 (offline) | 가중 학습이 policy를 좋게 하는가 | ACT | 최대 108 run (우선순위 45) | `train_both` 6방법 × 3 seed 완료 (2026-12-13, batch 32) |
| P3 | **E5/E6** 카메라 단위 선택 | 카메라 단위 선택이 샘플 단위보다 나은가 | ACT | 24 run (+ threshold sweep) | `train_both`·`train_visual` 완료 (2026-12-14). 무작위 차단의 평균 오차가 가장 낮음. **신뢰도로 고른 차단의 추가 이득은 확인되지 않음** |
| P4 | **E2-sim, E3** closed loop, 오염 비율 | 성공률도 오르는가, 오염이 많을수록 이득이 커지는가 | ACT + rollout | 36 + 30 run | 대기 |
| P5 | **E7** 일반화 | SmolVLA와 다른 작업에서도 같은가 | SmolVLA | 핵심 조건만 | 대기 |

기여와 실험의 대응은 다음과 같습니다.
- **C1** (데이터 평가 + policy 품질): E1, E2, E3
- **C2** (인식 confidence를 가중치로): E4, 그리고 E2의 `combined_three_way`
- **C3** (선택적 입력 시스템): E5, E6

---

## 1. 데이터

### 1.1 팀 v1 cabinet (offline 평가, C3 검증)

| 조건 | 구성 | 에피소드 / 프레임 | 다운로드 |
|---|---|---|---|
| train_clean | 원본 65 | 65 / 97,175 | 완료 |
| train_visual | 원본 41 + steam 12 + 세제병 가림 12 (`cam_high`만) | 65 / 97,175 | 완료 |
| train_action | 원본 41 + noise 8 + outlier 8 + shift 8 | 65 / 97,175 | 완료 |
| train_both | 원본 41 + 영상 2종 × 행동 3종 × 4편 | 65 / 97,175 | 완료 |
| validation | 원본 10 | 10 / 15,000 | 완료 |
| test | 원본 10 | 10 / 15,000 | 완료 |

- 위치: `data/robotvision-vla/aloha-cabinet-v1-<조건>/`
- 오염 정답: `outputs/corruption_manifest__cabinet_v1_<조건>.json`, `svdt team-manifest`로 생성 완료

| 오염 | 영향 transition (train_both) | 축 |
|---|---|---|
| v1_steam | 17,940 (12편 전 구간) | 영상 |
| v1_object_occlusion | 1,800 (12편 × 150) | 영상 |
| v1_action_noise | 3,600 (8편 × 450) | 행동 |
| v1_action_outlier | 120 (8편 × 15) | 행동 |
| v1_action_shift | 11,960 (8편 전 구간) | 행동 |

### 1.2 gym-aloha (closed-loop)

| 작업 | 데이터 | 환경 | 상태 |
|---|---|---|---|
| Insertion (1순위) | `lerobot/aloha_sim_insertion_human` 50 × 500 | `AlohaInsertion-v0` | 다운로드 전 |
| Transfer cube | `lerobot/aloha_sim_transfer_cube_human` 50 × 400 | `AlohaTransferCube-v0` | 다운로드 전 |

`svdt export-variants`로 v1 레시피([configs/corruptions/v1_sim.yaml](configs/corruptions/v1_sim.yaml))를 적용해 네 조건을 만듭니다. 50편 기준 오염 편수는 v1 비율(24/65)에 맞춰 다음과 같습니다.

| 조건 | `--groups` |
|---|---|
| visual | `v1sim_steam=9,v1sim_object=9` |
| action | `v1sim_noise=6,v1sim_outlier=6,v1sim_shift=6` |
| both | `v1sim_steam_noise=3,v1sim_steam_outlier=3,v1sim_steam_shift=3,v1sim_object_noise=3,v1sim_object_outlier=3,v1sim_object_shift=3` |

---

## 2. 공통 규칙

**학습 예산**
- ACT를 처음부터 학습합니다. chunk 50, batch 8.
- cabinet은 30k step, sim은 100k step입니다(LeRobot ACT 참고값).
- 모든 방법이 같은 예산을 씁니다.

**Seed**
- 학습 seed는 `1000, 1001, 1002`입니다.
- rollout seed는 `100000`부터 50개이고, 모든 조건이 같은 초기 상태를 씁니다.

**튜닝**
- `α`, `β`, `w_min`, `threshold`는 validation 저장소에서만 고릅니다.
- 각 방법에 같은 수의 튜닝 시도를 줍니다(방법당 최대 3개 값).
- test 저장소와 rollout은 최종 1회만 씁니다.

**지표**

| 트랙 | 주 지표 | 보조 지표 |
|---|---|---|
| Offline | test action MAE (14개 관절 평균) | gripper 관절(6, 13) MAE, chunk error, 작업 구간별 MAE |
| Closed loop | 성공률 (50 에피소드) | Wilson 95% CI, 평균 return |
| 점수 | 오염 종류별 AUROC, AUPRC | 오염 vs 깨끗한 쌍의 점수 차이 |
| 가중 | effective sample size, 유지 비율 | 카메라별 masking 비율 |

**판정**
- 방법 A가 B보다 좋다고 말하는 기준: seed × 에피소드 paired bootstrap 95% CI가 0을 포함하지 않을 때만입니다.
- rollout은 같은 seed끼리 짝지어 McNemar 검정을 씁니다.
- 결과가 기대와 반대여도 그대로 보고합니다.

**기록**
- 실행마다 `train_plan.json`과 `train_result.json`(가중, gate 통계 포함)을 남깁니다.
- 결과는 아래 표의 해당 칸에 run 경로와 함께 적습니다.

---

## 3. P0 준비·검증

| # | 작업 | 명령 / 방법 | 완료 기준 | 상태 |
|---|---|---|---|---|
| P0-1 | v1 전체 다운로드 | README 3.1 | 6개 저장소, 학습 조건마다 65편 / 97,175프레임 | **완료** |
| P0-2 | 오염 정답 복원 | `svdt team-manifest` | 수치가 팀 문서와 일치 | **완료** |
| P0-3 | detector 선택 및 점수 산출 | Grounding DINO (prompted), `score_threshold` 0.05 | 카메라별 `seg_confidence__<role>__<cam>` 열 생성 | **설정 완료, overlay 검토 대기.** v1 설정이 이제 Grounding DINO(`prompted`)를 씁니다(전에는 `null`이라 detector가 돌지 않았음). `svdt detector-check -c configs/dataset/cabinet_v1_train_visual.yaml`로 깨끗한/수증기/가림 에피소드의 카메라별 검출을 눈으로 확인한 뒤 P0-4로 갑니다 |
| P0-4 | 점수 산출 (4조건) | `svdt score --backend local --all-episodes --stride 5`, `svdt confidence-score` | sidecar 4개, 결측 사유 보고 | 대기 |
| P0-5 | **코드 구현** (아래 5절) | offline 평가 명령, oracle, shuffled, small-loss | 단위 테스트 통과 | **완료** (GPU 실행은 P0-6) |
| P0-6 | GPU smoke (승인 후) | ACT 1k step × {uniform, factorized, selective, oracle, small_loss}; `policy-eval --max-batches 2`; `export-variants --episodes 0-3`; `rollout --episodes 2`; SmolVLA parity (`SVDT_SMOLVLA_PARITY=1`) | 오류 없이 끝나고 loss가 감소 | **부분 완료** (2026-12-10, AWS): uniform·small_loss 1k step, small-loss 활성 300 step, 카메라 gate 200 step, `policy-eval`, `compare` 통과. 점수 sidecar가 필요한 factorized·selective·oracle과 export-variants·rollout·SmolVLA parity는 남음. 결과는 [docs/aws-gpu.md](docs/aws-gpu.md) |
| P0-7 | sim 데이터 준비 | 다운로드 → `export-variants` 3조건 × 2작업 | 조건마다 50편과 manifest | 대기 |

**실행 환경**
- 로컬 H100 서버(8 GPU, 공용): py3.12, lerobot 0.6.1, torch 2.7.1+cu126, driver CUDA 12.4.
- H100 서버 사용 절차: [docs/h100.md](docs/h100.md). 드라이버가 CUDA 12.4라서 torch는 CUDA 12.6 빌드를 씁니다.
- AWS EC2(ap-northeast-2, SSM, SSO 프로필 `snu-robot-vision`): 절차는 [docs/aws-gpu.md](docs/aws-gpu.md)에 있습니다. 2026-12-10 smoke 후 스택과 버킷을 모두 삭제했습니다. 30k step run 하나는 `g5.2xlarge`에서 약 2–2.5시간으로 추정합니다.
- gym-aloha와 LIBERO는 Linux에서 돌립니다.

---

## 4. 실험 상세

### E1. 점수 타당성 (P1, 학습 없음)

**질문:** 각 신호가 자기 담당 오염에만 반응하는가.

**방법:** 네 조건의 sidecar와 manifest로 `svdt eval`을 돌립니다. 오염 종류마다 각 신호의 AUROC를 냅니다. 점수가 낮을수록 오염이라고 판정합니다.

**기대 패턴 (사전 등록):**

| 신호 | steam | 세제병 | noise | outlier | shift |
|---|---|---|---|---|---|
| `v` (영상 품질) | 높음 | 낮음–중간 (선명한 가림체) | ≈0.5 | ≈0.5 | ≈0.5 |
| `q_perception` | 높음 | **높음** | ≈0.5 | ≈0.5 | ≈0.5 |
| `c` (행동 신뢰도) | ≈0.5 | ≈0.5 | 높음 | 높음 | 높음 |
| `u_cam_high` | 높음 | 높음 | ≈0.5 | ≈0.5 | ≈0.5 |
| `u_wrist` | **≈0.5** | **≈0.5** | ≈0.5 | ≈0.5 | ≈0.5 |

**판정:**
- 담당 오염에서 AUROC ≥ 0.75여야 합니다.
- 담당이 아닌 오염에서는 0.4–0.6이어야 합니다.
- 손목 카메라 신뢰도가 영상 오염에 반응하면 안 됩니다. 반응한다면 C3의 전제가 무너진다는 뜻입니다.

**결과 (2026-12-12, `train_both`, stride 5):** 기존 점수는 `outputs/eval/eval__cabinet_v1_train_both__abs.json`, 새 점수(아래)는 `eval__cabinet_v1_train_both__vt.json` (H100 서버).

| 신호 \ 오염 | steam | object (세제병) | noise | outlier | shift |
|---|---|---|---|---|---|
| v (기존) | 0.50 | 0.38 | | | |
| v (새 점수) | 0.51 | 0.39 | 0.45 | 0.45 | 0.49 |
| q_perception (기존, detector box) | 0.50 | 0.40 | | | |
| q_perception (새 점수, SAM 가시 비율) | 0.57 | **0.78** | 0.56 | 0.65 | 0.64 |
| c | 0.66 | 0.63 | **0.80** | **0.91** | **0.77** |
| u_cam_high (기존) | 0.59 | 0.16 | | | |
| u_cam_high (새 점수, min) | **0.78** | 0.69 | | | |
| u_left_wrist / u_right_wrist (새 점수) | 0.50 / 0.52 | 0.39 / 0.46 | | | |

빈칸은 따로 계산하지 않은 값입니다. `train_both`는 한 에피소드에 영상과 행동 오염이 겹칠 수 있어, 담당이 아닌 칸의 값(예: c의 steam 0.66)은 그 겹침의 영향을 받습니다.

**기존 점수에서 발견한 것**
- **작업 단계 교란.** cam_high의 절대 화질은 작업 단계에 따라 달라집니다. 세제병 가림 구간은 집는 단계에 몰려 있어, u_cam_high가 가림에서 0.16(반대 방향)이 나왔습니다. `train_clean`의 같은 원본 프레임과 짝지어 비교하면 화질 차이가 없었습니다.
- **detector box는 가림체를 못 봅니다.** pot 앞에 병이 있어도 box를 통째로 받습니다(0.48).
- **stride 버그 (d0a95c6에서 수정).** `--stride 5` sidecar에서 점수를 안 매긴 프레임(4/5)의 카메라 신뢰도가 0으로 계산되어, trust gate가 깨끗한 손목 카메라를 약 80% 가리고 있었습니다.

**새 점수 (`svdt visual-trust`, ade0223)**
- 화질: 선명도(Laplacian 분산)와 밝기를 다른 에피소드의 같은 시점(50프레임 구간) 중앙값으로 나눕니다. 라벨 없이 작업 단계 교란을 없앱니다.
- 가림: cam_high에서 SAM 마스크가 Grounding DINO pot box를 덮는 비율입니다(`configs/visibility/v1_sam_cam_high.yaml`). H100 1장당 약 0.9초입니다.
- 판정: q_perception이 세제병 0.78, u_cam_high가 steam 0.78로 기준(0.75)을 넘었습니다. 손목 카메라는 영상 오염에 반응하지 않습니다(C3 전제 유지). v는 여전히 0.5 근처입니다. 세 카메라를 합친 점수라 cam_high만의 변화가 희석됩니다.

### E4. confidence가 품질과 다른 정보를 주는가 (P1 + P2, C2)

**질문:** 화질은 정상인데 대상이 가려진 경우, 인식 confidence는 그것을 잡고 영상 품질 점수는 놓치는가.

**방법:**
1. 세제병 가림 프레임에서 AUROC(`q_perception`)와 AUROC(`v`의 image quality 성분)를 비교합니다.
2. 같은 조건에서 `q − q_clean`과 `v − v_clean`의 분포를 비교합니다. `train_clean`의 같은 원본 에피소드·프레임과 짝을 짓습니다.
   - 명령: `svdt paired-eval -c configs/dataset/cabinet_v1_train_visual.yaml`. 두 저장소의 sidecar가 같은 stride로 만들어져 있어야 합니다.
   - 오염 종류마다 점수별 평균 차이, 에피소드 단위 bootstrap CI, 표준화 효과(평균 ÷ 에피소드 간 표준편차)를 냅니다.
   - 통제 두 가지를 함께 냅니다: 양쪽 모두 원본인 에피소드(차이가 0이어야 함)와 오염 에피소드의 손대지 않은 프레임.
   - `train_both`는 한 에피소드에 영상·행동 오염이 겹칩니다. 영상 오염의 효과는 `train_visual`에서 읽습니다.
   - `q_perception`은 저장소마다 기준 스케일(깨끗한 에피소드의 P90)이 달라 통제에서 차이가 날 수 있습니다. 그때는 정규화 전 값인 `seg_confidence__*` 열로 비교합니다.
3. E2에서 `combined` vs `combined_three_way`의 test MAE 차이를 봅니다.

**판정:** 1에서 q가 v보다 유의하게 높고, 3에서 `combined_three_way`가 `combined`보다 같거나 좋아야 C2를 주장할 수 있습니다.

**리스크:**
- 닫힌 캐비닛 안의 pot은 정상적으로 보이지 않는 프레임입니다. 그런데 `miss_policy: failure`에서는 q=0이 됩니다.
- 이런 프레임이 깨끗한 데이터에서 거짓 양성을 만들면, E1 표에서 깨끗한 에피소드 q 분포의 아래쪽 꼬리로 드러납니다.
- 대응: 해당 작업 구간에서는 pot을 critical에서 빼거나, `miss_policy`를 바꾼 결과를 함께 보고합니다.

### E2. 본 비교: offline (P2, C1)

**질문:** 신뢰도 가중 학습이 오염 데이터에서 policy를 좋게 하는가. 깨끗한 데이터에서는 손해가 없는가.

**방법 목록:**

| 이름 | 설정 | 비고 |
|---|---|---|
| uniform | `weighting/uniform.yaml` | 하한 |
| reliability_only / visibility_only / perception_only | 각 yaml | 단일 신호 |
| combined | `weighting/combined.yaml` | v + c |
| combined_three_way | `-o weighting.method=combined_three_way` | v + q + c (C2) |
| hard_filter | `weighting/hard_filter.yaml` | 버리기 |
| factorized | `weighting/factorized.yaml` | 관측과 행동 분리 |
| selective | `weighting/selective.yaml` | C3 (E5에서 상세) |
| oracle | `weighting/oracle.yaml` | manifest 정답으로 만든 상한 (방법이 아님) |
| shuffled | `weighting/factorized_shuffled.yaml` 또는 `-o weighting.shuffle_seed=0` | 같은 가중치 분포를 무작위 배정 |
| small_loss | `weighting/small_loss.yaml` | loss 기반 재가중 baseline. `small_loss_fraction ∈ {0.1, 0.2, 0.3}`을 validation에서 선택 |

**우선순위 (각 3 seed):**
1. `train_both` × {uniform, combined, combined_three_way, factorized, selective, oracle, shuffled, small_loss} = 24 run
2. `train_clean` × {uniform, factorized, selective} = 9 run. 깨끗한 데이터에서 손해가 없는지 확인합니다.
3. `train_visual`, `train_action` × {uniform, factorized} = 12 run. 오염 축별로 나눠 봅니다.
4. 나머지 방법과 조건(최대 108 run)은 1–3의 결과를 보고 정합니다.

**판정:**
- `train_both`에서 제안 방법(factorized 또는 selective)이 uniform보다 test MAE가 유의하게 낮아야 합니다.
- 결과를 "oracle과의 격차를 몇 % 줄였는가"로 함께 보고합니다.
- `train_clean`에서는 uniform 대비 차이가 CI 안이어야 합니다.

**결과 표 (test action MAE, 평균 ± 95% CI):**

| 방법 \ 조건 | clean | visual | action | both |
|---|---|---|---|---|
| uniform | | | | |
| combined | | | | |
| combined_three_way | | | | |
| factorized | | | | |
| selective | | | | |
| oracle | | | | |
| shuffled | | | | |
| small_loss | | | | |

**결과 (2026-12-13, `configs/sweeps/h100_both_b32.yaml`):** `train_both`, ACT, **batch 32, 20k step**, seed 3개, test 10편. 집계는 H100 서버의 `outputs/sweeps/h100_both_b32/aggregate_test.md`입니다.

| 방법 | test action MAE [95% CI] | uniform 대비 (paired) | 학습 서버 |
|---|---|---|---|
| uniform | 0.0708 [0.0661, 0.0750] | | H100 |
| combined (기존 점수) | 0.0702 [0.0656, 0.0740] | −0.0006 [−0.0016, +0.0002] | H100 |
| combined_vt (새 점수) | 0.0701 [0.0653, 0.0742] | −0.0007 [−0.0014, +0.0002] | H100 |
| combined_three_way (새 점수) | 0.0703 [0.0656, 0.0744] | −0.0005 [−0.0009, −0.0000] * | H100 |
| factorized_vt (새 점수) | 0.0701 [0.0657, 0.0737] | −0.0007 [−0.0018, +0.0005] | AWS |
| selective (새 점수) | 0.0689 [0.0645, 0.0726] | −0.0019 [−0.0040, +0.0001] | AWS |
| camera_dropout_random (E6 통제, 2026-12-13 추가) | **0.0666** [0.0624, 0.0703] | **−0.0042 [−0.0059, −0.0027]** * | AWS |

(* CI가 0을 포함하지 않음)

- 위 표의 기존 E2 계획(batch 8)과 설정이 다릅니다. 이 표의 run끼리만 비교합니다. uniform도 같은 설정으로 다시 학습했습니다.
- 이 기준으로 uniform보다 좋다고 말할 수 있는 것은 `combined_three_way` 하나이고, 효과는 0.7%로 작습니다.
- 가장 낮은 것은 E6 통제인 `camera_dropout_random`입니다(−5.9%, 유의). 점수를 쓰는 방법 중에서는 `selective`가 가장 낮지만(−2.7%), CI가 0에 걸쳐 있습니다. 해석은 E6에 있습니다.
- `combined_vt`가 `combined`와 거의 같은 것은 E1에서 v가 바뀌지 않은 것과 맞습니다.
- 기존 점수 `factorized`는 영상 신호가 작동하지 않아 취소하고 `factorized_vt`로 대신했습니다.
- **혼입 요인:** `selective`, `factorized_vt`, `camera_dropout_random`은 AWS(`g6e.12xlarge`, L40S, torch 2.11)에서, 나머지는 H100(torch 2.7.1)에서 학습했습니다. 같은 설정과 seed지만 하드웨어와 torch 버전이 다릅니다. `selective`와 `camera_dropout_random`끼리의 비교에는 이 차이가 없습니다.
- seed별 수치와 평가 원본은 `outputs/share/train_both_b32/`(git에는 없음)에 있습니다. `per_seed_test.csv`, run별 `eval_test.json`, 평가 설정 README가 들어 있습니다.
- 학습 중 H100의 영상 디코딩이 CPU 스레드 과다로 느려져, 2026-12-12 오후부터 PyAV 디코더 스레드를 1로 제한했습니다(bcee864). 학습 결과에는 영향이 없고 속도만 바뀝니다.

평가 명령은 `svdt policy-eval -c <학습 설정> <run>/final --split test`입니다. 두 방법의 비교는 `svdt compare A.json B.json`(에피소드 단위 paired bootstrap)으로 합니다.

### E5. 카메라 단위 선택 (P3, C3)

**질문:** 신뢰 못 할 카메라만 가리고 행동 라벨을 유지하는 방식이 샘플 전체 가중보다 나은가.

**방법:** `train_visual`, `train_both`에서 아래 네 가지를 각 3 seed로 돌립니다(24 run).

| 설정 | 입력 선택 | 가중 |
|---|---|---|
| factorized | 없음 | 샘플(관측) × 단계(행동) |
| selective_gate_only | trust | 없음 |
| selective | trust | 남긴 view 기준 × 단계 |
| camera_dropout_random | 같은 비율로 무작위 | 없음 (E6) |

**threshold 튜닝:** validation에서 `selective_input.threshold ∈ {0.3, 0.5, 0.7}`을 비교합니다. 고른 값으로 test를 1회 돌립니다.

**확인할 통계:** `train_result.json → selective_input.observed_drop_rate`.
- `cam_high`는 오염 비율(train_visual 기준 약 20%) 근처여야 합니다.
- 손목 카메라는 0에 가까워야 합니다.
- 다르다면 E1의 `u_c` 문제로 돌아갑니다.

**`train_both` 실행 기록 (2026-12-12, E2 표의 `selective`):**
- 고정 threshold 대신 카메라별 robust 기준을 썼습니다(`configs/visibility/v1_visual_trust.yaml`). 새 점수는 1 근처에 몰려 있어 0.5 같은 고정값은 아무것도 가리지 못합니다.
  - 화질과 가림을 각각 `중앙값 − 3 × 1.4826 × MAD`와 비교해, 하나라도 아래면 그 카메라를 가립니다(`combine: either`, a575a09).
  - 처음 시도한 `min`(둘 중 작은 값에 한 기준)은 가림 점수의 넓은 분포 때문에 기준이 0.60까지 내려가, 수증기 구간을 5%밖에 못 가렸습니다.
  - 가림 점수는 깨끗한 프레임의 56%가 정확히 1이라 MAD가 0이 됩니다. 이때는 1이 아닌 값들로 MAD를 계산합니다.
  - **k=3은 `train_both`의 분포를 보고 정했습니다**(k ∈ {2, 3, 4} 확인). validation에서 고르는 규칙과 다르므로, 다른 조건에도 같은 k=3을 씁니다.
- 기준값: cam_high 화질 0.846, 가림 0.551; 손목 화질 0.709 / 0.743.
- 실제 masking 비율: cam_high 16.2%, 손목 2.8% / 4.9%.
- cam_high masking 비율(깨끗한 / 수증기 / 세제병): 0.10 / 0.45 / 0.09. 세제병 가림은 거의 가리지 못합니다. 가시 비율 신호 자체가 깨끗한 프레임 8%를 가리는 기준에서 가림 프레임 31%만 잡는 수준입니다.
- E6 통제(`camera_dropout_random`)는 2026-12-13에 같은 서버에서 추가했습니다. 결과는 E6에 있습니다.

**판정:**
- selective가 factorized보다 좋아야 합니다(C3의 핵심 주장).
- gate_only가 uniform보다 좋으면 입력 선택만으로도 효과가 있다는 뜻입니다.

### E6. dropout 증강과 구분 (P3, C3 통제)

selective_gate_only와 camera_dropout_random은 카메라별 masking 비율이 같습니다. 이 둘을 비교합니다. gate_only가 random보다 좋아야 "신뢰도로 고른 것"이 원인이라고 말할 수 있습니다. 차이가 없으면 C3의 효과는 dropout 정규화로 설명됩니다. 이 경우 그 결과를 그대로 보고합니다.

**결과 (2026-12-14):** test action MAE, ACT batch 32, 20k step, seed 3개. 무작위 차단율은 같은 sidecar의 신뢰도 gate 비율에 맞췄습니다(`train_both`: cam_high 0.162, 손목 0.028 / 0.049. 실제 차단율도 같음).

| 데이터 | uniform | selective_gate_only | selective | camera_dropout_random | random − 신뢰도 기반 |
|---|---|---|---|---|---|
| `train_both` (H100 담당) | 0.0708 | (안 돌림) | 0.0689 | **0.0666** | selective 대비 −0.0023 [−0.0037, −0.0006] * |
| [`train_visual` (AWS L40S)](docs/results/train_visual/README.md) | 0.0698 | 0.0685 | 0.0683 | **0.0669** | gate_only 대비 −0.0017 [−0.0027, −0.0005] * |

(* paired crossed bootstrap 95% CI가 0을 포함하지 않음.)

**validation 재현 (2026-12-14):** 같은 run을 test와 따로 떼어 둔 validation 10편으로 다시 평가했습니다. 설정은 test와 같습니다(stride 5, chunk 3,000개).

| 데이터 | uniform | selective_gate_only | selective | camera_dropout_random | random − selective | random − uniform |
|---|---|---|---|---|---|---|
| `train_both` | 0.0675 | (안 돌림) | 0.0661 | **0.0638** | −0.0023 [−0.0034, −0.0012] * | −0.0038 [−0.0048, −0.0028] * |
| `train_visual` | 0.0668 | 0.0657 | 0.0656 | **0.0634** | −0.0022 [−0.0034, −0.0010] * | −0.0034 [−0.0046, −0.0023] * |

- 두 학습 데이터 모두 validation에서 무작위 차단이 `selective`보다 유의하게 낮습니다. `train_visual`의 이 차이는 test에서는 0을 포함했지만(−0.0014 [−0.0025, +0.0001]) validation에서는 유의합니다.
- `train_both`의 `selective` − uniform은 validation에서 −0.0014 [−0.0026, −0.0003] *로 유의합니다(test −0.0019 [−0.0040, +0.0001]).
- `train_both`의 uniform validation은 H100에서, 나머지는 AWS에서 평가했습니다. uniform은 H100(torch 2.7.1), 나머지는 L40S(torch 2.11)에서 학습한 run입니다.
- 자료: [docs/results/train_both_validation](docs/results/train_both_validation/README.md), [docs/results/train_visual](docs/results/train_visual/README.md)

**판정: 두 학습 조건에서 무작위 차단의 평균 오차가 가장 낮았습니다.** `train_visual`에서 무작위 차단은 `selective_gate_only`보다 오차가 낮았고, `selective` 대비 차이의 신뢰구간은 test에서는 0을 포함했지만 validation에서는 0을 포함하지 않았습니다. 같은 차단율에서 신뢰도로 차단할 프레임을 골랐을 때의 추가 이득은 이 오프라인 평가에서 확인되지 않았습니다.

가능한 이유 (검증 안 됨):
- 신뢰도 gate는 cam_high의 같은 프레임을 매 epoch 항상 가립니다. 무작위 차단은 모든 프레임에서 가끔 가려, 손목 카메라에 의존하는 법을 더 고르게 배울 수 있습니다.
- test는 깨끗한 원본 에피소드라 오염 프레임 대처 능력을 직접 재지 않습니다. 정규화 효과는 잘 드러나는 반면 오염 회피 효과는 드러나기 어려운 지표입니다.
- 신뢰도 gate는 세제병 가림을 거의 못 가립니다(E5: 가림 구간 차단율 0.09).

### E2-sim. closed-loop 본 비교 (P4, C1)

- Insertion에서 4조건 × {uniform, combined, factorized} × 3 seed = 36 run입니다.
- run마다 `svdt rollout --episodes 50`으로 평가합니다.
- sim은 카메라가 1대라서 selective는 샘플 단위 선택으로 줄어듭니다. 그래서 여기서는 C3를 주장하지 않습니다.

**판정:** `both`에서 factorized가 uniform보다 성공률이 높아야 합니다. 판정 방법은 McNemar paired 검정, 또는 seed 3개의 성공률 평균 CI입니다.

| 방법 \ 조건 | clean | visual | action | both |
|---|---|---|---|---|
| uniform | | | | |
| combined | | | | |
| factorized | | | | |

### E3. 오염 비율 dose-response (P4, C1)

**질문:** 오염 비율이 높아질수록 가중 학습의 이득이 커지는가. 논문의 메인 그림 후보입니다.

**방법:**
- Insertion `both` 레시피로 오염 편수를 바꿉니다: 0 / 5 / 12 / 25 / 37편(약 0 / 10 / 25 / 50 / 75%).
  - 예: `--groups v1sim_steam_noise=…`로 6종에 고르게 나눕니다.
- {uniform, factorized, oracle} × 2 seed = 30 run, 비율마다 rollout 50회.

**판정:** 이득(factorized − uniform)이 비율에 따라 증가해야 합니다. oracle과의 격차도 함께 그립니다.

### E7. 일반화 (P5)

- SmolVLA(`configs/train/cabinet_smolvla.yaml`)로 E2의 `train_both` × {uniform, factorized, selective} × 3 seed를 돌립니다.
- Transfer cube로 E2-sim의 `both` × {uniform, factorized}를 돌립니다.
- 카메라 2대 closed-loop 검증(LIBERO)은 C3의 closed-loop 확장으로 남겨 둡니다.

---

## 5. 실험용 코드 상태 (P0-5)

| # | 내용 | 사용법 | 필요한 실험 | 상태 |
|---|---|---|---|---|
| 1 | **offline policy 평가**: checkpoint로 val/test 저장소의 action chunk 오차 | `svdt policy-eval`, `svdt compare` | E2, E5, E7 | 구현 완료, GPU 실행 전 |
| 2 | **oracle 가중**: 정답상 오염된 관측은 `w_obs = w_min`, 오염된 행동은 `w_act = w_min` | `weighting/oracle.yaml` | E2, E3 | 구현 완료 |
| 3 | **shuffled 가중**: 방법의 가중치를 transition 사이에서 무작위 순열. 분포와 effective sample size는 그대로 | `-o weighting.shuffle_seed=0` | E2 | 구현 완료 |
| 4 | **small-loss baseline**: 배치 안 loss 상위 `small_loss_fraction`을 `w_min`으로. 처음 `small_loss_warmup_steps`는 uniform | `weighting/small_loss.yaml` | E2 | 구현 완료, GPU 실행 전 |
| 5 | **v1의 깨끗한 쌍 비교**: 오염 프레임의 점수 − `train_clean`에 있는 같은 원본 프레임의 점수 | `svdt paired-eval` | E4 | 구현 완료 (점수 산출 후 실행) |
| 6 | **detector 확인**: 몇 프레임에 detector를 돌려 카메라별 overlay와 검출률, 전체 점수 산출 시간 추정 | `svdt detector-check` | P0-3 | H100에서 실행 완료(2026-12-11). overlay 검토 대기: cam_high 검출률이 수증기·가림에서도 1.0이고, 가려진 pot도 box를 그대로 받음 |
| 7 | **일괄 실행**: 조건 × 방법 × seed를 GPU에 나눠 학습하고 평가. 끊겨도 이어서 실행 | `svdt sweep configs/sweeps/<plan>.yaml --gpus ...` | E2–E7 | H100에서 `sweep_smoke` 4/4 통과. `e2_scorefree` 24 run 실행 중(2026-12-11) |
| 8 | **결과 집계**: seed × 에피소드 crossed bootstrap CI, baseline과의 paired 차이, oracle 격차 해소율, rollout McNemar | `svdt aggregate` | E2–E7 | 구현 완료 |

주의할 점:
- oracle은 `dataset.corruption_manifest`가 가리키는 정답을 읽습니다. `train_clean`에는 정답이 없으므로 oracle을 돌리지 않습니다(uniform과 같습니다).
- sim 변형의 복합 오염은 oracle이 해당 구간을 영상·행동 두 축 모두 오염으로 처리합니다. manifest에 축별 프레임 목록이 없기 때문입니다.
- `svdt sweep`을 쓰면 출력 폴더(`outputs/sweeps/<plan 이름>/<조건>__<방법>__s<seed>/`)와 평가 파일이 자동으로 정해집니다. E2 plan 세 개(`e2_priority1`, `e2_priority2_3`, `e2_scorefree`)는 같은 폴더 `outputs/sweeps/e2`를 써서, 한 plan에서 끝난 run은 다른 plan에서 건너뜁니다.
- 점수 산출이 끝나기 전에도 `e2_scorefree`(uniform, small_loss)는 돌릴 수 있습니다.

---

## 6. 규모와 순서

| 묶음 | run 수 | 비고 |
|---|---|---|
| P0 smoke | 약 5 | 짧은 run |
| E2 우선순위 1–3 | 45 | cabinet, 30k step |
| E5 + threshold 튜닝 | 24 + 6 | cabinet |
| E2-sim | 36 + rollout 36 × 50 | sim, 100k step |
| E3 | 30 + rollout 30 × 50 | sim |
| E7 | 9 + 6 | SmolVLA는 step당 비용이 ACT의 약 3배 |

**진행 순서:** P0 → E1/E4 점수 분석 → E2 우선순위 1 → (결과 검토) → E5/E6 → E2-sim → E3 → E7.

각 묶음을 시작하기 전에 GPU 사용 승인을 받습니다.

---

## 7. 리스크

| 리스크 | 영향 | 대응 |
|---|---|---|
| P90 기준이 데이터에 묶임 | 조건마다 `q_perception` 스케일이 다름 | 조건마다 해당 저장소의 깨끗한 에피소드로 기준을 다시 계산(`split_source: repo`가 자동 처리). 조건 간 비교는 순위 기반 지표로 |
| 닫힌 캐비닛 안의 pot이 q=0 | 깨끗한 데이터의 거짓 양성 | E4의 대응 참조 |
| offline MAE와 실제 성공률의 상관이 약함 | E2만으로는 주장이 약함 | E2-sim, E3로 보강 |
| sim 오염은 v1의 근사 | sim 결과와 cabinet 결과가 직접 비교되지 않음 | 차이를 [v1_sim.yaml](configs/corruptions/v1_sim.yaml)에 명시. 같은 축(영상/행동) 안에서만 비교 |
| 새 코드(rollout, export, 학습 중 gate)를 GPU에서 아직 실행하지 않음 | 첫 run에서 실패 가능 | P0-6 smoke로 먼저 확인 |
| 점수가 오염을 못 잡음(E1 실패) | E2 이후의 의미가 약해짐 | E1 결과를 보고 v 성분이나 detector prompt를 재검토한 뒤 E2 진행 |
