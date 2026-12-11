# Selective robot vision data modeling (svdt)

로봇 시연 데이터를 **그대로 넣어 학습하지 않고**, 먼저 평가하고, 중요한 부분과 아닌 부분을 가려 선택적으로 입력하며, 데이터 자체와 인식 모델 양쪽에서 신뢰도를 뽑아 학습 가중치로 쓰는 VLA/ACT 학습 파이프라인입니다.

```
일반적인 학습:   데이터 ──────────────────────────────────────────▶ loss ▶ policy

svdt:           데이터 ─▶ ① 평가 ─▶ ② 부분별 판단 ─▶ ③ 선택적 입력 ─▶ ④ 신뢰도 가중 loss ─▶ policy
                          v_t, c_t   카메라·시점·행동   신뢰 못 할 카메라    w_obs(t) · w_act(t+k)
                          q_perc     단위의 신뢰도 u_c   만 가림 (행동 라벨
                                                       은 유지)
```

---

## 1. 연구 질문과 기여

| | 기여 | 무엇을 보이는가 | 실험 |
|---|---|---|---|
| **C1** | 다양한 품질과 가림이 섞인 데이터에서 데이터 평가 모델과 action policy 품질을 함께 측정하는 실험 체계 | 품질 점수가 실제 오염을 잡아내는지(AUROC), 그리고 그 점수로 학습한 policy가 좋아지는지(offline + closed-loop) | E1, E2, E3 |
| **C2** | 데이터 품질만이 아니라 **인식 모델의 confidence**를 학습 가중치로 포함 | `q_perception`이 데이터 품질 `v_t`와 다른 정보를 주는지. 화질은 멀쩡한데 대상이 가려진 경우가 대표적 | E4 |
| **C3** | 평가 → 부분 평가 → 선택적 입력 → 신뢰도 가중으로 이어지는 **data modeling system** | 샘플 전체를 깎는 대신 **카메라 단위로 신뢰 못 할 view만 가리면**, 깨끗한 view와 정확한 행동 라벨을 버리지 않아 더 좋아지는지 | E5, E6 |

### 신호 세 가지

| 기호 | 의미 | 출처 | 라벨 필요 |
|---|---|---|---|
| `v_t` | 영상 가시성 (데이터 품질) | `0.375·q_object + 0.3125·q_gripper + 0.3125·q_image` | 없음 |
| `c_t` | 행동 기록 신뢰도 | state 일관성, 동기화, 국소 이상치, 연속성 ([reliability.py](src/svdt/scoring/reliability.py)) | 없음 |
| `q_perception` | 인식 모델 confidence | detector 원점수 / 깨끗한 참조 에피소드의 P90 ([docs/confidence.md](docs/confidence.md)) | 없음 |
| `u_c(t)` | **카메라별** 신뢰도 (C3) | `(β_iq·q_image_quality_c + β_p·q_perc_c) / (β_iq + β_p)` | 없음 |

### 가중 방식 (`weighting.method`)

| 방식 | 식 | 역할 |
|---|---|---|
| `uniform` | w = 1 | 하한 기준선 (LeRobot 원래 loss와 bit 단위로 동일) |
| `visibility_only` / `reliability_only` / `perception_only` | 단일 신호 | 구성요소 ablation |
| `combined` | `clip(α·v + (1−α)·c)` | 샘플 단위 결합 |
| `combined_three_way` | `clip(β_v·v + β_p·q + β_c·c)` | C2: confidence 포함 |
| `hard_filter` | `trust ≥ τ`만 유지 | 버리기 vs 낮추기 비교 |
| `factorized` | `w[i,k] = w_obs(t_i) · w_act(t_i+k)` | 관측과 행동 신뢰를 분리 (chunk 단계별) |
| **`selective`** | `w[i,k] = clip(mean_{c∈kept} u_c(t_i)) · clip(c(t_i+k))` + **카메라 gating** | **C3 제안 방법** |
| `oracle` | 오염 정답으로 만든 가중치: 오염된 관측은 `w_obs = w_min`, 오염된 행동은 `w_act = w_min` | **상한선** (방법이 아님) |
| `small_loss` | 배치마다 loss가 큰 상위 `small_loss_fraction`을 `w_min`으로 | 점수를 쓰지 않는 baseline |
| `+ shuffle_seed` | 어떤 방식이든 가중치를 transition 사이에서 무작위로 섞음 | 통제: 분포는 같고 "누가 받는가"만 무작위 |

---

## 2. Contribution 3: 카메라 단위 선택적 입력

**문제:** 팀 v1 데이터에서 연기(steam)와 세제병 가림은 **`cam_high`에만** 합성되어 있습니다. 양쪽 손목 카메라는 원본이고, 영상 오염 에피소드의 action 라벨도 정상입니다. 그런데 샘플 단위 가중은 이 샘플 전체를 깎습니다. 그 결과 깨끗한 손목 영상 두 개와 정확한 행동 라벨까지 함께 버립니다.

**방법** ([src/svdt/weighting/selective.py](src/svdt/weighting/selective.py)):

1. **평가.** 카메라마다 `u_c(t)`를 계산합니다. 근거 열은 두 가지입니다.
   - 영상 품질 `q_image_quality__<camera>`: `svdt score`가 이미 저장합니다.
   - 카메라별 detector 점수 `seg_confidence__<role>__<camera>`: 깨끗한 참조의 P90으로 정규화합니다.
   - 화질 지표는 선명하고 노출이 정상인 가림체(세제병)를 놓칩니다. 이것을 잡는 것이 인식 confidence이고, C2와 C3가 만나는 지점입니다.
2. **선택.** `u_c(t) < threshold`인 카메라만 학습 입력에서 가립니다(`fill: zero`).
   - 가장 신뢰도 높은 카메라는 항상 남깁니다.
   - **행동 supervision은 유지합니다.**
3. **가중.** 관측 가중치는 **실제로 policy에 들어간 view들의** 신뢰도 평균으로 정합니다. 행동 가중치는 `c_t`로 chunk 단계마다 정합니다.

**통제 실험 (필수):**

| 설정 | gating | 가중 | 분리하는 효과 |
|---|---|---|---|
| [`selective.yaml`](configs/weighting/selective.yaml) | trust | selective | 제안 방법 |
| [`selective_gate_only.yaml`](configs/weighting/selective_gate_only.yaml) | trust | uniform | 입력 선택만의 효과 |
| [`camera_dropout_random.yaml`](configs/weighting/camera_dropout_random.yaml) | random (**같은 카메라별 비율**) | uniform | "어떤 view를 가렸나" vs 단순 dropout 증강 |
| [`factorized.yaml`](configs/weighting/factorized.yaml) | off | factorized | 샘플 단위 가중 (C3 이전) |

`selective`가 `camera_dropout_random`보다 좋아야 "신뢰도로 고른 것"이 효과의 원인이라고 말할 수 있습니다.

---

## 3. 데이터

### 3.1 팀 v1 데이터셋 (`robotvision-vla`, 비공개, 태그 `v3.0`)

원본은 [`lerobot/aloha_mobile_cabinet`](https://huggingface.co/datasets/lerobot/aloha_mobile_cabinet) @ `7a752b39`입니다(실제 로봇, 50 fps, 카메라 3대, 14차원 관절 action). 원본 85편을 **65 / 10 / 10**으로 나눴고, 학습 조건 네 가지는 같은 원본 65편에서 만들었습니다. 상세 내용은 [docs/aloha-cabinet.md](docs/aloha-cabinet.md)에 있습니다.

| 조건 | 구성 | 설정 |
|---|---|---|
| `train_clean` | 원본 65편 | [cabinet_v1_train_clean.yaml](configs/dataset/cabinet_v1_train_clean.yaml) |
| `train_visual` | 원본 41 + steam 12 + 세제병 가림 12 | [cabinet_v1_train_visual.yaml](configs/dataset/cabinet_v1_train_visual.yaml) |
| `train_action` | 원본 41 + noise 8 + outlier 8 + shift 8 | [cabinet_v1_train_action.yaml](configs/dataset/cabinet_v1_train_action.yaml) |
| `train_both` | 원본 41 + (영상 2종 × 행동 3종) × 4편 | [cabinet_v1_train_both.yaml](configs/dataset/cabinet_v1_train_both.yaml) |
| `validation` / `test` | 원본 각 10편 | `dataset.eval_repos` |

각 학습 저장소가 곧 학습 split입니다(`dataset.split_source: repo`). 에피소드마다 앞 5프레임을 잘라서 65편 × 1,495프레임 = 97,175프레임입니다.

**다운로드.** `robotvision-vla` 조직에 대한 읽기 권한이 있는 토큰이 필요합니다. 토큰을 파일에 적지 말고 `hf auth login`으로 등록하세요.

```bash
python -c "from huggingface_hub import snapshot_download as s; \
  [s(f'robotvision-vla/aloha-cabinet-v1-{c}', repo_type='dataset', revision='v3.0', \
     local_dir=f'data/robotvision-vla/aloha-cabinet-v1-{c}') \
   for c in ['train_clean','train_visual','train_action','train_both','validation','test']]"
```

**오염 정답 (평가 전용).** 저장소의 `source_episode_map.json`과 `build_settings.json`에서 프레임 단위 정답을 복원합니다([team_hub.py](src/svdt/data/team_hub.py)).

```bash
svdt team-manifest -c configs/dataset/cabinet_v1_train_both.yaml
# -> outputs/corruption_manifest__cabinet_v1_train_both.json
```

복원 규칙은 다음과 같고, 팀 문서와 수치가 일치하는 것을 확인했습니다.

| 오염 | 복원 규칙 | 복원 결과 (train_both) |
|---|---|---|
| steam | 지속형이므로 전 구간 | 12편 × 1,495 = **17,940** 프레임 (문서와 일치) |
| 세제병 가림 | anchor `start_frame`부터 150프레임. 원본 좌표이므로 trim 5를 보정 | 12편 × 150 = 1,800 |
| action noise | `train_clean`의 같은 원본 에피소드와 action 비교 | 8편 × **450** (30%) |
| action outlier | 같은 방식으로 비교 | 8편 × **15** (1%) |
| shift (5프레임) | 전 구간 | 8편 × 1,495 |

이 정답은 AUROC 계산과 oracle 상한에만 씁니다. 점수 계산이나 가중치 계산은 이 정답을 읽지 않습니다.

### 3.2 Closed-loop benchmark: gym-aloha

cabinet 작업에는 시뮬레이터가 없어서 성공률을 잴 수 없습니다([rollout.py](src/svdt/eval/rollout.py)가 `not_available`로 거부합니다). 그래서 **같은 ALOHA 14차원 action, 50 fps** 데이터 중 시뮬레이터에서 기록된 것을 benchmark로 씁니다.

| 데이터셋 | 환경 | 에피소드 | 설정 |
|---|---|---|---|
| `lerobot/aloha_sim_insertion_human` | `gym_aloha/AlohaInsertion-v0` | 50 × 500 프레임 | [aloha_sim_insertion.yaml](configs/dataset/aloha_sim_insertion.yaml) |
| `lerobot/aloha_sim_transfer_cube_human` | `gym_aloha/AlohaTransferCube-v0` | 50 × 400 프레임 | [aloha_sim_transfer_cube.yaml](configs/dataset/aloha_sim_transfer_cube.yaml) |

이 sim 데이터에 **v1과 같은 레시피**를 입혀 같은 네 조건을 만듭니다([v1_sim.yaml](configs/corruptions/v1_sim.yaml), [export.py](src/svdt/data/export.py)). 그다음 학습하고 rollout으로 평가합니다.

v1과 다른 점은 다음과 같습니다(재현 불가능한 부분을 숨기지 않고 적어 둡니다).
- steam 대신 합성 veil `haze`를 씁니다.
- 세제병 대신 무작위 위치의 회색 patch를 씁니다. sim에는 대상 물체 mask가 없기 때문입니다.
- P95−P5 범위를 에피소드마다 측정합니다(v1은 학습셋 전체에서 한 번 측정).
- sim은 `top` 카메라 **하나뿐**이라 C3의 카메라 gating을 검증할 수 없습니다. C3는 v1 cabinet 데이터(offline)에서 검증하고, 카메라가 여러 대인 closed-loop 검증은 LIBERO(2대)가 다음 단계입니다(§7).

---

## 4. 실험 설계

실험 목록, 순서, 판정 기준, 결과 표는 **[EXPERIMENTS.md](EXPERIMENTS.md)**에 따로 정리했습니다. 요약하면 다음과 같습니다.

| 실험 | 질문 | 트랙 |
|---|---|---|
| E1 | 점수가 맞는 오염에만 반응하는가 | 점수 AUROC (v1 + 오염 정답) |
| E2 | 가중 학습이 policy를 좋게 하는가 | offline (v1 test), closed loop (gym-aloha) |
| E3 | 오염 비율이 늘수록 이득이 커지는가 | closed loop |
| E4 | 인식 confidence가 품질과 다른 정보를 주는가 (C2) | 점수 + offline |
| E5 / E6 | 카메라 단위 선택이 샘플 단위 가중보다, 그리고 무작위 dropout보다 나은가 (C3) | offline (v1, 카메라 3대) |
| E7 | SmolVLA와 다른 작업으로 일반화되는가 | offline + closed loop |

## 5. 실행

### 5.1 설치

```bash
pip install -e .                    # 점수, 오염, 가중 (torch 불필요)
pip install -e ".[lerobot]"         # ACT/SmolVLA 학습 (lerobot 0.6.1)
pip install gym-aloha               # closed-loop benchmark (Linux/EC2 권장)
pip install -e ".[segmentation]"    # prompted detector (q_perception, 카메라별 인식 점수)
```

### 5.2 v1 cabinet (C1, C2, C3 offline)

```bash
C=configs/dataset/cabinet_v1_train_both.yaml

svdt team-manifest -c $C                                   # 오염 정답 (평가 전용)
svdt score -c $C --backend local --all-episodes --stride 5 \
    -o visibility.segmentation.backend=prompted            # v, c, 카메라별 iq·detector 점수
svdt confidence-score -c $C                                # q_perception (기준: 오염 안 된 에피소드)
svdt eval -c $C                                            # E1: 점수별 AUROC

# E2/E5/E6: 같은 데이터, 방법만 교체
svdt train -c configs/train/cabinet_v1_act.yaml                                  # selective (제안)
svdt train -c configs/train/cabinet_v1_act.yaml -c configs/weighting/factorized.yaml -o selective_input.gating=off
svdt train -c configs/train/cabinet_v1_act.yaml -c configs/weighting/selective_gate_only.yaml
svdt train -c configs/train/cabinet_v1_act.yaml -c configs/weighting/camera_dropout_random.yaml
svdt train -c configs/train/cabinet_v1_act.yaml -c configs/weighting/uniform.yaml -o selective_input.gating=off

# 상한선, 통제, baseline
svdt train -c configs/train/cabinet_v1_act.yaml -c configs/weighting/oracle.yaml
svdt train -c configs/train/cabinet_v1_act.yaml -c configs/weighting/factorized_shuffled.yaml
svdt train -c configs/train/cabinet_v1_act.yaml -c configs/weighting/small_loss.yaml

# offline 평가: v1 test 저장소(원본 10편)에서 action chunk 오차
svdt policy-eval -c configs/train/cabinet_v1_act.yaml outputs/train/<run>/final --split test
svdt compare outputs/eval/policy_eval__<runA>__test.json outputs/eval/policy_eval__<runB>__test.json

# 깨끗한 쌍 비교(E4): 오염 프레임의 점수 − train_clean의 같은 원본 프레임 점수
svdt paired-eval -c configs/dataset/cabinet_v1_train_visual.yaml

# 점수 산출 전 detector 확인 (overlay + 검출률 + 산출 시간 추정)
svdt detector-check -c configs/dataset/cabinet_v1_train_visual.yaml

# 여러 run 한꺼번에: 조건 × 방법 × seed, GPU에 나눠 학습 + 평가 (이어서 실행 가능)
svdt sweep configs/sweeps/e2_priority1.yaml --dry-run
svdt sweep configs/sweeps/e2_priority1.yaml --gpus 0,1,2,3
svdt aggregate configs/sweeps/e2_priority1.yaml     # 평균 ± CI, uniform과의 paired 차이
```

`policy-eval`은 프레임마다 policy가 예측한 chunk 전체를 기록된 action과 데이터셋 단위(관절 라디안)로 비교합니다. 출력에는 전체 MAE, 첫 step MAE, gripper/arm MAE, horizon별 MAE, 에피소드별 MAE와 bootstrap CI가 들어 있습니다. `compare`는 두 결과를 에피소드 단위로 짝지어 차이의 95% CI를 냅니다. 실행마다 `-o train.output_dir=...`를 다르게 주어야 결과가 덮어써지지 않습니다.

### 5.3 gym-aloha (closed loop)

```bash
python -c "from huggingface_hub import snapshot_download as s; s('lerobot/aloha_sim_insertion_human', \
  repo_type='dataset', revision='v3.0', local_dir='data/lerobot__aloha_sim_insertion_human')"

S=configs/dataset/aloha_sim_insertion.yaml
V=configs/corruptions/v1_sim.yaml
# v1 비율(24/65)을 50편에 맞춤: 영상 9+9, 행동 6+6+6, both 3×6
svdt export-variants -c $S -c $V --out data/sim/insertion_visual --repo-id local/insertion_visual \
    --groups v1sim_steam=9,v1sim_object=9
svdt export-variants -c $S -c $V --out data/sim/insertion_action --repo-id local/insertion_action \
    --groups v1sim_noise=6,v1sim_outlier=6,v1sim_shift=6
svdt export-variants -c $S -c $V --out data/sim/insertion_both --repo-id local/insertion_both \
    --groups v1sim_steam_noise=3,v1sim_steam_outlier=3,v1sim_steam_shift=3,v1sim_object_noise=3,v1sim_object_outlier=3,v1sim_object_shift=3

# 변형 데이터셋 하나에 대해: 점수 -> 학습 -> rollout
O="-o dataset.root=data/sim/insertion_both -o dataset.repo_id=local/insertion_both -o dataset.name=local__insertion_both -o dataset.split_source=repo -o dataset.corruption_manifest=data/sim/insertion_both/corruption_manifest.json"
svdt score -c $S $O --backend local --all-episodes --stride 5
svdt train -c configs/train/sim_insertion_act.yaml $O
svdt rollout -c $S outputs/train/sim_insertion_act/final --episodes 50
```

`svdt rollout`은 LeRobot의 `eval_policy_all`을 그대로 호출합니다. 따라서 관측 처리, chunk 실행, 성공 판정(`is_success`, insertion은 reward == 4)이 LeRobot과 같습니다. 출력에는 성공률, Wilson CI, 에피소드별 성공 여부가 들어 있어서 조건 사이의 paired 비교가 가능합니다.

---

## 6. 코드 구조

```
src/svdt/
  data/        backends (LeRobot/local v3/hub rows/synthetic), corrupt (가상 변형 + v1 레시피 op),
               export (변형을 실제 LeRobot 데이터셋으로), team_hub (v1 정답 복원), splits
  scoring/     visibility (v_t), reliability (c_t), confidence (q_perception), image_quality, sidecar
  weighting/   weights (샘플·factorized·oracle·shuffle·small-loss), selective (C3: 카메라 신뢰도·gate·가중),
               loss, sample_weighter
  train/       svdt 학습 루프 (ACT/SmolVLA, 단계별 가중 + 카메라 gate), reference trainer
  sweep.py     plan → 조건 × 방법 × seed run, GPU 분배, 이어서 실행
  eval/        score_eval (AUROC), confidence, metrics, rollout (gym-aloha closed loop),
               policy_eval (offline chunk 오차, paired 비교), paired (깨끗한 쌍과의 점수 차이),
               detector_check (점수 산출 전 detector 확인), aggregate (sweep 결과 표)
configs/
  dataset/     cabinet.yaml, cabinet_v1*.yaml (팀 v1), aloha_sim_*.yaml (benchmark)
  corruptions/ default, strength_sweep, v1_sim (v1 레시피의 sim 재현)
  weighting/   uniform … factorized, selective, selective_gate_only, camera_dropout_random,
               oracle, small_loss, factorized_shuffled
  train/       cabinet_act, cabinet_smolvla, cabinet_v1_act, sim_insertion_act
  sweeps/      e2_priority1, e2_priority2_3, e2_scorefree, sweep_smoke (`svdt sweep`용 plan)
```

---

## 7. 현재 상태와 한계

**검증된 것**
- 테스트 222개가 통과합니다(로컬, lerobot·PyAV 없이 13개 건너뜀). H100 서버에서는 lerobot·PyAV가 필요한 테스트까지 235개가 통과했습니다(2026-12-11).
  - 새 테스트 50개가 다루는 범위: AV1 영상의 PyAV 대체 디코딩, detector 확인(에피소드 선택, 검출 통계, 프롬프트 없는 역할 처리), sweep(plan 전개, GPU 분배, 이어서 실행, 실패 격리)과 집계(crossed bootstrap, McNemar), 깨끗한 쌍 짝짓기와 통제, 평가 리포트의 학습 방법 표기, 카메라 신뢰도, gate와 weighter의 일치, random gate의 비율 맞춤, v1 레시피 op, 정답 복원, rollout registry, oracle·shuffled·small-loss 가중, offline 평가의 오차 집계와 paired 비교
- v1 데이터 6개 저장소를 모두 받았습니다(학습 조건마다 65편 / 97,175프레임). 정답 복원 결과는 팀 문서의 수치(17,940 / 450 / 15 / 150)와 일치합니다.

**진행 상황 (2026-12-11 11:45 기준, H100 서버)**

| 단계 | 상태 | 결과 / 다음 할 일 |
|---|---|---|
| H100 환경 | 완료 | torch 2.7.1 + CUDA 12.6, GPU 합성곱 확인, 테스트 235개 통과. 서버 OpenCV가 AV1을 못 풀어 PyAV로 자동 전환합니다 |
| P0-3 detector 확인 | **실행 완료, 검토 대기** | overlay 9장: `outputs/h100/detector_check/` (git에는 없음). 아래 "detector 확인에서 본 것" 참고 |
| `sweep_smoke` (도구 확인) | 통과 | 4/4 run 학습 + 평가 + 집계 정상. 200 step이라 수치는 의미 없음 |
| E2 `e2_scorefree` (uniform, small_loss × 4조건 × 3 seed) | **실행 중** (GPU 7, 6, 3) | 24개 중 9개 완료, 3개 학습 중. run당 학습 약 2.7시간 + 평가 8분 |
| P0-4 전체 점수 산출 | 보류 | detector 검토 후 시작. 검출기만 조건당 약 9.7시간으로 추정(작은 표본, 모델 로딩 포함이라 과대 추정일 수 있음) |
| E2 점수 기반 방법(`factorized`, `selective`, `oracle` 등) | 대기 | 점수 산출 후 `configs/sweeps/e2_priority1.yaml` |

E2 중간 결과 (test 10편, offline action MAE, 낮을수록 좋음, seed 3개 × 에피소드 crossed bootstrap 95% CI):

| 방법 \ 학습 조건 | both | clean |
|---|---|---|
| uniform | 0.0711 [0.0665, 0.0756] | 0.0710 [0.0659, 0.0766] |
| small_loss | 0.0726 [0.0676, 0.0778] | (학습 중) |
| small_loss − uniform (paired) | +0.0015 [−0.0004, +0.0035] | |

- 아직 결론을 내릴 단계는 아닙니다. 다만 `both`(오염 포함)와 `clean`으로 학습한 uniform의 오차가 거의 같습니다. 이 offline 지표가 학습 데이터의 오염에 둔감할 수 있다는 신호입니다. visual·action 조건이 끝나면 다시 봅니다. 차이가 계속 안 보이면 오염 구간 프레임만 따로 보는 지표나 closed-loop(gym-aloha)에 더 무게를 둬야 합니다.

**detector 확인에서 본 것** (Grounding DINO tiny, box 마스크, 깨끗한/수증기/가림 에피소드 × 카메라 3대 × 8프레임)
- cam_high(오염이 들어간 카메라)의 검출률이 수증기·가림 에피소드에서도 1.0이고 confidence도 0.42–0.55로 거의 같습니다. 이대로면 visibility 점수가 오염 프레임을 구분하지 못할 수 있습니다.
- 가림 에피소드(ep11)에서 병이 pot 앞을 가려도 pot이 box를 통째로 받습니다(0.55). box 마스크는 가려진 부분을 반영하지 못합니다.
- "the cabinet door"가 조리대 아래 서랍에 잡혀 object 검출률을 높입니다. 수증기 에피소드 첫 프레임에서는 gripper box가 전자레인지에 붙었습니다.
- 검토 후 고를 것: 프롬프트 수정, threshold 상향, box 대신 SAM 마스크.

**알게 된 문제**
- **E2 run은 30,000 step이 아니라 20,000 step으로 학습되고 있습니다.** sweep은 설정을 `학습 설정 → 조건 설정 → 방법 설정` 순으로 겹칩니다. 그런데 조건 설정(`cabinet_v1_train_*.yaml`)이 `defaults`로 `base.yaml`을 다시 불러와 `cabinet_v1_act.yaml`의 `train.steps: 30000`과 `num_workers: 4`를 `20000`, `2`로 되돌립니다. 바뀌는 값은 이 둘과 sweep이 따로 정하는 값(seed, 출력 폴더)뿐이고 모든 run이 같은 조건이라 방법 간 비교는 공정합니다. 고칠지(30,000으로 맞추고 끝난 run을 다시 학습) 20,000을 E2 설정으로 확정할지는 결정이 필요합니다. 섞이면 안 되므로 그때까지 설정은 바꾸지 않습니다.
- 학습 속도는 GPU가 아니라 CPU의 AV1 디코딩에 묶여 있습니다(GPU 사용률 0–3%). 영상을 한 번 풀어 캐시하면 몇 배 빨라질 수 있습니다(`/data2` 여유 376 GB). 공용 서버라 `num_workers`를 늘리는 것은 신중해야 합니다.
- `.gitignore`의 `data/`가 `src/svdt/data/`까지 막아 `svdt.data` 패키지가 저장소에 빠져 있었습니다. 5070256에서 고쳤습니다.

**아직 GPU에서 안 한 것**: 점수 산출(`svdt score`)과 그 sidecar가 필요한 학습, trust gate, `export-variants`, `rollout`, SmolVLA. AWS `g5.2xlarge`에서 2026-12-10에 확인한 내용은 [docs/aws-gpu.md](docs/aws-gpu.md)에 있습니다.

**알아 둘 한계**
- `oracle`은 오염 정답을 쓰므로 상한선으로만 보고합니다. 배포 가능한 방법으로 비교하면 안 됩니다.
- sim 변형(`export-variants`)의 복합 오염(영상 + 행동)은 manifest에 프레임 목록이 하나뿐입니다. 그래서 oracle이 그 구간을 두 축 모두 오염된 것으로 처리합니다. v1 manifest는 축별로 분리되어 있어 이 문제가 없습니다.
- SmolVLA는 chunk를 샘플링하므로 `policy-eval` 값에 샘플링 잡음이 있습니다(seed는 고정). ACT는 결정적입니다.
- offline action 오차는 대리 지표입니다. 성공률은 gym-aloha rollout으로만 잽니다.

**다음 작업**
1. detector overlay 검토 → 설정 확정 → P0-4 점수 산출 → `e2_priority1`, `e2_priority2_3`
2. E2 학습 step 수 결정(20,000 확정 또는 30,000으로 다시 학습)
3. 학습 속도: 영상 프레임 캐시
4. **LIBERO closed-loop**: 카메라 2대로 C3의 closed-loop 검증. lerobot 0.6.1의 `libero` env를 쓰며 Linux 전용입니다.

GPU 작업은 공용 H100 서버([docs/h100.md](docs/h100.md)) 또는 AWS EC2([docs/aws-gpu.md](docs/aws-gpu.md))에서 돌립니다.

세부 문서: [docs/confidence.md](docs/confidence.md), [docs/datasets.md](docs/datasets.md), [docs/aloha-cabinet.md](docs/aloha-cabinet.md)
