# `train_visual` ACT 실험 결과 (E5/E6)

`camera_dropout_random`의 test action MAE가 **0.0669**로 가장 낮았습니다. 카메라별 목표 차단율을 맞춘 `selective_gate_only`와 비교하면 무작위 차단의 MAE가 **0.0017** 낮았습니다(95% CI [−0.0027, −0.0005]).

## 실험 설정

- 학습 데이터는 [ALOHA Cabinet v1 `train_visual`](https://huggingface.co/datasets/robotvision-vla/aloha-cabinet-v1-train_visual) 65편입니다. 41편은 원본 영상이며, 12편에는 수증기, 12편에는 세제병 가림이 들어갑니다. 영상 변형은 `cam_high`에만 적용되며 액션은 원본입니다.
- ACT, batch 32, 20,000스텝으로 방법 4개를 학습했습니다. 모든 방법에 seed `1000`, `1001`, `1002`를 사용했고, 12개 모두 NVIDIA L40S와 PyTorch `2.7.1+cu126`에서 학습했습니다.
- 평가에는 validation과 test 각 10편을 사용했습니다. `stride=5`로 전체 에피소드를 평가했으며, run마다 3,000개 액션 청크를 평가했습니다. Test는 [ALOHA Cabinet v1 test](https://huggingface.co/datasets/robotvision-vla/aloha-cabinet-v1-test)의 `v3.0` 커밋 `dfa41b2ef28c074a08fe4c4e91392b2e0d581bb0`으로 고정했습니다.
- 원본 EC2의 6개 run은 `bcee864` 기반 작업 디렉터리에서 실행됐으며, 당시 Git 작업 트리에 변경이 기록됐습니다. 나머지 6개 run은 원본 EC2에서 복사한 소스와 설정으로 실행됐고, 평가 자료에 별도 Git 커밋 기록이 없습니다.

## 결과

수치는 오프라인 action MAE입니다. 낮을수록 좋습니다. 95% 신뢰구간은 학습 시드와 에피소드를 재표집하는 crossed bootstrap으로 계산했습니다. 방법 간 차이는 같은 시드와 같은 에피소드를 짝지어 계산했습니다.

| 방법 | 입력 차단 | Validation MAE | Test MAE [95% CI] |
|---|---|---:|---:|
| `uniform` | 없음 | 0.0668 | 0.0698 [0.0650, 0.0738] |
| `selective_gate_only` | 신뢰도 기반 | 0.0657 | 0.0685 [0.0642, 0.0723] |
| `selective` | 신뢰도 기반 차단과 손실 가중 | 0.0656 | 0.0683 [0.0638, 0.0721] |
| `camera_dropout_random` | 같은 카메라별 비율로 무작위 차단 | **0.0634** | **0.0669** [0.0625, 0.0708] |

| Test 비교 | MAE 차이 | 95% CI |
|---|---:|---:|
| 무작위 차단 − `uniform` | −0.0029 | [−0.0045, −0.0013] |
| 무작위 차단 − `selective_gate_only` | −0.0017 | [−0.0027, −0.0005] |
| 무작위 차단 − `selective` | −0.0014 | [−0.0025, +0.0001] |

### 카메라 차단율

목표 차단율은 동일한 sidecar에서 산출했습니다. 다음은 카메라별 목표 차단율과 학습 중 관측된 세 시드의 평균입니다.

| 카메라 | 공통 목표 | `selective_gate_only` 실측 | `camera_dropout_random` 실측 |
|---|---:|---:|---:|
| `cam_high` | 16.48% | 16.48% | 16.44% |
| `cam_left_wrist` | 2.76% | 2.76% | 2.76% |
| `cam_right_wrist` | 4.90% | 4.90% | 4.91% |

작업 하나의 원본 test 영상 10편에서 얻은 결과입니다. 이번 비교에서는 신뢰도로 차단할 시점을 골랐을 때의 추가 이득이 확인되지 않았습니다. 차단 방식을 비교한 결과의 범위는 이 오프라인 행동 오차까지이며, 가림이 있는 입력에서의 로봇 작업 성공률은 추가 평가가 필요합니다. `train_both` 비교는 [팀 실험 문서](../../../EXPERIMENTS.md#e6-dropout-증강과-구분-p3-c3-통제)에 있습니다.

## 결과 파일

- [시드별 평가 JSON](per-seed)은 실험 폴더마다 `eval_val.json`과 `eval_test.json`을 제공합니다. Validation과 test 각각 12개이며, 각 파일에 에피소드별 MAE와 평가 설정이 들어 있습니다.
- Validation 집계는 [`uniform` 기준](aggregate_val.json)과 [`camera_dropout_random` 기준](aggregate_val_vs_random.json)으로 확인할 수 있습니다.
