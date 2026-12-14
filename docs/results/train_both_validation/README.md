# train_both validation 결과 (ACT, batch 32, 20k step)

정리: 2026-12-14. test 10편과 따로 떼어 둔 validation 10편에서, test의 핵심 비교(`camera_dropout_random` 대 `selective`)가 재현되는지 확인했습니다.

## 결과 (validation action MAE, 낮을수록 좋음)

| 방법 | 평균 MAE [95% CI] | selective 대비 (paired) | 참고: test에서 selective 대비 |
|---|---|---|---|
| selective | 0.0661 [0.0621, 0.0702] | | |
| camera_dropout_random | **0.0638** [0.0599, 0.0676] | **−0.0023 [−0.0034, −0.0012] \*** | −0.0023 [−0.0037, −0.0006] \* |
| factorized_vt | 0.0676 [0.0635, 0.0717] | +0.0015 [−0.0003, +0.0030] | |

\* CI가 0을 포함하지 않음.

- 무작위 카메라 차단이 `selective`보다 낮은 결과는 validation에서도 같은 크기(−0.0023)로 나왔습니다.
- 이번 평가는 로컬에 체크포인트가 있던 AWS 학습 run 9개만 대상으로 했습니다. `uniform`을 비롯한 나머지 방법의 체크포인트는 H100에만 있어서 validation을 평가하지 않았습니다. 그래서 uniform 대비 차이는 이 표에 없습니다.
- 세 방법 모두 같은 서버(AWS g6e.12xlarge, L40S)에서 학습했습니다.

## 평가 설정

split만 다르고 나머지는 test 평가와 같습니다.

| 항목 | 값 |
|---|---|
| 데이터 | `robotvision-vla/aloha-cabinet-v1-validation`, 10 에피소드 |
| 명령 | `svdt policy-eval -c <run.json의 학습 설정들> <run>/final --split val --stride 5` |
| 평가 프레임 | 5프레임마다 1개 → run마다 chunk 3,000개 |
| CI | seed × 에피소드 crossed bootstrap, `svdt aggregate --split val --baseline selective` |
| 평가 서버 | AWS g5.2xlarge (A10G), 2026-12-14 |

## 파일

| 파일 | 내용 |
|---|---|
| `aggregate_val__vs_selective.md` / `.json` | 방법별 평균과 CI, selective 대비 paired 차이 |
| `per-seed/both__<방법>__s<seed>/eval_val.json` | seed별 평가 원본(에피소드별·관절별·chunk 단계별 MAE 포함) |
