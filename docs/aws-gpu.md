# AWS GPU 서버 사용 절차

GPU가 필요한 작업(점수 산출의 detector, ACT/SmolVLA 학습, `policy-eval`, rollout)을 AWS EC2에서 돌리는 방법입니다. 서버 구성은 [scripts/aws/gpu-host.yaml](../scripts/aws/gpu-host.yaml)(CloudFormation) 하나로 정의되어 있습니다.

상태: 2026-12-10에 이 절차를 처음부터 끝까지 실행했습니다. 배포 → 업로드 → 환경 설치 → smoke(아래 표) → 결과 회수 → 스택과 버킷 삭제까지 진행했습니다. 지금은 계정에 이 절차로 만든 자원이 남아 있지 않습니다. 다시 쓸 때는 4단계부터 시작합니다.

**2026-12-10 smoke 결과** (`g5.2xlarge`, A10G, `train_both`, ACT, batch 8)

| 확인한 것 | 결과 |
|---|---|
| 환경 | torch 2.11.0+cu130, lerobot 0.6.1, CUDA 사용 가능 |
| 테스트 | 216 통과, 3 건너뜀, 2 실패(이후 수정함) |
| `uniform` 1k step | loss 84.7 → 1.90, 약 280초 |
| `small_loss` 1k step | loss 84.7 → 1.89, 약 270초. warm-up이 1,000 step이라 이 run에서는 가중이 켜지지 않음 |
| `small_loss` 300 step, warm-up 100 | 100 step 이후 배치마다 2/8개를 0.15로 낮춤(평균 가중 0.7875), loss 계속 감소 |
| 카메라 gate (random 0.3) 200 step | 카메라별 실제 제거율 0.28–0.30, loss 84.7 → 3.68 |
| `policy-eval --max-batches 2` | 두 run 모두 test 저장소에서 실행됨(chunk 32개, action MAE 약 0.125) |
| `compare` | 실행됨. 2 batch는 에피소드 1개뿐이라 CI가 없는 것이 정상 |

- 1k step에 약 270–280초가 걸렸습니다(데이터 로딩 포함). 단순 계산으로 30k step run 하나는 약 2–2.5시간, 약 $3–4입니다. 아직 추정치이고, FFmpeg을 설치해 빠른 decoder를 쓰면 줄어들 수 있습니다.
- smoke에서 찾아 고친 것: `remote.sh run`이 venv가 생기기 전에는 시작되지 않던 문제, 로그 출력 버퍼링, Windows 콘솔에서 progress bar 문자 때문에 `tail`이 실패하던 문제, FFmpeg이 없어 느린 pyav decoder로 넘어가던 문제(`remote_setup.sh`가 이제 설치함), `policy-eval` 리포트가 학습 방법을 eval 설정에서 읽어 잘못 표시하던 문제.
- 서버의 torch(2.11)는 공용 H100 서버(2.7.1)와 버전이 다릅니다. 두 서버의 결과를 섞어 비교할 때는 이 차이를 기록해 두세요.

계정에는 2026-12-09에 콘솔에서 만든 정지 상태의 `svdt-gpu-seong`(g6e.xlarge, SSH 키 `svdt-seong`)이 이미 있습니다. 이 서버에는 SSM 권한(IAM 역할)이 없어서 아래 스크립트로는 다룰 수 없습니다.

## 구성

| 항목 | 내용 |
|---|---|
| 서버 | EC2 `g5.2xlarge` (A10G 1개, 8 vCPU, 32 GiB), 서울 리전 `ap-northeast-2`, Deep Learning Base AMI (Ubuntu 22.04) |
| 접속 | SSM만 사용합니다. SSH 키와 열린 포트가 없습니다. |
| 저장소 | 비공개 S3 버킷 1개. 코드, 데이터, 결과가 PC ↔ S3 ↔ 서버로 오갑니다. |
| 디스크 | 300 GiB gp3 (암호화) |
| 비용 보호 | CPU 사용률이 1시간 동안 3% 미만이면 서버가 자동으로 정지합니다. |

v1 데이터는 PC에 받아 둔 사본(약 5.7 GB)을 S3로 올립니다. 그래서 서버에 Hugging Face 토큰을 둘 필요가 없습니다.

## 비용 (2026-12-10 기준 서울 리전 on-demand)

| 인스턴스 | GPU | 시간당 |
|---|---|---|
| g6.xlarge | L4, 4 vCPU | 약 $0.99 |
| g5.xlarge | A10G, 4 vCPU | 약 $1.24 |
| **g5.2xlarge** (기본값) | A10G, 8 vCPU | 약 $1.49 |
| g6e.xlarge | L40S, 4 vCPU | 약 $2.29 |

- 정지 상태에서는 GPU 요금이 없고 디스크 요금(300 GiB)만 나옵니다.
- 1k step이 약 4.5분이었으므로, 30k step run 하나는 약 2–2.5시간(약 $3–4)으로 추정합니다. E2 우선순위 45 run이면 대략 $140–180입니다.

## 직접 하셔야 하는 일

아래 1–3은 계정 권한과 결제에 관한 일이라 대신할 수 없습니다.

**1. AWS 로그인** (PC의 터미널에서)

이 PC에는 SSO 프로필 `snu-robot-vision`(서울 리전)이 이미 설정되어 있습니다.

```bash
aws sso login --profile snu-robot-vision      # 브라우저에서 승인
aws sts get-caller-identity --profile snu-robot-vision   # 계정이 보이면 성공
```

- 세션이 만료되어 `Token has expired` 같은 오류가 나면 같은 명령으로 다시 로그인합니다.
- `scripts/aws/`의 스크립트는 이 프로필을 기본으로 씁니다. 아래의 직접 치는 `aws` 명령에는 `--profile snu-robot-vision`을 붙이거나 먼저 `export AWS_PROFILE=snu-robot-vision`을 실행합니다.
- 필요한 권한: CloudFormation, EC2, IAM 역할 생성, S3, SSM, CloudWatch, Service Quotas.

**2. GPU 한도 확인과 증설 요청**

2026-12-10에 확인한 값은 96 vCPU라서 증설이 필요 없습니다(`g5.2xlarge` 하나에 vCPU 8). 아래는 다시 확인할 때 쓰는 명령입니다.

```bash
aws service-quotas get-service-quota --service-code ec2 --quota-code L-DB2E81BA \
  --region ap-northeast-2 --query "Quota.Value"
# 8보다 작으면:
aws service-quotas request-service-quota-increase --service-code ec2 \
  --quota-code L-DB2E81BA --desired-value 8 --region ap-northeast-2
```

한도 이름은 "Running On-Demand G and VT instances"입니다. 승인에는 몇 시간에서 며칠이 걸릴 수 있습니다.

**3. 비용 승인**

서버를 만들고 학습을 시작하는 것은 요금이 나가는 일입니다. EXPERIMENTS.md의 규칙대로 묶음(P0-6 smoke, E2 우선순위 1 등)마다 시작 전에 승인해 주세요.

## 그다음 순서

1–3이 끝나면 아래는 직접 하셔도 되고 Claude에게 맡기셔도 됩니다. 모두 프로젝트 폴더의 Git Bash에서 실행합니다.

```bash
# 4. 서버 만들기 (5분 안팎)
aws cloudformation deploy --stack-name svdt-gpu --region ap-northeast-2 \
  --template-file scripts/aws/gpu-host.yaml --capabilities CAPABILITY_IAM

# 5. 코드와 데이터 올리기 (데이터는 처음 한 번만; 5.9 GB 업로드는 회선에 따라 1시간 이상)
scripts/aws/sync_up.sh --data

# 6. 환경 설치와 테스트 (백그라운드 작업 "setup", 약 5–10분)
scripts/aws/remote.sh setup
scripts/aws/remote.sh done setup      # 끝나면 [exit 0]
scripts/aws/remote.sh tail setup

# 7. smoke: 1k step
scripts/aws/remote.sh run smoke_uniform svdt train -c configs/train/cabinet_v1_act.yaml \
  -c configs/weighting/uniform.yaml -o train.steps=1000 -o train.output_dir=outputs/train/smoke_uniform
scripts/aws/remote.sh tail smoke_uniform
scripts/aws/remote.sh jobs

# 8. 결과 가져오기 (checkpoint 제외 → outputs/aws/)
scripts/aws/remote.sh pull

# 9. 쉬는 동안에는 정지
scripts/aws/remote.sh stop      # 다시 켤 때: scripts/aws/remote.sh start
```

코드를 고친 뒤에는 `scripts/aws/sync_up.sh`(데이터 없이)만 다시 실행하면 됩니다.

## 끝낼 때

```bash
scripts/aws/remote.sh pull            # 또는 pull --all (checkpoint 포함)
export AWS_PROFILE=snu-robot-vision AWS_REGION=ap-northeast-2
B=$(aws cloudformation describe-stacks --stack-name svdt-gpu \
  --query "Stacks[0].Outputs[?OutputKey=='BucketName'].OutputValue" --output text)
aws cloudformation delete-stack --stack-name svdt-gpu
aws cloudformation wait stack-delete-complete --stack-name svdt-gpu
aws s3 rm "s3://$B" --recursive && aws s3api delete-bucket --bucket "$B"   # 비용을 0으로
```

- 서버와 디스크는 지워집니다. 서버에만 있는 checkpoint는 먼저 `pull --all`로 받아 두세요.
- S3 버킷은 템플릿상 스택을 지워도 **남습니다**(결과 보호). 비용을 남기지 않으려면 위처럼 비우고 삭제합니다.

## 알아 둘 점

- `remote.sh run`으로 시작한 작업은 터미널을 닫아도 계속 돕니다. 끝나면 결과(checkpoint 제외)를 S3로 올립니다.
- 자동 정지는 CPU 사용률 기준입니다. 업로드를 기다리는 동안처럼 서버가 1시간 넘게 놀면 정지하므로, 다시 쓸 때는 `remote.sh start`로 켭니다. 학습 중에는 영상 디코딩 때문에 CPU가 바쁘므로 정지하지 않습니다. 필요 없으면 배포할 때 `--parameter-overrides StopWhenIdle=false`를 줍니다.
- `remote.sh exec`의 출력은 SSM 제한으로 약 24,000자까지만 보입니다. 긴 로그는 `tail`로 봅니다.
- gym-aloha rollout(P4)에는 simulator 패키지와 `MUJOCO_GL=egl` 설정이 더 필요합니다. `remote_setup.sh`는 아직 이것을 설치하지 않습니다.
- 기존 `scripts/aws/push_via_ssm.sh`는 git 저장소가 필요한 예전 방식입니다. `sync_up.sh`가 대신합니다.
