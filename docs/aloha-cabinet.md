# ALOHA Cabinet 데이터셋 사용법

[LeRobot ALOHA Mobile Cabinet](https://huggingface.co/datasets/lerobot/aloha_mobile_cabinet)의 로봇 시연을 바탕으로, 영상 가림과 액션 라벨 오염이 SmolVLA 학습에 어떤 영향을 주는지 비교하는 데이터셋입니다. 작업은 상단 캐비닛을 열고, 물체를 넣은 뒤 닫는 것입니다.

학습용 데이터에는 **영상 가림 2종**(연기, 세제병)과 **액션 라벨 변형 3종**(노이즈, 이상치, 시간 지연), 총 **5종의 변형**을 사용했습니다. 아래 네 학습 조건에서 각 변형을 단독으로 적용한 경우와 영상·액션을 함께 변형한 경우를 비교할 수 있습니다.

## 데이터셋 선택

데이터는 Hugging Face의 `robotvision-vla` 조직 아래 **비공개 저장소 6개**로 공유합니다. 팀원은 조직 초대를 수락하고, 읽기 권한이 있는 본인의 Hugging Face 계정으로 로그인하세요. 아래 저장소 모두 LeRobot용 `v3.0` 태그가 있습니다. [Hugging Face 팀 조직](https://huggingface.co/robotvision-vla)

| 조건 | Hugging Face 저장소 ID | 구성 |
|---|---|---|
| `train_clean` | [robotvision-vla/aloha-cabinet-v1-train_clean](https://huggingface.co/datasets/robotvision-vla/aloha-cabinet-v1-train_clean) | 원본 기준선 65편 |
| `train_visual` | [robotvision-vla/aloha-cabinet-v1-train_visual](https://huggingface.co/datasets/robotvision-vla/aloha-cabinet-v1-train_visual) | 원본 41편 + 전체 구간 연기 12편 + 세제병 가림 12편 |
| `train_action` | [robotvision-vla/aloha-cabinet-v1-train_action](https://huggingface.co/datasets/robotvision-vla/aloha-cabinet-v1-train_action) | 원본 41편 + noise 8편 + outlier 8편 + temporal shift 8편 |
| `train_both` | [robotvision-vla/aloha-cabinet-v1-train_both](https://huggingface.co/datasets/robotvision-vla/aloha-cabinet-v1-train_both) | 원본 41편 + 영상·액션을 함께 변형한 24편. 가림 2종 × 액션 오염 3종에 4편씩 |
| `validation` | [robotvision-vla/aloha-cabinet-v1-validation](https://huggingface.co/datasets/robotvision-vla/aloha-cabinet-v1-validation) | 원본 영상·액션 10편 |
| `test` | [robotvision-vla/aloha-cabinet-v1-test](https://huggingface.co/datasets/robotvision-vla/aloha-cabinet-v1-test) | 원본 영상·액션 10편 |

원본 85편을 에피소드 단위로 **65 / 10 / 10**으로 나눴습니다. 네 학습 조건은 같은 원본 65편을 사용하고, 변형 조건에서 사용할 24편의 원본 ID도 공통입니다. 각 학습 조건은 에피소드당 첫 5프레임을 제외한 **97,175프레임**입니다. Validation과 test는 각각 **15,000프레임**입니다.

## 데이터 변형 5종

| 대상 | 변형 | 적용 방식 | 학습 조건별 적용 편수 |
|---|---|---|---|
| 영상 | **전체 구간 연기 (Steam)** | `cam_high` 전 구간에 연기를 합성하고, 집기와 들어 올리기 시작을 포함하는 3초 동안 더 짙게 합성합니다. 연기 조건을 포함한 각 학습 데이터셋에는 연기 프레임이 **17,940개(18.5%)** 있습니다. | `train_visual` 12편, `train_both` 12편 |
| 영상 | **세제병 가림 (Object occlusion)** | 집는 구간을 포함한 3초(150프레임) 동안 `cam_high`에 세제병을 합성해 대상 물체 일부를 가립니다. | `train_visual` 12편, `train_both` 12편 |
| 액션 | **노이즈 (Action noise)** | 선택한 에피소드에서 **450프레임**의 액션에 평균이 0인 가우시안 노이즈를 더합니다. 표준편차는 관절별 범위의 **2%**입니다. | `train_action` 8편, `train_both` 8편 |
| 액션 | **이상치 (Action outlier)** | 선택한 에피소드에서 **15프레임**을 골라 프레임당 관절 **1~2개**에 해당 관절 범위의 **±15%**를 더합니다. | `train_action` 8편, `train_both` 8편 |
| 액션 | **시간 지연 (Action temporal shift)** | 관측 `t`에 같은 에피소드의 `action[t-5]`를 사용합니다. **50fps에서 100ms**에 해당합니다. | `train_action` 8편, `train_both` 8편 |

관절별 범위는 원본 학습 데이터의 `95백분위 − 5백분위`입니다. 영상 가림은 `cam_high`에 적용되며, 양쪽 손목 카메라는 원본 시야를 제공합니다. `train_both`에서는 각 에피소드에 `train_visual`과 같은 영상 변형, `train_action`과 같은 액션 변형을 적용합니다.

## 팀원용 빠른 시작

LeRobot 0.7 계열의 데이터셋 기능과 PyAV가 설치된 환경에서 실행하세요. 비공개 저장소를 사용하는 경우 데이터셋에 읽기 권한이 있는 Hugging Face 계정으로 로그인하세요. [Hugging Face 로그인 안내](https://huggingface.co/docs/huggingface_hub/quick-start)

```bash
hf auth login
export ALOHA_HF_OWNER="robotvision-vla"
export ALOHA_VARIANT="train_clean"
export ALOHA_REPO_ID="${ALOHA_HF_OWNER}/aloha-cabinet-v1-${ALOHA_VARIANT}"
```

### 첫 프레임 읽기

```bash
python - <<'PY'
import os
from lerobot.datasets import LeRobotDataset

dataset = LeRobotDataset(
    os.environ["ALOHA_REPO_ID"], revision="v3.0", video_backend="pyav"
)
frame = dataset[0]
print("에피소드 / 프레임:", dataset.num_episodes, len(dataset))
print("상단 카메라:", tuple(frame["observation.images.cam_high"].shape))
print("상태:", tuple(frame["observation.state"].shape))
print("액션:", tuple(frame["action"].shape))
PY
```

`train_clean`이라면 65개 에피소드, 97,175프레임이 나옵니다. 상단 영상은 `(3, 480, 640)`, 상태와 액션은 각각 `(14,)`입니다. 이 방식은 Hugging Face에서 필요한 파일을 내려받아 LeRobot의 로컬 캐시에 저장합니다. [LeRobot v3 형식](https://huggingface.co/docs/lerobot/main/lerobot-dataset-v3)

### EC2에서 SmolVLA 학습 시작

SmolVLA 학습 환경에서 먼저 1,000스텝으로 입력과 학습이 정상인지 확인하는 예시입니다. 다른 조건은 `ALOHA_VARIANT`를 바꾼 뒤 `ALOHA_REPO_ID`도 다시 설정하세요. [SmolVLA 기본 모델](https://huggingface.co/lerobot/smolvla_base)

```bash
lerobot-train \
  --policy.path=lerobot/smolvla_base \
  --policy.input_features=null \
  --policy.output_features=null \
  --policy.device=cuda \
  --policy.push_to_hub=false \
  --dataset.repo_id="$ALOHA_REPO_ID" \
  --dataset.revision=v3.0 \
  --dataset.video_backend=pyav \
  --batch_size=8 \
  --steps=1000 \
  --seed=20261203 \
  --output_dir="outputs/train/aloha_cabinet_v1_${ALOHA_VARIANT}_1k" \
  --job_name="aloha_cabinet_v1_${ALOHA_VARIANT}_1k"
```

조건별 성능을 비교할 때는 같은 기본 모델, 학습 스텝, 배치 크기와 시드를 사용하세요. 현재 validation과 test는 **원본 영상과 원본 액션으로 평가하는 세트**입니다. 증기 또는 물체 가림에 대한 성능을 따로 비교하려면 같은 평가 에피소드의 영상에 가림을 합성하고 원본 액션으로 평가하세요. 저장된 영상에서 측정한 액션 오차와 환경에서 측정한 rollout 성공률은 별도로 기록하세요.

### 파일을 원하는 경로에 내려받기

```bash
export ALOHA_LOCAL_DATASET="$PWD/datasets/aloha_cabinet_v1/$ALOHA_VARIANT"
hf download "$ALOHA_REPO_ID" \
  --repo-type dataset --revision v3.0 --local-dir "$ALOHA_LOCAL_DATASET"
```

내려받은 경로를 사용하려면 Python의 `LeRobotDataset(..., root=os.environ["ALOHA_LOCAL_DATASET"])` 또는 학습 명령의 `--dataset.root="$ALOHA_LOCAL_DATASET"`에 지정하세요. [Hugging Face 다운로드 안내](https://huggingface.co/docs/huggingface_hub/en/guides/cli)

## 파일 구조

| 경로 | 내용 |
|---|---|
| `data/` | 프레임별 상태, effort, 액션(각 14차원), 인덱스와 타임스탬프가 담긴 Parquet |
| `videos/` | `cam_high`, 왼쪽 손목, 오른쪽 손목의 640×480, 50fps MP4 |
| `meta/` | 데이터 형식, 정규화 통계, 작업 이름, 에피소드별 데이터·영상 위치 |
| `source_episode_map.json` | 해당 데이터셋의 에피소드 ID, 원본 에피소드 ID 및 적용된 영상·액션 변형 |
| `build_settings.json` | 변형 강도, 시드, 연기 위치와 타이밍 등 생성 설정 |

## 데이터셋 관리자용 업로드

아래 명령은 완성된 로컬 데이터 폴더에서 실행합니다. `ALOHA_DATA_ROOT`는 학습 폴더 4개와 `validation`, `test`가 들어 있는 상위 경로입니다. `ALOHA_HF_OWNER`에는 업로드 권한이 있는 이름을 넣으세요. 예시는 **새 비공개 저장소 6개**를 만드는 설정입니다. `push_to_hub()`가 영상과 메타데이터를 올리고 `v3.0` 태그를 붙입니다. [LeRobot 업로드 구현](https://github.com/huggingface/lerobot/blob/main/src/lerobot/datasets/lerobot_dataset.py)

```bash
hf auth login
export ALOHA_HF_OWNER="YOUR_HF_OWNER"
export ALOHA_DATA_ROOT="$PWD/aloha_cabinet_v1"

python - <<'PY'
import json
import os
from pathlib import Path
from lerobot.datasets import LeRobotDataset

owner = os.environ["ALOHA_HF_OWNER"]
if owner == "YOUR_HF_OWNER":
    raise SystemExit("ALOHA_HF_OWNER를 실제 사용자명 또는 팀 조직명으로 바꾸세요.")

root = Path(os.environ["ALOHA_DATA_ROOT"])
names = ("train_clean", "train_visual", "train_action", "train_both", "validation", "test")
for name in names:
    info = json.loads((root / name / "meta" / "info.json").read_text())
    expected = (65, 97175) if name.startswith("train_") else (10, 15000)
    if (info["total_episodes"], info["total_frames"]) != expected:
        raise ValueError(f"{name}: 데이터셋 개수를 확인하세요.")

for name in names:
    repo_id = f"{owner}/aloha-cabinet-v1-{name}"
    dataset = LeRobotDataset(repo_id, root=root / name, video_backend="pyav")
    dataset.push_to_hub(
        private=True,
        license="apache-2.0",
        tags=["aloha", "smolvla"],
        dataset_description=(
            f"**Condition:** `{name}`. Derived from "
            "[LeRobot ALOHA Mobile Cabinet](https://huggingface.co/datasets/lerobot/aloha_mobile_cabinet). "
            "See `source_episode_map.json` and `build_settings.json` for episode assignments and modifications."
        ),
    )
    print(f"https://huggingface.co/datasets/{repo_id}")
PY
```

새 저장소에 업로드한 경우 팀원 계정으로 저장소에 접근해 첫 프레임을 읽고, 위 표에 새 저장소 ID를 반영하세요.

## 원본 출처

- [사용한 LeRobot ALOHA Mobile Cabinet 원본 리비전 `7a752b3`](https://huggingface.co/datasets/lerobot/aloha_mobile_cabinet/tree/7a752b39f7e69de7e38aee485a6bab07528a061a) · Apache-2.0
- [Mobile ALOHA 연구 프로젝트](https://mobile-aloha.github.io/)
