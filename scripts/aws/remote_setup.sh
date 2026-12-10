#!/usr/bin/env bash
# Provision a GPU host for svdt Phase 2 and verify it. Idempotent; run on the
# instance from the unpacked project root:
#
#   bash scripts/aws/remote_setup.sh            # env + CPU/GPU test suite
#   SVDT_SMOLVLA_PARITY=1 bash scripts/aws/remote_setup.sh   # + real-checkpoint parity
#
# Installs uv (user space), a Python 3.12 venv in .venv and the project with
# the lerobot, segmentation and dev extras. Model weights and datasets are
# downloaded from the Hugging Face Hub only by the commands that need them.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
export PATH="$HOME/.local/bin:$PATH"

echo "== host"
uname -a
command -v nvidia-smi >/dev/null && nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv || echo "no nvidia-smi"
df -h "$ROOT" | tail -1

# torchcodec (LeRobot's default video decoder) loads the system FFmpeg libraries;
# without them it falls back to the much slower pyav decoder.
if ! ldconfig -p | grep -q libavutil; then
  echo "== installing ffmpeg"
  sudo apt-get update -qq && sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq ffmpeg
fi

if ! command -v uv >/dev/null; then
  echo "== installing uv"
  curl -LsSf https://astral.sh/uv/install.sh | sh
fi

echo "== python env"
[ -d .venv ] || uv venv -p 3.12 .venv
VIRTUAL_ENV="$ROOT/.venv" uv pip install -q -e ".[lerobot,segmentation,dev]"
.venv/bin/python - <<'EOF'
import torch, lerobot
print("torch", torch.__version__, "cuda", torch.cuda.is_available(), torch.version.cuda)
print("lerobot", getattr(lerobot, "__version__", "?"))
EOF

echo "== test suite"
.venv/bin/python -m pytest -p no:cacheprovider -o addopts="" -q || true

if [ "${SVDT_SMOLVLA_PARITY:-0}" = "1" ]; then
  echo "== real-checkpoint parity"
  SVDT_SMOLVLA_PARITY=1 .venv/bin/python -m pytest -p no:cacheprovider -o addopts="" -q tests/test_smolvla_parity.py
fi
