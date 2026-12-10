#!/usr/bin/env bash
# Provision a GPU host for svdt Phase 2 and verify it. Idempotent; run on the
# instance from the unpacked project root:
#
#   bash scripts/aws/remote_setup.sh            # env + CPU/GPU test suite
#   SVDT_SMOLVLA_PARITY=1 bash scripts/aws/remote_setup.sh   # + real-checkpoint parity
#   SVDT_TORCH_INDEX=cu126 bash scripts/aws/remote_setup.sh  # torch built for CUDA 12.6
#   SVDT_TORCH_PINS="torch==2.7.1 torchvision==0.22.1" ...     # exact versions
#
# SVDT_TORCH_INDEX pins the PyTorch wheel index. Use it on a host whose NVIDIA
# driver is older than the newest CUDA (e.g. the H100 server: driver CUDA 12.4,
# so cu126); without it the resolver may pick a CUDA 13 build that driver
# cannot run. Works on any Linux GPU host, not only AWS.
# SVDT_TORCH_PINS pins exact versions. On the H100 server (driver CUDA 12.4)
# torch 2.11+cu126 loads but its cuDNN 9.19 fails every convolution
# (CUDNN_STATUS_NOT_INITIALIZED); torch 2.7.1 (cuDNN 9.5) works.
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
  if sudo -n true 2>/dev/null; then
    echo "== installing ffmpeg"
    sudo apt-get update -qq && sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq ffmpeg
  else
    echo "warning: no FFmpeg libraries and no passwordless sudo; video decoding falls back to pyav (slower)"
  fi
fi

if ! command -v uv >/dev/null; then
  echo "== installing uv"
  curl -LsSf https://astral.sh/uv/install.sh | sh
fi

echo "== python env"
[ -d .venv ] || uv venv -p 3.12 .venv
TORCH_ARGS=()
if [ -n "${SVDT_TORCH_INDEX:-}" ]; then
  # Resolve torch/torchvision/... from the PyTorch index for that CUDA version
  # for the whole install, so a later dependency cannot upgrade them to a
  # build the driver cannot run.
  echo "== torch backend $SVDT_TORCH_INDEX"
  # --reinstall-package: an already installed torch of another CUDA build
  # satisfies the version requirement and would otherwise be kept.
  TORCH_ARGS=(--torch-backend "$SVDT_TORCH_INDEX" --reinstall-package torch --reinstall-package torchvision)
fi
read -r -a PINS <<< "${SVDT_TORCH_PINS:-}"
VIRTUAL_ENV="$ROOT/.venv" uv pip install -q "${TORCH_ARGS[@]}" -e ".[lerobot,segmentation,dev]" "${PINS[@]}"
.venv/bin/python - <<'EOF'
import shutil, subprocess, sys
import torch, lerobot
print("torch", torch.__version__, "cuda", torch.cuda.is_available(), torch.version.cuda)
print("lerobot", getattr(lerobot, "__version__", "?"))
if shutil.which("nvidia-smi"):
    if not torch.cuda.is_available():
        sys.exit("error: this host has NVIDIA GPUs but torch cannot use them "
                 "(driver too old for this build?); rerun with SVDT_TORCH_INDEX=cu126 or similar")
    # cuDNN can fail even when CUDA works (library newer than the driver)
    x = torch.randn(1, 3, 32, 32, device="cuda")
    torch.nn.Conv2d(3, 4, 3).cuda()(x)
    torch.cuda.synchronize()
    print("cudnn", torch.backends.cudnn.version(), "conv ok")
EOF

echo "== test suite"
.venv/bin/python -m pytest -p no:cacheprovider -o addopts="" -q || true

if [ "${SVDT_SMOLVLA_PARITY:-0}" = "1" ]; then
  echo "== real-checkpoint parity"
  SVDT_SMOLVLA_PARITY=1 .venv/bin/python -m pytest -p no:cacheprovider -o addopts="" -q tests/test_smolvla_parity.py
fi
