#!/usr/bin/env bash
# Work on the shared H100 server over SSH (host alias in ~/.ssh/config, default "H100").
#
#   scripts/h100/h100.sh gpus                    # per-GPU memory/utilisation and who uses them
#   scripts/h100/h100.sh push [--data]           # code (and, first time, data/robotvision-vla) -> server
#   scripts/h100/h100.sh setup                   # venv with torch for CUDA 12.6 + tests (background job "setup")
#   scripts/h100/h100.sh run  <name> <cmd...>    # background job in the project dir, venv active, log in outputs/logs/<name>.log
#   scripts/h100/h100.sh tail <name> [lines]     # last lines of that log
#   scripts/h100/h100.sh done <name>             # "[exit N]" once finished, else "running"
#   scripts/h100/h100.sh jobs                    # this user's svdt processes
#   scripts/h100/h100.sh exec <cmd...>           # short command, wait for output
#   scripts/h100/h100.sh pull [subdir]           # outputs/<subdir> (no checkpoints) -> ./outputs/h100/
#
# The server is shared: pick free GPUs with `gpus` and pass them explicitly
# (CUDA_VISIBLE_DEVICES=... or `svdt sweep --gpus ...`). Jobs run under nohup
# and survive a dropped connection. Needs key-based SSH login (no password).
set -euo pipefail

HOST="${H100_HOST:-H100}"
REMOTE_DIR="${H100_DIR:-svdt}"   # relative to the remote home directory
# The home disk (/) is nearly full on this server. Project, venv, data,
# checkpoints and every download cache live on a data disk instead; ~/svdt is
# a symlink to it.
DATA_ROOT="${H100_DATA_ROOT:-/data2/seong}"
CACHE_ENV="export XDG_CACHE_HOME=$DATA_ROOT/.cache UV_CACHE_DIR=$DATA_ROOT/.cache/uv HF_HOME=$DATA_ROOT/.cache/huggingface TORCH_HOME=$DATA_ROOT/.cache/torch"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
SSH=(ssh -o BatchMode=yes -o ConnectTimeout=20 -o ServerAliveInterval=30 "$HOST")

# The server limits how fast new SSH connections may arrive and closes the
# extra ones ("Connection closed", exit 255): wait and retry instead of failing.
with_retry() {
  local attempt=1 code
  while :; do
    "$@" && return 0
    code=$?
    if [ "$code" -ne 255 ] || [ "$attempt" -ge 5 ]; then return "$code"; fi
    echo "ssh refused (attempt $attempt), retrying in $((attempt * 20)) s" >&2
    sleep $((attempt * 20))
    attempt=$((attempt + 1))
  done
}
remote() { with_retry "${SSH[@]}" "bash -lc $(printf '%q' "$1")"; }
ACTIVATE="$CACHE_ENV && cd ~/$REMOTE_DIR && mkdir -p outputs/logs && if [ -f .venv/bin/activate ]; then source .venv/bin/activate; fi"

action="${1:-}"
shift || true
case "$action" in
  gpus)
    remote "nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv,noheader
echo; nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv,noheader | while IFS=, read -r uuid pid mem; do
  idx=\$(nvidia-smi --query-gpu=index,uuid --format=csv,noheader | grep \"\$uuid\" | cut -d, -f1)
  echo \"gpu \$idx pid\$pid \$(ps -o user= -p \$pid 2>/dev/null) \$mem\"
done"
    ;;
  push)
    cd "$ROOT"
    remote "mkdir -p $DATA_ROOT/$REMOTE_DIR $DATA_ROOT/.cache && { [ -e ~/$REMOTE_DIR ] || ln -s $DATA_ROOT/$REMOTE_DIR ~/$REMOTE_DIR; } && echo project dir \$(readlink -f ~/$REMOTE_DIR)"
    # A retry must rebuild the whole pipe: a failed ssh has already eaten the stream.
    send() {  # send <remote extract command> <local tar args...>
      with_retry bash -c 'host="$1" cmd="$2"; shift 2; tar "$@" | ssh -o BatchMode=yes -o ConnectTimeout=20 -o ServerAliveInterval=30 "$host" "$cmd"' \
        _ "$HOST" "$@"
    }
    send "tar -xzf - -C ~/$REMOTE_DIR/ && echo code unpacked" \
      --exclude=./data --exclude=./outputs --exclude=./tmp --exclude=./.cache --exclude=./.git \
      --exclude=./.venv --exclude='*.egg-info' --exclude=__pycache__ --exclude=.pytest_cache -czf - .
    # corruption manifests are small evaluation inputs kept under outputs/
    send "tar -xf - -C ~/$REMOTE_DIR/" -cf - outputs/corruption_manifest__cabinet_v1_train_visual.json \
      outputs/corruption_manifest__cabinet_v1_train_action.json outputs/corruption_manifest__cabinet_v1_train_both.json
    if [ "${1:-}" = "--data" ]; then
      for repo in data/robotvision-vla/*/; do
        repo="${repo%/}"
        echo "sending $repo ($(du -sh "$repo" | cut -f1))"
        send "tar -xf - -C ~/$REMOTE_DIR/ && echo ok" --exclude=.cache -cf - "$repo"
      done
      remote "du -sh ~/$REMOTE_DIR/data/robotvision-vla/*"
    fi
    ;;
  setup)
    exec bash "${BASH_SOURCE[0]}" run setup "SVDT_TORCH_INDEX=\${SVDT_TORCH_INDEX:-cu126} SVDT_TORCH_PINS='torch==2.7.1 torchvision==0.22.1' bash scripts/aws/remote_setup.sh"
    ;;
  run)
    name="$1"; shift
    job="$*"
    remote "$ACTIVATE
cat > outputs/logs/$name.sh <<'SVDT_JOB_EOF'
$job
SVDT_JOB_EOF
cat > outputs/logs/$name.wrap.sh <<'SVDT_JOB_EOF'
$CACHE_ENV
if [ -f .venv/bin/activate ]; then source .venv/bin/activate; fi
export PYTHONUNBUFFERED=1
bash outputs/logs/$name.sh
echo \"[exit \$?]\"
SVDT_JOB_EOF
setsid nohup bash outputs/logs/$name.wrap.sh > outputs/logs/$name.log 2>&1 < /dev/null &
echo started $name"
    ;;
  tail)
    remote "tr '\\r' '\\n' < ~/$REMOTE_DIR/outputs/logs/$1.log | grep -v '^\\s*\$' | tail -n ${2:-30}"
    ;;
  done)
    remote "grep -h '^\\[exit' ~/$REMOTE_DIR/outputs/logs/$1.log || echo running"
    ;;
  jobs)
    remote "pgrep -u \$(id -u) -af 'svdt|lerobot' || echo 'no svdt job running'"
    ;;
  exec)
    remote "$ACTIVATE && $*"
    ;;
  pull)
    sub="${1:-}"
    mkdir -p "$ROOT/outputs/h100"
    with_retry "${SSH[@]}" "cd ~/$REMOTE_DIR/outputs && tar --exclude='*.safetensors' --exclude='*.pt' --exclude='*.pth' -cf - ${sub:-.}" \
      | tar -xf - -C "$ROOT/outputs/h100"
    echo "pulled into outputs/h100/${sub}"
    ;;
  *)
    sed -n 2,19p "${BASH_SOURCE[0]}"
    exit 1
    ;;
esac
