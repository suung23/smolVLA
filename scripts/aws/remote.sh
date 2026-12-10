#!/usr/bin/env bash
# Run something on the GPU host from this PC (SSM Run Command; no SSH key, no open port).
#
#   scripts/aws/remote.sh setup                 # install the environment + test suite (background job "setup")
#   scripts/aws/remote.sh run   <name> <cmd...> # start a long job in the background, log to outputs/logs/<name>.log
#   scripts/aws/remote.sh tail  <name> [lines]  # last lines of that log
#   scripts/aws/remote.sh done  <name>          # "[exit N]" once the job has finished, else "running"
#   scripts/aws/remote.sh jobs                  # running svdt jobs and GPU use
#   scripts/aws/remote.sh exec  <cmd...>        # short command, wait for the output
#   scripts/aws/remote.sh pull                  # outputs (no checkpoints) -> ./outputs/aws
#   scripts/aws/remote.sh pull --all            # ... including checkpoints
#   scripts/aws/remote.sh stop | start | status # the instance itself (stop = no GPU charge)
#
# <cmd...> runs in the project folder with the venv active, e.g.
#   scripts/aws/remote.sh run smoke_uniform svdt train -c configs/train/cabinet_v1_act.yaml \
#       -c configs/weighting/uniform.yaml -o train.steps=1000 -o train.output_dir=outputs/train/smoke_uniform
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
load_stack

# The venv exists only after `setup`; commands before that run without it.
ACTIVATE="cd $REMOTE_DIR && mkdir -p outputs/logs && if [ -f .venv/bin/activate ]; then source .venv/bin/activate; fi"
action="${1:-}"
shift || true

case "$action" in
  setup)
    # background job: installing torch + lerobot takes longer than one SSM call should wait
    exec bash "${BASH_SOURCE[0]}" run setup bash scripts/aws/remote_setup.sh
    ;;
  done)
    # exit code of a finished job, or "running"
    remote_run "grep -h '^\[exit' $REMOTE_DIR/outputs/logs/$1.log || echo running"
    ;;
  exec)
    remote_run "$ACTIVATE && $*"
    ;;
  run)
    name="$1"; shift
    remote_run "
set -e
$ACTIVATE
cat > outputs/logs/$name.sh <<'SVDT_JOB_EOF'
$*
SVDT_JOB_EOF
cat > outputs/logs/$name.wrap.sh <<'SVDT_JOB_EOF'
if [ -f .venv/bin/activate ]; then source .venv/bin/activate; fi
export PYTHONUNBUFFERED=1
bash outputs/logs/$name.sh
echo \"[exit \$?]\"
aws s3 sync outputs s3://$BUCKET/outputs --only-show-errors --exclude '*.safetensors' --exclude '*.pt'
SVDT_JOB_EOF
setsid nohup bash outputs/logs/$name.wrap.sh > outputs/logs/$name.log 2>&1 < /dev/null &
echo started $name
"
    ;;
  tail)
    # progress bars: split \r updates into lines; keep ASCII only (a Windows console's
    # code page cannot print the block characters and the AWS CLI then fails)
    remote_run "tr '\\r' '\\n' < $REMOTE_DIR/outputs/logs/$1.log | grep -v '^\\s*\$' | tail -n ${2:-30} | LC_ALL=C tr -cd '\\11\\12\\40-\\176'"
    ;;
  jobs)
    remote_run "pgrep -af 'svdt|lerobot' || echo 'no svdt job running'; nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total --format=csv; df -h $REMOTE_DIR | tail -1"
    ;;
  pull)
    if [ "${1:-}" = "--all" ]; then
      remote_run "aws s3 sync $REMOTE_DIR/outputs s3://$BUCKET/outputs --only-show-errors && echo synced"
      aws s3 sync "s3://$BUCKET/outputs" "$ROOT/outputs/aws"
    else
      remote_run "aws s3 sync $REMOTE_DIR/outputs s3://$BUCKET/outputs --only-show-errors --exclude '*.safetensors' --exclude '*.pt' && echo synced"
      aws s3 sync "s3://$BUCKET/outputs" "$ROOT/outputs/aws" --exclude "*.safetensors" --exclude "*.pt"
    fi
    ;;
  stop)
    aws ec2 stop-instances --instance-ids "$IID" --query "StoppingInstances[0].CurrentState.Name" --output text
    ;;
  start)
    aws ec2 start-instances --instance-ids "$IID" --query "StartingInstances[0].CurrentState.Name" --output text
    aws ec2 wait instance-status-ok --instance-ids "$IID" && echo ready
    ;;
  status)
    aws ec2 describe-instances --instance-ids "$IID" \
      --query "Reservations[0].Instances[0].{state:State.Name,type:InstanceType,launched:LaunchTime}" --output table
    ;;
  *)
    sed -n 2,16p "${BASH_SOURCE[0]}"
    exit 1
    ;;
esac
