#!/usr/bin/env bash
# Shared by the scripts in this folder. Reads the stack created from gpu-host.yaml.
#
#   STACK       CloudFormation stack name      (default svdt-gpu)
#   AWS_REGION  region the stack lives in      (default ap-northeast-2)
#   AWS_PROFILE CLI profile                     (default snu-robot-vision, the team SSO profile)
set -euo pipefail

STACK="${STACK:-svdt-gpu}"
export AWS_REGION="${AWS_REGION:-ap-northeast-2}"
export AWS_PROFILE="${AWS_PROFILE:-snu-robot-vision}"
export AWS_PAGER=""
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
REMOTE_DIR=/home/ubuntu/svdt

stack_output() {
  aws cloudformation describe-stacks --stack-name "$STACK" \
    --query "Stacks[0].Outputs[?OutputKey=='$1'].OutputValue" --output text
}

load_stack() {
  IID="$(stack_output InstanceId)"
  BUCKET="$(stack_output BucketName)"
  if [ -z "$IID" ] || [ "$IID" = "None" ] || [ -z "$BUCKET" ] || [ "$BUCKET" = "None" ]; then
    echo "stack $STACK in $AWS_REGION has no InstanceId/BucketName output; deploy gpu-host.yaml first" >&2
    exit 1
  fi
}

# Run one shell script on the instance as the ubuntu user and print its output.
# Usage: remote_run '<shell text>' [timeout-seconds]
remote_run() {
  local tmp id status
  tmp="$(mktemp)"
  SVDT_REMOTE_SCRIPT="$1" python - > "$tmp" <<'EOF'
import base64, json, os
body = base64.b64encode(os.environ["SVDT_REMOTE_SCRIPT"].encode()).decode()
cmd = f"echo {body} | base64 -d > /tmp/svdt_cmd.sh && chmod 644 /tmp/svdt_cmd.sh && sudo -iu ubuntu bash /tmp/svdt_cmd.sh"
print(json.dumps({"commands": [cmd], "executionTimeout": [os.environ.get("SVDT_REMOTE_TIMEOUT", "3600")]}))
EOF
  # Git Bash rewrites /c/... paths; hand the CLI a Windows path when cygpath exists.
  local param="$tmp"
  command -v cygpath >/dev/null && param="$(cygpath -m "$tmp")"
  id="$(aws ssm send-command --instance-ids "$IID" --document-name AWS-RunShellScript \
        --parameters "file://$param" --query Command.CommandId --output text)"
  rm -f "$tmp"
  if [ -z "$id" ] || [ "$id" = "None" ]; then
    echo "could not send the command: is the instance running? (scripts/aws/remote.sh start)" >&2
    return 1
  fi
  while :; do
    status="$(aws ssm get-command-invocation --command-id "$id" --instance-id "$IID" \
              --query Status --output text 2>/dev/null || echo Pending)"
    case "$status" in Pending|InProgress|Delayed) sleep 5 ;; *) break ;; esac
  done
  aws ssm get-command-invocation --command-id "$id" --instance-id "$IID" \
    --query StandardOutputContent --output text
  if [ "$status" != "Success" ]; then
    echo "remote command ended with status $status" >&2
    aws ssm get-command-invocation --command-id "$id" --instance-id "$IID" \
      --query StandardErrorContent --output text >&2
    return 1
  fi
}
