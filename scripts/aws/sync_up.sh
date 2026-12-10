#!/usr/bin/env bash
# Send the code (and, with --data, the downloaded v1 datasets) to the GPU host.
#
#   scripts/aws/sync_up.sh            # code only (about 10 MB)
#   scripts/aws/sync_up.sh --data     # code + data/robotvision-vla (about 5.7 GB, first time only)
#
# Everything goes PC -> the stack's private S3 bucket -> instance. The datasets
# are private on the Hugging Face Hub; sending the local copy means no Hub token
# has to be placed on the server.
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
load_stack

cd "$ROOT"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
tar --exclude=./data --exclude=./outputs --exclude=./tmp --exclude=./.cache --exclude=./.git \
    --exclude=./.venv --exclude='*.egg-info' --exclude=__pycache__ --exclude=.pytest_cache \
    -czf "$TMP/src.tgz" .
aws s3 cp "$TMP/src.tgz" "s3://$BUCKET/code/src.tgz"
# corruption manifests are small evaluation inputs that live under outputs/
aws s3 sync outputs "s3://$BUCKET/manifests" --exclude "*" --include "corruption_manifest__*.json"

PULL_DATA=""
if [ "${1:-}" = "--data" ]; then
  aws s3 sync data/robotvision-vla "s3://$BUCKET/data/robotvision-vla"
  PULL_DATA="aws s3 sync s3://$BUCKET/data/robotvision-vla $REMOTE_DIR/data/robotvision-vla --only-show-errors"
fi

remote_run "
set -euo pipefail
mkdir -p $REMOTE_DIR/outputs && cd $REMOTE_DIR
aws s3 cp s3://$BUCKET/code/src.tgz /tmp/src.tgz --only-show-errors
tar -xzf /tmp/src.tgz -C $REMOTE_DIR
aws s3 sync s3://$BUCKET/manifests $REMOTE_DIR/outputs --only-show-errors
$PULL_DATA
echo code unpacked into $REMOTE_DIR
du -sh $REMOTE_DIR/data 2>/dev/null || true
"
