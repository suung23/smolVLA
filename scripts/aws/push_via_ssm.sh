#!/usr/bin/env bash
# Copy this working tree to an EC2 instance through SSM Run Command -- no SSH
# key, no S3 bucket. Tracked and untracked (not ignored) files are sent;
# data/, outputs/, tmp/ and .cache/ stay local (the host downloads its own data).
#
#   scripts/aws/push_via_ssm.sh <instance-id> <remote-dir> [owner] [profile] [region]
#
# The archive travels as base64 chunks appended to a staging file, then is
# checked against its sha256 before being unpacked into <remote-dir>.
set -euo pipefail

IID="$1"
DEST="$2"
OWNER="${3:-}"
PROFILE="${4:-svdt}"
REGION="${5:-ap-northeast-2}"
CHUNK=24000

ROOT="$(git -C "$(dirname "${BASH_SOURCE[0]}")" rev-parse --show-toplevel)"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
cd "$ROOT"

git ls-files -z --cached --others --exclude-standard \
  | grep -zvE '^(data|outputs|tmp|\.cache)/|\.egg-info/|__pycache__/' \
  | tar --null -T - -czf "$TMP/src.tgz"
SHA="$(sha256sum "$TMP/src.tgz" | cut -d' ' -f1)"
base64 -w0 "$TMP/src.tgz" | fold -w "$CHUNK" > "$TMP/chunks"
echo "archive $(stat -c %s "$TMP/src.tgz") bytes, $(wc -l < "$TMP/chunks") chunks, sha256 $SHA"

run() {  # run one shell command on the instance and wait for it
  python3 - "$1" > "$TMP/params.json" <<'EOF'
import json, sys
print(json.dumps({"commands": [sys.argv[1]]}))
EOF
  local id
  id="$(aws ssm send-command --profile "$PROFILE" --region "$REGION" \
        --instance-ids "$IID" --document-name AWS-RunShellScript \
        --parameters "file://$TMP/params.json" \
        --query Command.CommandId --output text)"
  if ! aws ssm wait command-executed --profile "$PROFILE" --region "$REGION" \
        --command-id "$id" --instance-id "$IID"; then
    aws ssm get-command-invocation --profile "$PROFILE" --region "$REGION" \
      --command-id "$id" --instance-id "$IID" --output json
    return 1
  fi
  aws ssm get-command-invocation --profile "$PROFILE" --region "$REGION" \
    --command-id "$id" --instance-id "$IID" \
    --query StandardOutputContent --output text
}

STAGE=/tmp/svdt_push
run "rm -rf $STAGE && mkdir -p $STAGE" >/dev/null
i=0
while IFS= read -r part; do
  i=$((i + 1))
  run "printf %s '$part' >> $STAGE/src.b64" >/dev/null
  printf '\rsent %d chunks' "$i"
done < "$TMP/chunks"
echo
chown_cmd=""
[ -n "$OWNER" ] && chown_cmd=" && chown -R $OWNER '$DEST'"
run "base64 -d $STAGE/src.b64 > $STAGE/src.tgz && echo '$SHA  $STAGE/src.tgz' | sha256sum -c - && mkdir -p '$DEST' && tar -xzf $STAGE/src.tgz -C '$DEST'$chown_cmd && rm -rf $STAGE && echo unpacked into '$DEST'"
