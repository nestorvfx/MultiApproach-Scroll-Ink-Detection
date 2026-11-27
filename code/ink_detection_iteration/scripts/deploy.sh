#!/usr/bin/env bash
# Copy the code from this machine to a remote GPU machine by tar over ssh: ink_detection_iteration and
# ink_detection/ink_train (whose uv.lock pins the pipeline's environment), into <destination>/ with the same layout.
#
#   bash scripts/deploy.sh <user@host> <ssh port> [ssh key] [destination]      (default destination /workspace/vesuvius)
#
# Only code, configs and docs are sent. Data, iterations, runs, models and environments on the remote side are never
# overwritten or deleted.
set -euo pipefail
TARGET="${1:?user@host}"
PORT="${2:?ssh port}"
KEY="${3:-$HOME/.ssh/vast_ed25519}"
DEST="${4:-/workspace/vesuvius}"

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PARENT="$(dirname "$HERE")"
[[ -d "$PARENT/ink_detection/ink_train" ]] || { echo "expected $PARENT/ink_detection/ink_train" >&2; exit 1; }
tar czf - -C "$PARENT" \
    --exclude=.venv --exclude='.venv-*' --exclude=__pycache__ --exclude='*.pyc' --exclude=.pytest_cache \
    --exclude=.ruff_cache --exclude=.setup \
    --exclude='ink_detection_iteration/data' --exclude='ink_detection_iteration/iterations' \
    --exclude='ink_detection_iteration/runs' \
    --exclude='ink_detection_iteration/docs/official_sources/*.pdf' \
    ink_detection/ink_train ink_detection_iteration \
  | ssh -i "$KEY" -p "$PORT" -o StrictHostKeyChecking=accept-new "$TARGET" \
      "mkdir -p '$DEST' && tar xzf - --no-same-owner -C '$DEST' && find '$DEST/ink_detection_iteration' '$DEST/ink_detection/ink_train' -name '*.sh' -exec sed -i 's/\r\$//' {} + && echo deployed to $DEST"
