#!/usr/bin/env bash
# Copy this folder (and ink9um_train, which provides the environment and the fine-tuning recipe) to a GPU machine by
# tar over ssh, into <destination>/ink_detection/.
#
#   bash scripts/deploy.sh <user@host> <ssh port> [ssh key] [destination]      (default destination /workspace/vesuvius)
#
# Only code, configs and docs are sent; environments, data and runs on the remote side are never touched.
set -euo pipefail
TARGET="${1:?user@host}"
PORT="${2:?ssh port}"
KEY="${3:-$HOME/.ssh/vast_ed25519}"
DEST="${4:-/workspace/vesuvius}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
tar czf - -C "$(dirname "$HERE")" \
    --exclude=.venv --exclude=__pycache__ --exclude='*.pyc' --exclude=.pytest_cache --exclude=.ruff_cache \
    --exclude=.setup --exclude='ink9um_train/third_party' --exclude='ink9um_train/data' --exclude='ink9um_train/runs' \
    ink256_pretraining ink9um_train \
  | ssh -i "$KEY" -p "$PORT" -o StrictHostKeyChecking=accept-new -o LogLevel=ERROR "$TARGET" \
      "mkdir -p '$DEST/ink_detection' && tar xzf - --no-same-owner -C '$DEST/ink_detection' && find '$DEST/ink_detection/ink256_pretraining' '$DEST/ink_detection/ink9um_train' -name '*.sh' -exec sed -i 's/\r\$//' {} + && echo deployed to $DEST/ink_detection"
