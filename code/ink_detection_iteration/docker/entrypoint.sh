#!/usr/bin/env bash
# Container entry point: keep data, iterations and runs on the mounted /workspace, finish the setup once (models,
# checks) with the GPU, then run `ink-iter <arguments>` (a shell without arguments).
set -euo pipefail
ROOT=/opt/vesuvius/ink_detection_iteration
export WORKSPACE="${WORKSPACE:-/workspace}"
for d in data iterations runs; do
  mkdir -p "$WORKSPACE/ink_detection_iteration/$d"
  ln -sfn "$WORKSPACE/ink_detection_iteration/$d" "$ROOT/$d"
done
if [[ ! -f "$WORKSPACE/.env" || ! -d "$WORKSPACE/models/ink9um_all1-w256" ]]; then
  bash "$ROOT/scripts/setup.sh"
fi
# shellcheck disable=SC1091
source "$ROOT/scripts/env.sh"
if [[ $# -eq 0 ]]; then
  exec bash
fi
exec ink-iter "$@"
