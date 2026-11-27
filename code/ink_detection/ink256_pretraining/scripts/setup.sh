#!/usr/bin/env bash
# Prepare a Linux x86_64 GPU machine for pretraining data extraction and pretraining. Safe to re-run.
#
#   bash scripts/setup.sh [--cpus N] [--ram-gb N]        (HF_TOKEN optional: only the prepared data, INK9UM_DATA_REPO, needs it)
#
# 1. ink9um_train's setup (when its .venv is missing): uv, s5cmd, ScrollPrize/villa at the pinned commit, Python 3.14
#    with villa's locked versions (torch for the machine's driver), $WORKSPACE/.env with budgets and thread settings.
# 2. this package, editable, into that environment.
# 3. PT_DATA / PT_WORK / PT_RUNS / PT_LOGS in $WORKSPACE/.env.
# 4. checks: `ink256pt selftest` (GPU) and the unit tests.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
INK9UM="$(cd "$ROOT/../ink9um_train" && pwd)"
WORKSPACE="${WORKSPACE:-/workspace}"
mkdir -p "$WORKSPACE/logs"
LOG="$WORKSPACE/logs/ink256pt_setup_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "$LOG") 2>&1
log() { printf '[setup %s] %s\n' "$(date +%H:%M:%S)" "$*"; }
export PATH="$HOME/.local/bin:/usr/local/bin:$PATH"
if [[ ! -x "$INK9UM/.venv/bin/python" ]]; then
  log "ink9um_train environment"
  bash "$INK9UM/scripts/setup.sh" "$@"
fi
PY="$INK9UM/.venv/bin/python"
export UV_CACHE_DIR="$WORKSPACE/.uv_cache" UV_LINK_MODE=copy
uv pip install --python "$PY" --no-deps -e "$ROOT"
for m in numpy scipy numcodecs tifffile PIL torch vesuvius.ink_detection.models.model; do
  "$PY" -c "import $m" || { log "ERROR: $m not importable in $PY"; exit 1; }
done
ENV_FILE="$WORKSPACE/.env"
touch "$ENV_FILE"; chmod 600 "$ENV_FILE"
set_env() { if grep -q "^$1=" "$ENV_FILE"; then sed -i "s|^$1=.*|$1=$2|" "$ENV_FILE"; else printf '%s=%s\n' "$1" "$2" >> "$ENV_FILE"; fi; }
set_env PT_DATA "${PT_DATA:-$WORKSPACE/pt_data}"
set_env PT_WORK "${PT_WORK:-$WORKSPACE/pt_work}"
set_env PT_RUNS "${PT_RUNS:-$WORKSPACE/pt_runs}"
set_env PT_LOGS "$WORKSPACE/logs"
set -a; . "$ENV_FILE"; set +a
mkdir -p "$PT_DATA" "$PT_WORK" "$PT_RUNS"
log "selftest"
"$INK9UM/.venv/bin/ink256pt" selftest
log "unit tests"
(cd "$ROOT" && "$PY" -m pytest -q tests)
log "done. Activate with:  source $ROOT/scripts/env.sh"
