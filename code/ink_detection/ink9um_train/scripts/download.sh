#!/usr/bin/env bash
# Download and build every training and validation input (resumable):   bash scripts/download.sh [--parts ...]
# Parts, in order: official-labels, official-volumes, extra, fragments (default: all). See src/ink9um_train/data.py.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
. "$HERE/scripts/env.sh"
exec ink9um data "$@"
