# source scripts/env.sh — the environment file written by setup.sh, then the virtual environment.
_here="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
set -a; [ -f "${WORKSPACE:-/workspace}/.env" ] && . "${WORKSPACE:-/workspace}/.env"; set +a
. "$_here/.venv/bin/activate"
unset _here
