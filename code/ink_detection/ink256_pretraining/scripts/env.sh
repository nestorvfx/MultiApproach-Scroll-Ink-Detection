# source scripts/env.sh — the environment file written by setup.sh, then ink9um_train's virtual environment.
_here="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
set -a; [ -f "${WORKSPACE:-/workspace}/.env" ] && . "${WORKSPACE:-/workspace}/.env"; set +a
. "$_here/../ink9um_train/.venv/bin/activate"
unset _here
