# source scripts/env_prod.sh — the environment of the production layout (production.py): scripts/env.sh, then the
# production data and runs folders and INK9UM_LAYOUT=prod1. r1's layout (data/, runs/) is left as it is.
_here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
. "$_here/env.sh"
export INK9UM_LAYOUT=prod1
export INK9UM_DATA="${INK9UM_PROD_DATA:-${WORKSPACE:-/workspace}/ink9um_prod/data}"
export INK9UM_RUNS="${INK9UM_PROD_RUNS:-${WORKSPACE:-/workspace}/ink9um_prod/runs}"
mkdir -p "$INK9UM_DATA" "$INK9UM_RUNS"
unset _here
