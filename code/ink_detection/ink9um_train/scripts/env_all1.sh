# source scripts/env_all1.sh — the environment of the all-data refit layout (production_all.py): scripts/env.sh, then
# its data and runs folders and INK9UM_LAYOUT=all1. prod1's (env_prod.sh) and r1's folders are left as they are.
_here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
. "$_here/env.sh"
export INK9UM_LAYOUT=all1
export INK9UM_DATA="${INK9UM_ALL1_DATA:-${WORKSPACE:-/workspace}/ink9um_all1/data}"
export INK9UM_RUNS="${INK9UM_ALL1_RUNS:-${WORKSPACE:-/workspace}/ink9um_all1/runs}"
mkdir -p "$(dirname "$INK9UM_DATA")" "$INK9UM_RUNS"
unset _here
