# Source me:  source scripts/env.sh
# Loads $WORKSPACE/.env (paths, budgets, HF token) and activates the pipeline's environment (.venv).
_ink_iter_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [ -f "${WORKSPACE:-/workspace}/.env" ]; then
  set -a
  . "${WORKSPACE:-/workspace}/.env"
  set +a
fi
unset UV_NO_CACHE
export UV_CACHE_DIR="${WORKSPACE:-/workspace}/.uv_cache"
# numpy asks for transparent huge pages for large arrays; on a host with fragmented memory every such allocation stalls
# in kernel compaction (measured: 80 % of a process's time in the kernel). Off, allocations are ordinary pages.
export NUMPY_MADVISE_HUGEPAGE=0
export PATH="$HOME/.local/bin:$PATH"              # uv and s5cmd (scripts/setup.sh step 1-2)
. "$_ink_iter_root/.venv/bin/activate"
unset _ink_iter_root
