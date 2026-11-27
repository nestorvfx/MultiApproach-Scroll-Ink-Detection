# A Windows machine (Git Bash) in place of scripts/env.sh: source it in every new shell, then run
#   "$INK_PY" -m ink_iter.cli <command> ...
# One conda environment runs both the pipeline and the official inference / fine-tune code (villa/ on PYTHONPATH):
# the environment of scripts/env_windows_conda.yml (torch 2.8 + CUDA 12.8; tensorstore 0.1.85 added for the renders).
ROOT_WIN="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -W)"
export INK_PY="${INK_PY:-$(command -v python)}"   # the conda environment's python.exe
export INK_OFFICIAL_PYTHON="$(cygpath -w "$INK_PY")"
export INK_MODELS="$ROOT_WIN/data/models"            # A, B, C, each checked against its folder's SHA256SUMS
export PYTHONPATH="$ROOT_WIN/src;$ROOT_WIN/villa/vesuvius/src"
export PYTHONUTF8=1
export INK_FINETUNE_WORKERS=2                         # fine-tune data loading: 16 worker processes exhaust a 16 GB machine
