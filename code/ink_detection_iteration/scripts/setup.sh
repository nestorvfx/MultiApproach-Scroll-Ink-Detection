#!/usr/bin/env bash
# One command that prepares a Linux x86_64 machine with an NVIDIA GPU for this pipeline. Safe to re-run.
#
#   HF_TOKEN=<read token> bash scripts/setup.sh [--cpus N] [--ram-gb N] [--no-gpu] [--no-models]
#
#   HF_TOKEN        optional: read access to the dataset `ink-iter download` reads (INK_SHEETS_REPO); the models come
#                   from the public release; stored in $WORKSPACE/.env
#   --cpus/--ram-gb the machine's CPU / RAM budget (default: the container's CPU quota and memory limit)
#   --no-gpu        no GPU during setup (a Docker image build): skips the driver check and step 7
#   --no-models     skips step 5 (the Docker image fetches them when it first starts, docker/entrypoint.sh)
#
# Steps
#   1. system tools (apt, when available): curl, ca-certificates, git, pigz, jq; s5cmd (the scan's chunks in parallel
#      batches; ct.py falls back to HTTPS threads without it)
#   2. uv 0.12.10 if missing
#   3. .venv — the pipeline's environment: Python 3.13 with the pinned versions of ../ink_detection/ink_train's
#      uv.lock (torch 2.10.0, CUDA 12.8 wheels; numpy, scipy, zarr, tifffile, pillow, pyyaml, huggingface-hub), and this
#      package (editable)
#   4. $WORKSPACE/.env (mode 600): paths, CPU / RAM budget, thread settings, HF_TOKEN
#   5. models into $INK_MODELS: A (config/iteration.yaml `ink9um`), B, C, D and D1 (config `references`), each from its
#      folder of the public release (models/<label>_<folder>/), the checkpoint checked against the folder's SHA256SUMS
#   6. .venv-official — the repository's copy of ScrollPrize/villa's vesuvius package (villa/, VENDORED.md: commit
#      542c6dea, MIT), Python 3.14 and the versions of its uv.lock, for running and fine-tuning the 9 um model with the
#      official trainer and inference code. With an NVIDIA driver
#      older than 580 (no CUDA 13), torch and torchvision are the lock's versions built for CUDA 12 instead (12.9 for
#      an RTX 50-series GPU, compute capability 12: the 12.6 builds hold no kernels for it and fail at the first GPU
#      operation with "no kernel image is available"; 12.6 otherwise), and the CUDA-13-only packages (cucim, cupy:
#      unused by flat inference) are left out
#   7. checks: `ink-iter doctor` (the GPU; A, B, C and D load and predict a synthetic surface)
# The NVIDIA driver is never installed or changed.
set -euo pipefail

UV_VERSION=0.12.10
S5CMD_VERSION=2.3.0
PYTHON_VERSION=3.13
MODEL_REPO=nestorvfx/Five-Ink-Detection-Models-plus-Extras   # the release: models/<label>_<folder>/<checkpoint>
TORCH_INDEX=https://download.pytorch.org/whl                  # + /cu126 or /cu129 for a driver without CUDA 13

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
INK_TRAIN="${INK_TRAIN_ROOT:-$ROOT/../ink_detection/ink_train}"
[[ -f "$INK_TRAIN/uv.lock" ]] || { echo "ink_train not found at $INK_TRAIN (set INK_TRAIN_ROOT)" >&2; exit 1; }
INK_TRAIN="$(cd "$INK_TRAIN" && pwd)"
WORKSPACE="${WORKSPACE:-/workspace}"
CPUS=""; RAM_GB=""; GPU=1; MODELS=1
while [[ $# -gt 0 ]]; do
  case "$1" in
    --cpus) CPUS="$2"; shift 2 ;;
    --ram-gb) RAM_GB="$2"; shift 2 ;;
    --no-gpu) GPU=0; shift ;;
    --no-models) MODELS=0; shift ;;
    -h|--help) sed -n '2,28p' "$0"; exit 0 ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac
done

LOGS="$WORKSPACE/logs"
mkdir -p "$LOGS"
LOG="$LOGS/setup_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "$LOG") 2>&1
log() { printf '[setup %s] %s\n' "$(date +%H:%M:%S)" "$*"; }
die() { log "ERROR: $*"; exit 1; }
SUDO=""; [[ $(id -u) -ne 0 ]] && command -v sudo >/dev/null 2>&1 && SUDO="sudo"
export PATH="$HOME/.local/bin:/usr/local/bin:$PATH"

# 1. system tools --------------------------------------------------------------------------------------------------
if command -v apt-get >/dev/null 2>&1; then
  missing=(); for t in curl git pigz jq; do command -v "$t" >/dev/null 2>&1 || missing+=("$t"); done
  if (( ${#missing[@]} )); then
    log "apt: ${missing[*]}"
    $SUDO apt-get update -qq && DEBIAN_FRONTEND=noninteractive $SUDO apt-get install -y -qq --no-install-recommends \
      ca-certificates curl git pigz jq >/dev/null || log "apt-get failed (continuing)"
  fi
fi
for t in curl git tar; do command -v "$t" >/dev/null 2>&1 || die "$t is missing"; done
if ! command -v s5cmd >/dev/null 2>&1; then
  log "s5cmd $S5CMD_VERSION"
  mkdir -p "$HOME/.local/bin"
  curl -fsSL "https://github.com/peak/s5cmd/releases/download/v$S5CMD_VERSION/s5cmd_${S5CMD_VERSION}_Linux-64bit.tar.gz" \
    | tar xz -C "$HOME/.local/bin" s5cmd || log "s5cmd not installed (the scan's chunks come by HTTPS instead)"
fi

# 2. uv ------------------------------------------------------------------------------------------------------------
if ! command -v uv >/dev/null 2>&1; then
  log "installing uv $UV_VERSION"
  curl -LsSf "https://astral.sh/uv/$UV_VERSION/install.sh" | env UV_INSTALL_DIR="$HOME/.local/bin" sh
fi
unset UV_NO_CACHE
export UV_CACHE_DIR="$WORKSPACE/.uv_cache" UV_HTTP_TIMEOUT=300 UV_LINK_MODE=copy UV_PYTHON_PREFERENCE=only-managed
log "$(uv --version)"

if (( GPU )); then
  command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L >/dev/null 2>&1 || die "no NVIDIA GPU visible (use --no-gpu for an image build)"
  log "GPU: $(nvidia-smi --query-gpu=name,memory.total,driver_version,compute_cap --format=csv,noheader | head -1)"
fi

# 3. the ink model's environment -----------------------------------------------------------------------------------
REQ="$ROOT/.setup/requirements-ink.txt"
mkdir -p "$ROOT/.setup"
log "exact versions from $INK_TRAIN/uv.lock"
(cd "$INK_TRAIN" && uv export --frozen --no-dev --no-hashes --no-emit-project --format requirements-txt -o "$REQ" >/dev/null)
[[ -x "$ROOT/.venv/bin/python" ]] || uv venv --no-project --python "$PYTHON_VERSION" "$ROOT/.venv"
uv pip install --python "$ROOT/.venv/bin/python" -r "$REQ"
uv pip install --python "$ROOT/.venv/bin/python" --no-deps -e "$ROOT"
PY="$ROOT/.venv/bin/python"
log "$("$PY" -c 'import sys, torch; print("python", sys.version.split()[0], "| torch", torch.__version__, "| cuda", torch.version.cuda)')"

# 4. environment file ----------------------------------------------------------------------------------------------
detect_cpus() {
  local q p
  if [[ -r /sys/fs/cgroup/cpu.max ]]; then read -r q p < /sys/fs/cgroup/cpu.max
  elif [[ -r /sys/fs/cgroup/cpu/cpu.cfs_quota_us ]]; then q=$(cat /sys/fs/cgroup/cpu/cpu.cfs_quota_us); p=$(cat /sys/fs/cgroup/cpu/cpu.cfs_period_us)
  fi
  if [[ -n "${q:-}" && "$q" != "max" && "$q" -gt 0 ]]; then echo $(( q / p )); else nproc; fi
}
detect_ram_gb() {
  local m=""
  [[ -r /sys/fs/cgroup/memory.max ]] && m=$(cat /sys/fs/cgroup/memory.max)
  [[ -z "$m" && -r /sys/fs/cgroup/memory/memory.limit_in_bytes ]] && m=$(cat /sys/fs/cgroup/memory/memory.limit_in_bytes)
  local total=$(( $(awk '/MemTotal/ {print $2}' /proc/meminfo) / 1024 / 1024 ))
  if [[ -n "$m" && "$m" != "max" && "$m" -lt $(( total * 1024 * 1024 * 1024 )) ]]; then echo $(( m / 1024 / 1024 / 1024 )); else echo "$total"; fi
}
CPUS="${CPUS:-$(detect_cpus)}"
RAM_GB="${RAM_GB:-$(detect_ram_gb)}"
ENV_FILE="$WORKSPACE/.env"
touch "$ENV_FILE"; chmod 600 "$ENV_FILE"
set_env() { if grep -q "^$1=" "$ENV_FILE"; then sed -i "s|^$1=.*|$1=$2|" "$ENV_FILE"; else printf '%s=%s\n' "$1" "$2" >> "$ENV_FILE"; fi; }
set_env INK_ITER_ROOT "$ROOT"
set_env INK_TRAIN_ROOT "$INK_TRAIN"
set_env INK_MODELS "${INK_MODELS:-$WORKSPACE/models}"
set_env INK_RUNS "$ROOT/runs"
set_env INK_LOGS "$LOGS"
set_env INK_CPU_BUDGET "$CPUS"
set_env INK_RAM_BUDGET_GB "$RAM_GB"
set_env HF_HOME "${HF_HOME:-$WORKSPACE/.hf_home}"
set_env HF_XET_HIGH_PERFORMANCE 1
set_env PYTORCH_CUDA_ALLOC_CONF expandable_segments:True
set_env TORCHINDUCTOR_CACHE_DIR "$WORKSPACE/.inductor_cache"
set_env OMP_NUM_THREADS 1
set_env OPENBLAS_NUM_THREADS 1
set_env MKL_NUM_THREADS 1
[[ -n "${HF_TOKEN:-}" ]] && set_env HF_TOKEN "$HF_TOKEN"
[[ -n "${HF_WRITE_TOKEN:-}" ]] && set_env HF_WRITE_TOKEN "$HF_WRITE_TOKEN"
set -a; . "$ENV_FILE"; set +a
log "budget: $INK_CPU_BUDGET CPUs, $INK_RAM_BUDGET_GB GB RAM; environment file $ENV_FILE"
mkdir -p "$INK_MODELS" "$INK_RUNS"

# 5. models --------------------------------------------------------------------------------------------------------
if (( MODELS )); then
  # A, then the reference models B, C, D and D1: "<folder> <checkpoint> <label>", one per line; the release keeps
  # each in models/<label>_<folder>/
  while read -r M9 C9 L9; do
    if [[ ! -f "$INK_MODELS/$M9/$C9" || ! -f "$INK_MODELS/$M9/SHA256SUMS" ]]; then
      R9="models/${L9}_$M9"
      log "9 um model: $MODEL_REPO $R9/$C9"
      "$ROOT/.venv/bin/hf" download "$MODEL_REPO" "$R9/$C9" "$R9/MODEL_CARD.md" "$R9/LICENSE" "$R9/SHA256SUMS" \
        --local-dir "$INK_MODELS/.release" >/dev/null
      mkdir -p "$INK_MODELS/$M9"
      cp "$INK_MODELS/.release/$R9/"{"$C9",MODEL_CARD.md,LICENSE,SHA256SUMS} "$INK_MODELS/$M9/"
    fi
    (cd "$INK_MODELS/$M9" && grep "  $C9\$" SHA256SUMS | sha256sum -c --quiet -) || die "$M9/$C9 does not match its SHA256SUMS"
    log "9 um model: $INK_MODELS/$M9/$C9 (sha256 checked)"
  done < <("$PY" -c "
from ink_iter import config
c = config.section('ink9um')
print(c['model'], c['checkpoint'], c.get('label', 'A'))
for r in config.section('references')['models']:
    if r.get('model'):                                 # E (combine) has no model of its own
        print(r['model'], r['checkpoint'], r.get('label', r['id']))")
fi

# 6. the official code's environment, for the 9 um models -----------------------------------------------------------
{
  VILLA="$ROOT/villa"
  [[ -f "$VILLA/vesuvius/pyproject.toml" ]] || { echo "the copy of ScrollPrize/villa is missing: $VILLA" >&2; exit 1; }
  log "villa: $(grep -m1 -E '^Commit:' "$VILLA/VENDORED.md" || echo 'see VENDORED.md')"
  OREQ="$ROOT/.setup/requirements-official.txt"
  # the lock's versions for the package and its `models` extra, without the monorepo's local packages (the C++
  # volume-cartographer bindings, nnunetv2, batchgeneratorsv2): flat ink inference does not import them
  (cd "$VILLA/vesuvius" && uv export --frozen --no-dev --no-hashes --extra models --no-emit-project \
     --format requirements-txt -o "$OREQ.all" >/dev/null)
  DROP='^\s*(-e\s|\.{1,2}/|file:)|volume-cartographer|nnunetv2|batchgeneratorsv2'
  CU12=0
  if (( GPU )); then
    DRIVER="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1)"
    if (( ${DRIVER%%.*} < 580 )); then
      CU12=1; CU12_TAG=cu126
      CAP="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | sort -n | tail -1)"
      if (( ${CAP%%.*} >= 12 )); then CU12_TAG=cu129; fi
      DROP="$DROP|^(torch|torchvision|triton|nvidia-[a-z0-9-]+|cucim-cu13|cupy-cuda13x)=="
    fi
  fi
  grep -vE "$DROP" "$OREQ.all" > "$OREQ"
  [[ -x "$ROOT/.venv-official/bin/python" ]] || uv venv --no-project --python 3.14 "$ROOT/.venv-official"
  uv pip install --python "$ROOT/.venv-official/bin/python" --index-strategy unsafe-best-match -r "$OREQ"
  if (( CU12 )); then
    TORCH_V="$(grep -E '^torch==' "$OREQ.all" | head -1 | sed -E 's/^torch==([^ ;]+).*/\1/')"
    TV_V="$(grep -E '^torchvision==' "$OREQ.all" | head -1 | sed -E 's/^torchvision==([^ ;]+).*/\1/')"
    log "driver $DRIVER < 580, compute capability $CAP: torch $TORCH_V and torchvision $TV_V built for ${CU12_TAG}"
    uv pip install --python "$ROOT/.venv-official/bin/python" --index-url "$TORCH_INDEX/$CU12_TAG" \
      "torch==${TORCH_V}+${CU12_TAG}" "torchvision==${TV_V}+${CU12_TAG}"
  fi
  uv pip install --python "$ROOT/.venv-official/bin/python" --no-deps -e "$VILLA/vesuvius"
  "$ROOT/.venv-official/bin/python" -c "import vesuvius.ink_detection.inference.infer, torch; print('official inference imports; torch', torch.__version__, 'cuda', torch.version.cuda)"
  if (( GPU )); then
    "$ROOT/.venv-official/bin/python" -c "import torch; assert torch.cuda.is_available(), 'the official environment does not see the GPU (driver too old for its torch build?)'
x = torch.zeros(8, device='cuda') + 1; assert float(x.sum()) == 8.0   # a kernel really runs (a build without this GPU's architecture fails here)
print('official environment on the GPU:', torch.cuda.get_device_name(0), torch.cuda.get_arch_list())"
  fi
}

# 7. checks --------------------------------------------------------------------------------------------------------
if (( GPU && MODELS )); then
  log "ink-iter doctor"
  "$ROOT/.venv/bin/ink-iter" doctor
fi
log "done. Activate with:  source $ROOT/scripts/env.sh"
