#!/usr/bin/env bash
# One command that prepares a Linux x86_64 machine with an NVIDIA GPU for training the 9 um ink model. Safe to re-run.
#
#   HF_TOKEN=<read token> bash scripts/setup.sh [--cpus N] [--ram-gb N]
#
#   HF_TOKEN        read access to the prepared data (INK9UM_DATA_REPO); stored in
#                   $WORKSPACE/.env (an existing one there is kept)
#   --cpus/--ram-gb the machine's CPU / RAM budget (default: the container's CPU quota and memory limit)
#
# Steps
#   1. system tools (apt, when available): curl, ca-certificates, git, jq
#   2. uv 0.12.10 if missing; s5cmd 2.3.0 (checksum-verified: parallel whole-object S3 downloads)
#   3. ScrollPrize/villa at the pinned commit (its vesuvius/ folder) in third_party/villa
#   4. .venv — Python 3.14 with the versions of villa's uv.lock (the vesuvius package and its `models` extra), the
#      vesuvius package and this one (editable). With an NVIDIA driver older than 580 (no CUDA 13), torch and
#      torchvision are the lock's versions built for CUDA 12.6 instead (drivers >= 560), and the CUDA-13-only packages
#      (cucim, cupy: native-3D label dilation, unused by the flat recipe) are left out.
#   5. $WORKSPACE/.env (mode 600): paths, CPU / RAM budget, thread and numpy huge-page settings, HF_TOKEN
#   6. the official ink_9um checkpoints (public, pinned revision) — the baseline `ink9um evaluate --official` scores
#   7. checks: `ink9um doctor` and the unit tests
# The NVIDIA driver is never installed or changed.
set -euo pipefail

UV_VERSION=0.12.10
S5CMD_VERSION=2.3.0
PYTHON_VERSION=3.14
VILLA_URL=https://github.com/ScrollPrize/villa.git
VILLA_COMMIT=542c6deac11a14986c471fdea97525aa030ef075
INK9UM_REPO=scrollprize/ink_9um
INK9UM_REVISION=7109667e2607db1b90c37c8b09cb876ea7fe7bb1
INK9UM_FILES=(hybrid_3d2d-seed42/step-075000.pth hybrid_3d2d-seed43/step-075000.pth README.md)
TORCH_CU12_INDEX=https://download.pytorch.org/whl/cu126

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WORKSPACE="${WORKSPACE:-/workspace}"
CPUS=""; RAM_GB=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --cpus) CPUS="$2"; shift 2 ;;
    --ram-gb) RAM_GB="$2"; shift 2 ;;
    -h|--help) sed -n '2,24p' "$0"; exit 0 ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac
done

LOGS="$WORKSPACE/logs"
mkdir -p "$LOGS"
LOG="$LOGS/ink9um_setup_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "$LOG") 2>&1
log() { printf '[setup %s] %s\n' "$(date +%H:%M:%S)" "$*"; }
die() { log "ERROR: $*"; exit 1; }
SUDO=""; BIN_DIR=/usr/local/bin
if [[ $(id -u) -ne 0 ]]; then
  if command -v sudo >/dev/null 2>&1; then SUDO="sudo"; else BIN_DIR="$HOME/.local/bin"; fi
fi
mkdir -p "$BIN_DIR" 2>/dev/null || $SUDO mkdir -p "$BIN_DIR"
export PATH="$HOME/.local/bin:/usr/local/bin:$BIN_DIR:$PATH"

# 1. system tools --------------------------------------------------------------------------------------------------
if command -v apt-get >/dev/null 2>&1; then
  missing=(); for t in curl git jq; do command -v "$t" >/dev/null 2>&1 || missing+=("$t"); done
  if (( ${#missing[@]} )); then
    log "apt: ${missing[*]}"
    $SUDO apt-get update -qq && DEBIAN_FRONTEND=noninteractive $SUDO apt-get install -y -qq --no-install-recommends \
      ca-certificates curl git jq >/dev/null || log "apt-get failed (continuing)"
  fi
fi
for t in curl git tar sha256sum; do command -v "$t" >/dev/null 2>&1 || die "$t is missing"; done

# 2. uv and s5cmd --------------------------------------------------------------------------------------------------
if ! command -v uv >/dev/null 2>&1; then
  log "installing uv $UV_VERSION"
  curl -LsSf "https://astral.sh/uv/$UV_VERSION/install.sh" | env UV_INSTALL_DIR="$HOME/.local/bin" sh
fi
if ! command -v s5cmd >/dev/null 2>&1 || [[ "$(s5cmd version 2>/dev/null)" != *"$S5CMD_VERSION"* ]]; then
  log "installing s5cmd $S5CMD_VERSION"
  tmp="$(mktemp -d)"
  base="https://github.com/peak/s5cmd/releases/download/v$S5CMD_VERSION"
  tgz="s5cmd_${S5CMD_VERSION}_Linux-64bit.tar.gz"
  curl -fsSL -o "$tmp/$tgz" "$base/$tgz"
  curl -fsSL -o "$tmp/checksums.txt" "$base/s5cmd_checksums.txt"
  (cd "$tmp" && grep " $tgz\$" checksums.txt | sha256sum -c --quiet -) || die "s5cmd checksum mismatch"
  tar xzf "$tmp/$tgz" -C "$tmp" s5cmd
  $SUDO install -m 755 "$tmp/s5cmd" "$BIN_DIR/s5cmd"
  rm -rf "$tmp"
fi
log "s5cmd $(s5cmd version)"
unset UV_NO_CACHE
export UV_CACHE_DIR="$WORKSPACE/.uv_cache" UV_HTTP_TIMEOUT=300 UV_LINK_MODE=copy UV_PYTHON_PREFERENCE=only-managed
log "$(uv --version)"
command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L >/dev/null 2>&1 || die "no NVIDIA GPU visible"
DRIVER="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1)"
log "GPU: $(nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv,noheader | head -1), driver $DRIVER"

# 3. villa ---------------------------------------------------------------------------------------------------------
VILLA="$ROOT/third_party/villa"
if [[ ! -d "$VILLA/.git" ]]; then
  log "ScrollPrize/villa (partial clone, vesuvius/ only)"
  git clone --quiet --filter=blob:none --no-checkout "$VILLA_URL" "$VILLA"
fi
git -C "$VILLA" sparse-checkout set --cone vesuvius
git -C "$VILLA" -c advice.detachedHead=false checkout --quiet "$VILLA_COMMIT" \
  || { git -C "$VILLA" fetch --quiet origin "$VILLA_COMMIT" && git -C "$VILLA" -c advice.detachedHead=false checkout --quiet "$VILLA_COMMIT"; }
log "villa at $(git -C "$VILLA" rev-parse --short HEAD)"

# 4. the environment -----------------------------------------------------------------------------------------------
mkdir -p "$ROOT/.setup"
REQ="$ROOT/.setup/requirements.txt"
(cd "$VILLA/vesuvius" && uv export --frozen --no-dev --no-hashes --extra models --no-emit-project \
   --format requirements-txt -o "$REQ.all" >/dev/null)
# the monorepo's local packages (C++ volume-cartographer bindings, nnunetv2, batchgeneratorsv2) are not used here
DROP='^\s*(-e\s|\.{1,2}/|file:)|volume-cartographer|nnunetv2|batchgeneratorsv2'
CU12=0
if (( ${DRIVER%%.*} < 580 )); then
  CU12=1
  DROP="$DROP|^(torch|torchvision|triton|nvidia-[a-z0-9-]+|cucim-cu13|cupy-cuda13x)=="
fi
grep -vE "$DROP" "$REQ.all" > "$REQ"
PY="$ROOT/.venv/bin/python"
[[ -x "$PY" ]] || uv venv --no-project --python "$PYTHON_VERSION" "$ROOT/.venv"
uv pip install --python "$PY" --index-strategy unsafe-best-match -r "$REQ"
if (( CU12 )); then
  TORCH_V="$(grep -E '^torch==' "$REQ.all" | head -1 | sed -E 's/^torch==([^ ;]+).*/\1/')"
  TV_V="$(grep -E '^torchvision==' "$REQ.all" | head -1 | sed -E 's/^torchvision==([^ ;]+).*/\1/')"
  log "driver $DRIVER < 580: torch $TORCH_V and torchvision $TV_V built for CUDA 12.6"
  uv pip install --python "$PY" --index-url "$TORCH_CU12_INDEX" "torch==${TORCH_V}+cu126" "torchvision==${TV_V}+cu126"
fi
uv pip install --python "$PY" --no-deps -e "$VILLA/vesuvius" -e "$ROOT"
uv pip install --python "$PY" pytest >/dev/null
log "$("$PY" -c 'import sys, torch; print("python", sys.version.split()[0], "| torch", torch.__version__, "| cuda", torch.version.cuda, "| gpu", torch.cuda.is_available())')"

# 5. environment file ----------------------------------------------------------------------------------------------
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
set_env INK9UM_ROOT "$ROOT"
set_env INK9UM_VILLA "$VILLA"
set_env INK9UM_DATA "${INK9UM_DATA:-$WORKSPACE/ink9um/data}"
set_env INK9UM_RUNS "${INK9UM_RUNS:-$WORKSPACE/ink9um/runs}"
set_env INK9UM_MODELS "${INK9UM_MODELS:-$WORKSPACE/ink9um/models}"
set_env INK9UM_LOGS "$LOGS"
set_env INK9UM_CPU_BUDGET "$CPUS"
set_env INK9UM_RAM_BUDGET_GB "$RAM_GB"
set_env HF_HOME "${HF_HOME:-$WORKSPACE/.hf_home}"
set_env HF_XET_HIGH_PERFORMANCE 1
set_env PYTORCH_CUDA_ALLOC_CONF expandable_segments:True
# numpy asks for transparent huge pages on every large array; on a host with fragmented memory each such page fault
# stalls in direct compaction (measured: 109 s of system time to fill one 280 MB label plane)
set_env NUMPY_MADVISE_HUGEPAGE 0
set_env OMP_NUM_THREADS 1
set_env OPENBLAS_NUM_THREADS 1
set_env MKL_NUM_THREADS 1
[[ -n "${HF_TOKEN:-}" ]] && set_env HF_TOKEN "$HF_TOKEN"
set -a; . "$ENV_FILE"; set +a
log "budget: $INK9UM_CPU_BUDGET CPUs, $INK9UM_RAM_BUDGET_GB GB RAM; environment file $ENV_FILE"
mkdir -p "$INK9UM_DATA" "$INK9UM_RUNS" "$INK9UM_MODELS"

# 6. the official checkpoints (baseline) ---------------------------------------------------------------------------
log "official ink_9um checkpoints ($INK9UM_REPO @ ${INK9UM_REVISION:0:8})"
env -u HF_TOKEN "$ROOT/.venv/bin/hf" download "$INK9UM_REPO" "${INK9UM_FILES[@]}" --revision "$INK9UM_REVISION" \
  --local-dir "$INK9UM_MODELS/ink_9um" >/dev/null

# 7. checks --------------------------------------------------------------------------------------------------------
log "ink9um doctor"
"$ROOT/.venv/bin/ink9um" doctor
log "unit tests"
(cd "$ROOT" && "$PY" -m pytest -q tests)
[[ -n "${HF_TOKEN:-}" ]] || log "note: no HF_TOKEN — the fragments (the prepared archive) cannot be downloaded"
log "done. Activate with:  source $ROOT/scripts/env.sh"
