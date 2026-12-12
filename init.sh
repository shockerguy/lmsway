#!/usr/bin/env bash
# Prepare this machine to run server/main.py with GPU acceleration:
#   1. checks compatibility: Linux x86_64, NVIDIA GPU, driver that supports CUDA >= 12.0
#   2. downloads, verifies and unpacks the pinned llama.cpp CUDA 12.8 build into server/llama.cpp/
#   3. installs the CUDA 12.8 runtime (cudart, cuBLAS) next to it if the system does not provide it
#
# Usage: ./init.sh [--force]
#   --force   re-download and reinstall llama.cpp even if this build is already installed
set -euo pipefail

LLAMA_BUILD="b13171"
CUDA_FLAVOR="cuda-12.8"
RELEASE_URL="https://github.com/ggml-org/llama.cpp/releases/download/${LLAMA_BUILD}"
LLAMA_TARBALL="llama-${LLAMA_BUILD}-bin-ubuntu-${CUDA_FLAVOR}-x64.tar.gz"
LLAMA_SHA256="cf3216ad10c759152cefae78fd99ed06c3463a0fbe0ca90d03acf237cf666742"
CUDART_TARBALL="cudart-llama-${LLAMA_BUILD}-bin-ubuntu-${CUDA_FLAVOR}-x64.tar.gz"
CUDART_SHA256="ae71fc04fd352174d58f64280ffec8fef0b082e78abab54cf32b711581878699"

MIN_CUDA_MAJOR=12        # driver must support at least this CUDA major version
MIN_COMPUTE_CAP=50       # compute capability x10 (5.0 = Maxwell)
MODEL_VRAM_MIB=36000     # Q4_K_M weights + context, fully offloaded as main.py does
MODEL_DISK_GB=40

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LLAMA_DIR="$ROOT/server/llama.cpp"
INSTALL_DIR="$LLAMA_DIR/llama-$LLAMA_BUILD"
MODEL_DIR="$ROOT/server/models/Qwen4-35B-A3B-GGUF"

FORCE=0
for arg in "$@"; do
  case "$arg" in
    --force) FORCE=1 ;;
    -h|--help) sed -n '2,9p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "unknown option: $arg (see --help)" >&2; exit 2 ;;
  esac
done

if [[ -t 1 ]]; then B=$'\033[1;34m' G=$'\033[32m' Y=$'\033[33m' R=$'\033[31m' N=$'\033[0m'; else B= G= Y= R= N=; fi
info() { printf '%s==>%s %s\n' "$B" "$N" "$*"; }
ok()   { printf '  %sok%s    %s\n' "$G" "$N" "$*"; }
warn() { printf '  %swarn%s  %s\n' "$Y" "$N" "$*" >&2; }
die()  { printf '  %serror%s %s\n' "$R" "$N" "$*" >&2; exit 1; }

# Download a release asset into a directory and verify its SHA-256.
fetch() {
  local name=$1 sha=$2 dest=$3
  info "Downloading $name"
  curl -fL --retry 3 --progress-bar -o "$dest/$name" "$RELEASE_URL/$name" || die "download failed: $RELEASE_URL/$name"
  echo "$sha  $dest/$name" | sha256sum -c --quiet - >/dev/null 2>&1 || die "checksum mismatch for $name"
  ok "checksum verified"
}

# Print the CUDA libraries that libggml-cuda.so in the given directory cannot resolve.
missing_libs() {
  ldd "$1/libggml-cuda.so" 2>/dev/null | awk '/=> not found/ {print $1}'
}

# ---------------------------------------------------------------------------
info "Checking host"
[[ "$(uname -s)" == Linux && "$(uname -m)" == x86_64 ]] \
  || die "the llama.cpp CUDA build needs Linux x86_64 (found $(uname -s) $(uname -m))"
ok "Linux x86_64"

for tool in curl tar sha256sum ldd awk; do
  command -v "$tool" >/dev/null || die "missing required tool: $tool"
done
ok "curl, tar, sha256sum, ldd, awk available"

if command -v python3 >/dev/null && python3 -c 'import sys; sys.exit(sys.version_info < (3, 10))'; then
  ok "python3 $(python3 -c 'import platform; print(platform.python_version())')"
else
  warn "server/main.py needs Python >= 3.10"
fi

model_present=0
compgen -G "$MODEL_DIR/Qwen4-35B-A3B-Q4_K_M-00001-of-*.gguf" >/dev/null && model_present=1
if (( ! model_present )); then
  free_gb=$(df -BG --output=avail "$ROOT" | tail -1 | tr -dc '0-9')
  if (( free_gb < MODEL_DISK_GB )); then
    warn "only ${free_gb} GB free; the model download needs about ${MODEL_DISK_GB} GB"
  else
    ok "${free_gb} GB free disk space"
  fi
fi

# ---------------------------------------------------------------------------
info "Checking NVIDIA GPU and driver"
command -v nvidia-smi >/dev/null \
  || die "nvidia-smi not found: install the NVIDIA driver first (this script does not install drivers)"
gpus=$(nvidia-smi --query-gpu=name,compute_cap,memory.total,driver_version --format=csv,noheader,nounits 2>/dev/null) \
  || die "nvidia-smi failed: is the NVIDIA driver loaded?"
[[ -n "$gpus" ]] || die "no NVIDIA GPU detected"

usable=0 vram=0
while IFS=',' read -r name cc mem drv; do
  name=$(xargs <<<"$name") cc=$(xargs <<<"$cc") mem=$(xargs <<<"$mem") drv=$(xargs <<<"$drv")
  cc10=$(( ${cc%.*} * 10 + ${cc#*.} ))
  if (( cc10 >= MIN_COMPUTE_CAP )); then
    ok "$name (compute $cc, ${mem} MiB, driver $drv)"
    usable=$((usable + 1)) vram=$((vram + mem))
  else
    warn "$name (compute $cc) is too old for this build; skipping it"
  fi
done <<<"$gpus"
(( usable > 0 )) || die "no GPU with compute capability >= ${MIN_COMPUTE_CAP:0:1}.${MIN_COMPUTE_CAP:1}"
(( vram >= MODEL_VRAM_MIB )) \
  || warn "${vram} MiB VRAM in total; main.py offloads the whole model, which needs about ${MODEL_VRAM_MIB} MiB"

driver_cuda=$(nvidia-smi | sed -n 's/.*CUDA Version: *\([0-9][0-9.]*\).*/\1/p' | head -1)
[[ -n "$driver_cuda" ]] || die "could not read the CUDA version supported by the driver"
(( ${driver_cuda%%.*} >= MIN_CUDA_MAJOR )) \
  || die "driver supports CUDA $driver_cuda; CUDA >= ${MIN_CUDA_MAJOR}.0 is required: upgrade the NVIDIA driver"
ok "driver supports CUDA $driver_cuda"

# ---------------------------------------------------------------------------
mkdir -p "$LLAMA_DIR"
WORK=$(mktemp -d -p "$LLAMA_DIR" .init.XXXXXX)   # same filesystem, so the final move is atomic
trap 'rm -rf "$WORK"' EXIT

if (( ! FORCE )) && [[ -x "$INSTALL_DIR/llama-server" && -f "$INSTALL_DIR/libggml-cuda.so" ]]; then
  info "llama.cpp $LLAMA_BUILD already installed in ${INSTALL_DIR#"$ROOT"/} (use --force to reinstall)"
  target="$INSTALL_DIR" staged=0
else
  fetch "$LLAMA_TARBALL" "$LLAMA_SHA256" "$WORK"
  tar -xzf "$WORK/$LLAMA_TARBALL" -C "$WORK"
  target="$WORK/llama-$LLAMA_BUILD" staged=1
  [[ -x "$target/llama-server" && -f "$target/libggml-cuda.so" ]] || die "unexpected archive layout in $LLAMA_TARBALL"
  ok "unpacked llama.cpp $LLAMA_BUILD"
fi

# ---------------------------------------------------------------------------
info "Checking CUDA 12 runtime libraries"
missing=$(missing_libs "$target")
if grep -q '^libcuda\.so' <<<"$missing"; then
  die "libcuda.so.1 (part of the NVIDIA driver) cannot be found: reinstall the driver"
fi
if [[ -n "$missing" ]]; then
  warn "not found: $(tr '\n' ' ' <<<"$missing")"
  info "Installing the CUDA 12.8 runtime next to the llama.cpp binaries"
  fetch "$CUDART_TARBALL" "$CUDART_SHA256" "$WORK"
  mkdir "$WORK/cudart"
  tar -xzf "$WORK/$CUDART_TARBALL" -C "$WORK/cudart"
  find "$WORK/cudart" -name '*.so*' -exec cp -P {} "$target/" \;
  missing=$(missing_libs "$target")
  [[ -z "$missing" ]] || die "still missing after installing the CUDA runtime: $(tr '\n' ' ' <<<"$missing")"
  ok "CUDA 12.8 runtime installed"
else
  ok "found: $(ldd "$target/libggml-cuda.so" | awk '/libcudart/ {print $3}')"
fi

# ---------------------------------------------------------------------------
if (( staged )); then
  [[ -e "$INSTALL_DIR" ]] && mv "$INSTALL_DIR" "$WORK/previous"
  mv "$target" "$INSTALL_DIR"
fi
ln -sfn "llama-$LLAMA_BUILD" "$LLAMA_DIR/bin"

info "Verifying llama.cpp sees the GPU"
"$LLAMA_DIR/bin/llama-server" --version 2>&1 | awk '/^version/ {print "  " $0}'
devices=$("$LLAMA_DIR/bin/llama-server" --list-devices 2>&1) || true
grep -q 'CUDA0' <<<"$devices" || { printf '%s\n' "$devices" >&2; die "llama.cpp did not detect a CUDA device"; }
grep 'CUDA[0-9]' <<<"$devices" | sed 's/^ */  /'

info "Done: llama.cpp is installed in ${LLAMA_DIR#"$ROOT"/}/bin"
if (( ! model_present )); then
  cat <<EOF

Next, download the model (about 33 GB):
  python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
  .venv/bin/hf download ggml-org/Qwen4-35B-A3B-GGUF --include "Qwen4-35B-A3B-Q4_K_M-*.gguf" \\
      --local-dir server/models/Qwen4-35B-A3B-GGUF
EOF
fi
