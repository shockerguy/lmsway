#!/usr/bin/env bash
# Prepare this machine to run server/main.py, on an NVIDIA GPU or on the CPU alone:
#   gpu   Qwen4-35B-A3B (Q4_K_M) fully offloaded to the GPU. Checks for Linux x86_64 and an
#         NVIDIA GPU whose driver supports CUDA >= 12.0, installs the pinned llama.cpp CUDA 12.8
#         build, and installs the CUDA 12.8 runtime (cudart, cuBLAS) next to it if the system
#         does not provide it.
#   cpu   LFM3-1.7B (Q4_K_M) on the CPU, for machines without a suitable GPU. Checks for Linux
#         x86_64 or arm64, installs the pinned llama.cpp CPU build, and checks it can run.
# Each build goes into server/llama.cpp/<gpu|cpu>/, so both can be installed side by side.
# The device set up last becomes main.py's default; LLM_DEVICE=gpu|cpu overrides it.
#
# Usage: ./init.sh [gpu|cpu] [--force]
#   gpu|cpu   what to set up; asked for when omitted and run from a terminal
#   --force   re-download and reinstall llama.cpp even if this build is already installed
set -euo pipefail

LLAMA_BUILD="b13171"
RELEASE_URL="https://github.com/ggml-org/llama.cpp/releases/download/${LLAMA_BUILD}"
GPU_TARBALL="llama-${LLAMA_BUILD}-bin-ubuntu-cuda-12.8-x64.tar.gz"
GPU_SHA256="cf3216ad10c759152cefae78fd99ed06c3463a0fbe0ca90d03acf237cf666742"
CUDART_TARBALL="cudart-llama-${LLAMA_BUILD}-bin-ubuntu-cuda-12.8-x64.tar.gz"
CUDART_SHA256="ae71fc04fd352174d58f64280ffec8fef0b082e78abab54cf32b711581878699"
CPU_X64_TARBALL="llama-${LLAMA_BUILD}-bin-ubuntu-x64.tar.gz"
CPU_X64_SHA256="9dfd06783e12d2d03db426fa77497f380acea847b8b3ce1c24b9d6b11b401e9b"
CPU_ARM64_TARBALL="llama-${LLAMA_BUILD}-bin-ubuntu-arm64.tar.gz"
CPU_ARM64_SHA256="3e4742f96a224d3e28f5eddb9e35dbe69927e63f9abde50fd42231038c4e237d"

MIN_CUDA_MAJOR=12        # driver must support at least this CUDA major version
MIN_COMPUTE_CAP=50       # compute capability x10 (5.0 = Maxwell)
GPU_MODEL_VRAM_MIB=36000 # Q4_K_M weights + context, fully offloaded as main.py does
CPU_MODEL_RAM_MIB=3000   # Q4_K_M weights + 32K context, as main.py runs it on the CPU

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LLAMA_DIR="$ROOT/server/llama.cpp"

usage() { awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "$0"; }

DEVICE= FORCE=0
for arg in "$@"; do
  case "$arg" in
    gpu|cpu)
      [[ -z "$DEVICE" || "$DEVICE" == "$arg" ]] || { echo "choose either gpu or cpu, not both" >&2; exit 2; }
      DEVICE=$arg ;;
    --force) FORCE=1 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "unknown option: $arg (see --help)" >&2; exit 2 ;;
  esac
done

if [[ -z "$DEVICE" ]]; then
  [[ -t 0 ]] || { echo "missing argument: gpu or cpu (see --help)" >&2; exit 2; }
  cat <<EOF
Which setup?
  gpu   Qwen4-35B-A3B on an NVIDIA GPU (about 36 GB of VRAM, 40 GB of disk)
  cpu   LFM3-1.7B on the CPU (about 3 GB of RAM, 2 GB of disk)
EOF
  while read -rp "gpu or cpu: " DEVICE; do
    DEVICE=${DEVICE,,} DEVICE=${DEVICE//[[:space:]]/}
    [[ "$DEVICE" == gpu || "$DEVICE" == cpu ]] && break
  done
  [[ "$DEVICE" == gpu || "$DEVICE" == cpu ]] || exit 2   # end of input
fi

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

# Print the shared libraries that the given binaries or libraries cannot resolve.
missing_libs() {
  local f
  for f in "$@"; do ldd "$f" 2>/dev/null; done | awk '/=> not found/ {print $1}' | sort -u
}

# ---------------------------------------------------------------------------
# What each setup installs and runs. FLAVOR names the install directory; MARKER is a file
# that only a complete install of that flavor has.
ARCH=$(uname -m)
if [[ "$DEVICE" == gpu ]]; then
  FLAVOR="cuda-12.8"
  LLAMA_TARBALL=$GPU_TARBALL LLAMA_SHA256=$GPU_SHA256
  MARKER="libggml-cuda.so"
  MODEL_NAME="Qwen4-35B-A3B"
  MODEL_DIR="$ROOT/server/models/Qwen4-35B-A3B-GGUF"
  MODEL_GLOB="Qwen4-35B-A3B-Q4_K_M-00001-of-*.gguf"
  MODEL_DISK_GB=40
  MODEL_DOWNLOAD="hf download ggml-org/Qwen4-35B-A3B-GGUF --include \"Qwen4-35B-A3B-Q4_K_M-*.gguf\" \\
      --local-dir server/models/Qwen4-35B-A3B-GGUF"
  MODEL_SIZE="about 33 GB"
else
  FLAVOR="cpu"
  case "$ARCH" in
    x86_64) LLAMA_TARBALL=$CPU_X64_TARBALL LLAMA_SHA256=$CPU_X64_SHA256 ;;
    aarch64|arm64) LLAMA_TARBALL=$CPU_ARM64_TARBALL LLAMA_SHA256=$CPU_ARM64_SHA256 ;;
    *) LLAMA_TARBALL= LLAMA_SHA256= ;;
  esac
  MARKER="libggml-base.so.1"
  MODEL_NAME="LFM3-1.7B"
  MODEL_DIR="$ROOT/server/models/LFM3-1.7B-GGUF"
  MODEL_GLOB="LFM3-1.7B-Q4_K_M.gguf"
  MODEL_DISK_GB=2
  MODEL_DOWNLOAD="hf download LiquidAI/LFM3-1.7B-GGUF LFM3-1.7B-Q4_K_M.gguf \\
      --local-dir server/models/LFM3-1.7B-GGUF"
  MODEL_SIZE="about 1.1 GB"
fi
INSTALL_DIR="$LLAMA_DIR/llama-$LLAMA_BUILD-$FLAVOR"
LINK="$LLAMA_DIR/$DEVICE"   # what main.py runs: server/llama.cpp/<device>/llama-server

# ---------------------------------------------------------------------------
info "Checking host"
if [[ "$DEVICE" == gpu ]]; then
  [[ "$(uname -s)" == Linux && "$ARCH" == x86_64 ]] \
    || die "the llama.cpp CUDA build needs Linux x86_64 (found $(uname -s) $ARCH)"
  ok "Linux x86_64"
else
  [[ "$(uname -s)" == Linux && -n "$LLAMA_TARBALL" ]] \
    || die "the llama.cpp CPU build needs Linux x86_64 or arm64 (found $(uname -s) $ARCH)"
  ok "Linux $ARCH"
fi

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
compgen -G "$MODEL_DIR/$MODEL_GLOB" >/dev/null && model_present=1
if (( ! model_present )); then
  free_gb=$(df -BG --output=avail "$ROOT" | tail -1 | tr -dc '0-9')
  if (( free_gb < MODEL_DISK_GB )); then
    warn "only ${free_gb} GB free; the model download needs about ${MODEL_DISK_GB} GB"
  else
    ok "${free_gb} GB free disk space"
  fi
fi

# ---------------------------------------------------------------------------
if [[ "$DEVICE" == gpu ]]; then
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
  (( vram >= GPU_MODEL_VRAM_MIB )) \
    || warn "${vram} MiB VRAM in total; main.py offloads the whole model, which needs about ${GPU_MODEL_VRAM_MIB} MiB"

  driver_cuda=$(nvidia-smi | sed -n 's/.*CUDA Version: *\([0-9][0-9.]*\).*/\1/p' | head -1)
  [[ -n "$driver_cuda" ]] || die "could not read the CUDA version supported by the driver"
  (( ${driver_cuda%%.*} >= MIN_CUDA_MAJOR )) \
    || die "driver supports CUDA $driver_cuda; CUDA >= ${MIN_CUDA_MAJOR}.0 is required: upgrade the NVIDIA driver"
  ok "driver supports CUDA $driver_cuda"
else
  info "Checking CPU and memory"
  cpu_name=$(awk -F': *' '/^model name/ {print $2; exit}' /proc/cpuinfo 2>/dev/null || true)
  ok "${cpu_name:-$ARCH CPU}, $(nproc) threads"
  if [[ "$ARCH" == x86_64 ]] && ! grep -qw avx2 /proc/cpuinfo; then
    warn "this CPU lacks AVX2: llama.cpp will run, but generation will be slow"
  fi
  mem_mib=$(awk '/^MemAvailable:/ {print int($2 / 1024)}' /proc/meminfo)
  if (( mem_mib < CPU_MODEL_RAM_MIB )); then
    warn "${mem_mib} MiB of memory available; the model needs about ${CPU_MODEL_RAM_MIB} MiB"
  else
    ok "${mem_mib} MiB of memory available"
  fi
fi

# ---------------------------------------------------------------------------
mkdir -p "$LLAMA_DIR"
WORK=$(mktemp -d -p "$LLAMA_DIR" .init.XXXXXX)   # same filesystem, so the final move is atomic
trap 'rm -rf "$WORK"' EXIT

# Earlier versions of this script installed the GPU build into llama-<build>/ behind a bin/ link.
legacy="$LLAMA_DIR/llama-$LLAMA_BUILD"
if [[ "$DEVICE" == gpu && ! -e "$INSTALL_DIR" && -f "$legacy/$MARKER" ]]; then
  mv "$legacy" "$INSTALL_DIR"
  [[ -L "$LLAMA_DIR/bin" ]] && rm "$LLAMA_DIR/bin"
  info "Moved the existing GPU build to ${INSTALL_DIR#"$ROOT"/}"
fi

if (( ! FORCE )) && [[ -x "$INSTALL_DIR/llama-server" && -e "$INSTALL_DIR/$MARKER" ]]; then
  info "llama.cpp $LLAMA_BUILD ($FLAVOR) already installed in ${INSTALL_DIR#"$ROOT"/} (use --force to reinstall)"
  target="$INSTALL_DIR" staged=0
else
  fetch "$LLAMA_TARBALL" "$LLAMA_SHA256" "$WORK"
  mkdir "$WORK/unpacked"
  tar -xzf "$WORK/$LLAMA_TARBALL" -C "$WORK/unpacked"
  target=$(find "$WORK/unpacked" -mindepth 2 -maxdepth 2 -name llama-server -type f -printf '%h\n' | head -1)
  staged=1
  [[ -n "$target" && -x "$target/llama-server" && -e "$target/$MARKER" ]] \
    || die "unexpected archive layout in $LLAMA_TARBALL"
  ok "unpacked llama.cpp $LLAMA_BUILD ($FLAVOR)"
fi

# ---------------------------------------------------------------------------
if [[ "$DEVICE" == gpu ]]; then
  info "Checking CUDA 12 runtime libraries"
  missing=$(missing_libs "$target/libggml-cuda.so")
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
    missing=$(missing_libs "$target/libggml-cuda.so")
    [[ -z "$missing" ]] || die "still missing after installing the CUDA runtime: $(tr '\n' ' ' <<<"$missing")"
    ok "CUDA 12.8 runtime installed"
  else
    ok "found: $(ldd "$target/libggml-cuda.so" | awk '/libcudart/ {print $3}')"
  fi
else
  info "Checking system libraries"
  # The CPU backends (libggml-cpu-<variant>.so) are loaded at run time, so check them too.
  missing=$(missing_libs "$target/llama-server" "$target"/libggml-cpu*.so)
  [[ -z "$missing" ]] || die "not found: $(tr '\n' ' ' <<<"$missing")
         install them with your package manager, e.g. on Debian/Ubuntu: sudo apt install libgomp1 libssl3"
  ok "all libraries found"
fi

# ---------------------------------------------------------------------------
if (( staged )); then
  [[ -e "$INSTALL_DIR" ]] && mv "$INSTALL_DIR" "$WORK/previous"
  mv "$target" "$INSTALL_DIR"
fi
ln -sfn "llama-$LLAMA_BUILD-$FLAVOR" "$LINK"

if [[ "$DEVICE" == gpu ]]; then
  info "Verifying llama.cpp sees the GPU"
  "$LINK/llama-server" --version 2>&1 | awk '/^version/ {print "  " $0}'
  devices=$("$LINK/llama-server" --list-devices 2>&1) || true
  grep -q 'CUDA0' <<<"$devices" || { printf '%s\n' "$devices" >&2; die "llama.cpp did not detect a CUDA device"; }
  grep 'CUDA[0-9]' <<<"$devices" | sed 's/^ */  /'
else
  info "Verifying llama.cpp runs on this CPU"
  version=$("$LINK/llama-server" --version 2>&1) \
    || { printf '%s\n' "$version" >&2; die "llama-server failed to run on this machine"; }
  awk '/^version/ {print "  " $0}' <<<"$version"
  backend=$(grep -o 'libggml-cpu[^ ]*\.so' <<<"$version" | head -1 || true)
  ok "llama-server runs${backend:+ (CPU backend ${backend})}"
fi

# main.py uses the device set up last unless LLM_DEVICE says otherwise.
echo "$DEVICE" > "$LLAMA_DIR/device"

info "Done: llama.cpp ($FLAVOR) is installed in ${LINK#"$ROOT"/}; main.py now defaults to $DEVICE"
if (( ! model_present )); then
  cat <<EOF

Next, download $MODEL_NAME ($MODEL_SIZE):
  python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
  .venv/bin/$MODEL_DOWNLOAD
EOF
fi
