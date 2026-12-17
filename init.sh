#!/usr/bin/env bash
# Prepare this machine to run server/main.py with either model on either backend.
# Backends (llama.cpp builds):
#   gpu   an NVIDIA GPU. Checks for an NVIDIA GPU whose driver supports CUDA >= 12.0 and
#         installs the pinned llama.cpp CUDA build with the CUDA runtime (cudart, cuBLAS)
#         next to it:
#           Linux x86_64     CUDA 12.8 build; the runtime only if the system does not provide it
#           Windows x86_64   CUDA 13.5 build if the driver supports CUDA 13 and every GPU is
#                            Turing (compute 7.5) or newer, else the CUDA 12.4 build
#   cpu   the CPU alone. Installs the pinned llama.cpp CPU build (Linux or Windows, x86_64 or
#         arm64) and checks it can run.
# Models (Q4_K_M GGUF, downloaded separately; the script prints the command):
#   qwen  Qwen4-35B-A3B: about 36 GB of VRAM or RAM, 33 GB download (default for gpu)
#   lfm   LFM3-1.7B: about 3 GB of VRAM or RAM, 1.1 GB download (default for cpu)
# Each build goes into server/llama.cpp/<gpu|cpu>/, so both can be installed side by side.
# The backend and model set up last become main.py's defaults; LLM_DEVICE=gpu|cpu and
# LLM_MODEL=qwen|lfm override them, and LLM_GPU_LAYERS=<n> offloads only n layers to the GPU
# (for a model larger than the GPU's memory; the rest runs on the CPU).
# Everything is installed inside this repository: the script installs no system packages and
# changes no system or user environment variables.
#
# On Windows, run it from Git Bash (installed with Git for Windows): bash init.sh gpu lfm
#
# Usage: ./init.sh [gpu|cpu] [qwen|lfm] [--force]
#   gpu|cpu    backend to set up; asked for when omitted and run from a terminal
#   qwen|lfm   model to run on it; asked for when the backend is asked for, otherwise
#              the backend's default
#   --force    re-download and reinstall llama.cpp even if this build is already installed
set -euo pipefail

LLAMA_BUILD="b13171"
RELEASE_URL="https://github.com/ggml-org/llama.cpp/releases/download/${LLAMA_BUILD}"
# Linux
GPU_TARBALL="llama-${LLAMA_BUILD}-bin-ubuntu-cuda-12.8-x64.tar.gz"
GPU_SHA256="cf3216ad10c759152cefae78fd99ed06c3463a0fbe0ca90d03acf237cf666742"
CUDART_TARBALL="cudart-llama-${LLAMA_BUILD}-bin-ubuntu-cuda-12.8-x64.tar.gz"
CUDART_SHA256="ae71fc04fd352174d58f64280ffec8fef0b082e78abab54cf32b711581878699"
CPU_X64_TARBALL="llama-${LLAMA_BUILD}-bin-ubuntu-x64.tar.gz"
CPU_X64_SHA256="9dfd06783e12d2d03db426fa77497f380acea847b8b3ce1c24b9d6b11b401e9b"
CPU_ARM64_TARBALL="llama-${LLAMA_BUILD}-bin-ubuntu-arm64.tar.gz"
CPU_ARM64_SHA256="3e4742f96a224d3e28f5eddb9e35dbe69927e63f9abde50fd42231038c4e237d"
# Windows (the cudart archives carry no build number in their names)
WIN_CUDA13_ZIP="llama-${LLAMA_BUILD}-bin-win-cuda-13.5-x64.zip"
WIN_CUDA13_SHA256="a3dda258640781774c571ad944708a854f8058970c5a64494c8e9af7d13b106a"
WIN_CUDART13_ZIP="cudart-llama-bin-win-cuda-13.5-x64.zip"
WIN_CUDART13_SHA256="c2bf4cc202bfbaaa7a0b75f5082457c3811326947bb216059b72839d844e9cba"
WIN_CUDA12_ZIP="llama-${LLAMA_BUILD}-bin-win-cuda-12.4-x64.zip"
WIN_CUDA12_SHA256="eeb76673d161f9711eccc069628d922ed2e21447f9204908a8b51c48bf07207b"
WIN_CUDART12_ZIP="cudart-llama-bin-win-cuda-12.4-x64.zip"
WIN_CUDART12_SHA256="8c79a9b226de4b3cacfd1f83d24f962d0773be79f1e7b75c6af4ded7e32ae1d6"
WIN_CPU_X64_ZIP="llama-${LLAMA_BUILD}-bin-win-cpu-x64.zip"
WIN_CPU_X64_SHA256="5d91f747a77f5418ba825ec7f6b7a51c31fdbada720a51ad6ba3c3982525fbef"
WIN_CPU_ARM64_ZIP="llama-${LLAMA_BUILD}-bin-win-cpu-arm64.zip"
WIN_CPU_ARM64_SHA256="ce9979d10ef19cda45ffcec16fe32ccb390ab25b3316ddf2ccf4246cbbd12c98"

MIN_CUDA_MAJOR=12        # driver must support at least this CUDA major version
MIN_COMPUTE_CAP=50       # compute capability x10 (5.0 = Maxwell)
CUDA13_MIN_COMPUTE_CAP=75 # CUDA 13 dropped GPUs older than Turing (7.5)
QWEN_MEM_MIB=36000       # Q4_K_M weights + context, in VRAM (fully offloaded) or RAM
LFM_MEM_MIB=3000         # Q4_K_M weights + 32K context, in VRAM (fully offloaded) or RAM

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LLAMA_DIR="$ROOT/server/llama.cpp"

usage() { awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "$0"; }

DEVICE= MODEL= FORCE=0
for arg in "$@"; do
  case "$arg" in
    gpu|cpu)
      [[ -z "$DEVICE" || "$DEVICE" == "$arg" ]] || { echo "choose either gpu or cpu, not both" >&2; exit 2; }
      DEVICE=$arg ;;
    qwen|lfm)
      [[ -z "$MODEL" || "$MODEL" == "$arg" ]] || { echo "choose either qwen or lfm, not both" >&2; exit 2; }
      MODEL=$arg ;;
    --force) FORCE=1 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "unknown option: $arg (see --help)" >&2; exit 2 ;;
  esac
done

# Ask for one of two answers; an empty answer takes the default, if there is one.
ask() {
  local prompt=$1 a=$2 b=$3 default=${4:-} answer
  while read -rp "$prompt" answer; do
    answer=${answer,,} answer=${answer//[[:space:]]/}
    answer=${answer:-$default}
    [[ "$answer" == "$a" || "$answer" == "$b" ]] && { echo "$answer"; return; }
  done
  exit 2   # end of input
}

if [[ -z "$DEVICE" ]]; then
  [[ -t 0 ]] || { echo "missing argument: gpu or cpu (see --help)" >&2; exit 2; }
  cat <<EOF
Which backend?
  gpu   llama.cpp on an NVIDIA GPU
  cpu   llama.cpp on the CPU alone
EOF
  DEVICE=$(ask "gpu or cpu: " gpu cpu)
  if [[ -z "$MODEL" ]]; then
    [[ "$DEVICE" == gpu ]] && suggested=qwen || suggested=lfm
    cat <<EOF
Which model?
  qwen  Qwen4-35B-A3B (about 36 GB of VRAM or RAM, 40 GB of disk)
  lfm   LFM3-1.7B (about 3 GB of VRAM or RAM, 2 GB of disk)
EOF
    MODEL=$(ask "qwen or lfm [$suggested]: " qwen lfm "$suggested")
  fi
fi
if [[ -z "$MODEL" ]]; then
  [[ "$DEVICE" == gpu ]] && MODEL=qwen || MODEL=lfm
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

# Unpack a .tar.gz or .zip release asset into a directory.
unpack() {
  local archive=$1 dest=$2
  mkdir -p "$dest"
  case "$archive" in
    *.zip) unzip -q -o "$archive" -d "$dest" ;;
    *) tar -xzf "$archive" -C "$dest" ;;
  esac
}

# Print the shared libraries that the given binaries or libraries cannot resolve (Linux).
missing_libs() {
  local f
  for f in "$@"; do ldd "$f" 2>/dev/null; done | awk '/=> not found/ {print $1}' | sort -u
}

# ---------------------------------------------------------------------------
ARCH=$(uname -m)
case "$(uname -s)" in
  Linux) OS=linux ;;
  MINGW*|MSYS*|CYGWIN*) OS=windows ;;
  *) OS=$(uname -s) ;;
esac
case "$ARCH" in
  x86_64|amd64) ARCH=x86_64 ;;
  aarch64|arm64) ARCH=arm64 ;;
esac
EXE=; [[ "$OS" == windows ]] && EXE=.exe
SERVER_EXE="llama-server$EXE"

# What each setup installs and runs. FLAVOR names the install; MARKER is a file that only a
# complete install of that flavor has. The Windows GPU flavor depends on the GPU and driver,
# so it is chosen after checking them.
LLAMA_TARBALL= LLAMA_SHA256= CUDART_ARCHIVE= CUDART_ARCHIVE_SHA256=
if [[ "$DEVICE" == gpu ]]; then
  if [[ "$OS" == linux ]]; then
    FLAVOR="cuda-12.8" MARKER="libggml-cuda.so"
    LLAMA_TARBALL=$GPU_TARBALL LLAMA_SHA256=$GPU_SHA256
  else
    MARKER="ggml-cuda.dll"
  fi
else
  case "$OS-$ARCH" in
    linux-x86_64) LLAMA_TARBALL=$CPU_X64_TARBALL LLAMA_SHA256=$CPU_X64_SHA256 ;;
    linux-arm64) LLAMA_TARBALL=$CPU_ARM64_TARBALL LLAMA_SHA256=$CPU_ARM64_SHA256 ;;
    windows-x86_64) LLAMA_TARBALL=$WIN_CPU_X64_ZIP LLAMA_SHA256=$WIN_CPU_X64_SHA256 ;;
    windows-arm64) LLAMA_TARBALL=$WIN_CPU_ARM64_ZIP LLAMA_SHA256=$WIN_CPU_ARM64_SHA256 ;;
  esac
  if [[ "$OS" == windows ]]; then
    FLAVOR="win-cpu" MARKER="ggml-base.dll"
  else
    FLAVOR="cpu" MARKER="libggml-base.so.1"
  fi
fi

# The model, which runs on either backend (the same paths as server/main.py's MODELS).
if [[ "$MODEL" == qwen ]]; then
  MODEL_NAME="Qwen4-35B-A3B"
  MODEL_DIR="$ROOT/server/models/Qwen4-35B-A3B-GGUF"
  MODEL_GLOB="Qwen4-35B-A3B-Q4_K_M-00001-of-*.gguf"
  MODEL_DISK_GB=40
  MODEL_MEM_MIB=$QWEN_MEM_MIB
  MODEL_DOWNLOAD="download ggml-org/Qwen4-35B-A3B-GGUF --include \"Qwen4-35B-A3B-Q4_K_M-*.gguf\" \\
      --local-dir server/models/Qwen4-35B-A3B-GGUF"
  MODEL_SIZE="about 33 GB"
else
  MODEL_NAME="LFM3-1.7B"
  MODEL_DIR="$ROOT/server/models/LFM3-1.7B-GGUF"
  MODEL_GLOB="LFM3-1.7B-Q4_K_M.gguf"
  MODEL_DISK_GB=2
  MODEL_MEM_MIB=$LFM_MEM_MIB
  MODEL_DOWNLOAD="download LiquidAI/LFM3-1.7B-GGUF LFM3-1.7B-Q4_K_M.gguf \\
      --local-dir server/models/LFM3-1.7B-GGUF"
  MODEL_SIZE="about 1.1 GB"
fi
LINK="$LLAMA_DIR/$DEVICE"   # what main.py runs: server/llama.cpp/<device>/llama-server

# ---------------------------------------------------------------------------
info "Setting up $MODEL_NAME on the $DEVICE"
info "Checking host"
if [[ "$DEVICE" == gpu ]]; then
  [[ ( "$OS" == linux || "$OS" == windows ) && "$ARCH" == x86_64 ]] \
    || die "the llama.cpp CUDA build needs Linux or Windows on x86_64 (found $OS $ARCH)"
else
  [[ -n "$LLAMA_TARBALL" ]] \
    || die "the llama.cpp CPU build needs Linux or Windows on x86_64 or arm64 (found $OS $ARCH)"
fi
ok "$OS $ARCH"

if [[ "$OS" == windows ]]; then
  tools=(curl unzip sha256sum awk)
else
  tools=(curl tar sha256sum ldd awk)
fi
for tool in "${tools[@]}"; do
  command -v "$tool" >/dev/null || die "missing required tool: $tool"
done
ok "$(IFS=,; sed 's/,/, /g' <<<"${tools[*]}") available"

if [[ "$OS" == windows ]]; then
  # The Windows builds link the Microsoft C++ runtime dynamically and do not bundle it.
  sys32="$(cygpath -u "${SYSTEMROOT:-C:\\Windows}")/System32"
  for dll in msvcp140.dll vcruntime140.dll vcruntime140_1.dll; do
    [[ -f "$sys32/$dll" ]] || die "$dll not found: install the Microsoft Visual C++ Redistributable ($ARCH)
         from https://aka.ms/vs/17/release/vc_redist.$( [[ $ARCH == arm64 ]] && echo arm64 || echo x64 ).exe"
  done
  ok "Microsoft Visual C++ runtime installed"
fi

# On Windows, python3 may be the Microsoft Store stub, which fails when run: try each in turn.
PYTHON=
for py in python3 python; do
  if command -v "$py" >/dev/null && "$py" -c 'import sys; sys.exit(sys.version_info < (3, 10))' 2>/dev/null; then
    PYTHON=$py; break
  fi
done
if [[ -n "$PYTHON" ]]; then
  ok "$PYTHON $("$PYTHON" -c 'import platform; print(platform.python_version())')"
else
  warn "server/main.py needs Python >= 3.10"
  PYTHON=python3; [[ "$OS" == windows ]] && PYTHON=python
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
  gpus=${gpus//$'\r'/}
  [[ -n "$gpus" ]] || die "no NVIDIA GPU detected"

  usable=0 vram=0 min_cc=999
  while IFS=',' read -r name cc mem drv; do
    name=$(xargs <<<"$name") cc=$(xargs <<<"$cc") mem=$(xargs <<<"$mem") drv=$(xargs <<<"$drv")
    cc10=$(( ${cc%.*} * 10 + ${cc#*.} ))
    if (( cc10 >= MIN_COMPUTE_CAP )); then
      ok "$name (compute $cc, ${mem} MiB, driver $drv)"
      usable=$((usable + 1)) vram=$((vram + mem))
      (( cc10 < min_cc )) && min_cc=$cc10
    else
      warn "$name (compute $cc) is too old for this build; skipping it"
    fi
  done <<<"$gpus"
  (( usable > 0 )) || die "no GPU with compute capability >= ${MIN_COMPUTE_CAP:0:1}.${MIN_COMPUTE_CAP:1}"
  if (( vram < MODEL_MEM_MIB )); then
    warn "${vram} MiB VRAM in total; offloading all of $MODEL_NAME needs about ${MODEL_MEM_MIB} MiB"
    warn "set LLM_GPU_LAYERS to offload only some layers (the rest run on the CPU), or use a smaller model"
  else
    ok "${vram} MiB VRAM is enough for $MODEL_NAME"
  fi

  # Older drivers print "CUDA Version: 12.8", newer ones "CUDA UMD Version: 13.3".
  driver_cuda=$(nvidia-smi | tr -d '\r' | sed -n 's/.*CUDA \(UMD \)\{0,1\}Version: *\([0-9][0-9.]*\).*/\2/p' | head -1)
  [[ -n "$driver_cuda" ]] || die "could not read the CUDA version supported by the driver"
  driver_cuda_major=${driver_cuda%%.*}
  (( driver_cuda_major >= MIN_CUDA_MAJOR )) \
    || die "driver supports CUDA $driver_cuda; CUDA >= ${MIN_CUDA_MAJOR}.0 is required: upgrade the NVIDIA driver"
  ok "driver supports CUDA $driver_cuda"

  if [[ "$OS" == windows ]]; then
    if (( driver_cuda_major >= 13 && min_cc >= CUDA13_MIN_COMPUTE_CAP )); then
      FLAVOR="win-cuda-13.5"
      LLAMA_TARBALL=$WIN_CUDA13_ZIP LLAMA_SHA256=$WIN_CUDA13_SHA256
      CUDART_ARCHIVE=$WIN_CUDART13_ZIP CUDART_ARCHIVE_SHA256=$WIN_CUDART13_SHA256
    else
      FLAVOR="win-cuda-12.4"
      LLAMA_TARBALL=$WIN_CUDA12_ZIP LLAMA_SHA256=$WIN_CUDA12_SHA256
      CUDART_ARCHIVE=$WIN_CUDART12_ZIP CUDART_ARCHIVE_SHA256=$WIN_CUDART12_SHA256
    fi
    ok "using the llama.cpp ${FLAVOR#win-} build"
  else
    CUDART_ARCHIVE=$CUDART_TARBALL CUDART_ARCHIVE_SHA256=$CUDART_SHA256
  fi
else
  info "Checking CPU and memory"
  cpu_name=$(awk -F': *' '/^model name/ {print $2; exit}' /proc/cpuinfo 2>/dev/null | sed 's/ *$//' || true)
  ok "${cpu_name:-$ARCH CPU}, $(nproc) threads"
  if [[ "$ARCH" == x86_64 ]] && ! grep -qw avx2 /proc/cpuinfo 2>/dev/null; then
    warn "this CPU lacks AVX2: llama.cpp will run, but generation will be slow"
  fi
  # Git Bash's /proc/meminfo has no MemAvailable: fall back to MemFree there.
  mem_mib=$(awk '/^MemAvailable:/ {a = $2} /^MemFree:/ {f = $2} END {print int((a ? a : f) / 1024)}' /proc/meminfo)
  if (( mem_mib < MODEL_MEM_MIB )); then
    warn "${mem_mib} MiB of memory available; $MODEL_NAME needs about ${MODEL_MEM_MIB} MiB"
  else
    ok "${mem_mib} MiB of memory available"
  fi
fi

# On Linux each build has its own directory, which the <device> link points to. Windows has
# no symlinks without Developer Mode, so there the build goes straight into <device>/, and a
# stamp file records which build and flavor it is.
if [[ "$OS" == windows ]]; then
  INSTALL_DIR=$LINK
else
  INSTALL_DIR="$LLAMA_DIR/llama-$LLAMA_BUILD-$FLAVOR"
fi
STAMP_FILE=".llama-build"
STAMP="$LLAMA_BUILD $FLAVOR"

# ---------------------------------------------------------------------------
mkdir -p "$LLAMA_DIR"
WORK=$(mktemp -d -p "$LLAMA_DIR" .init.XXXXXX)   # same filesystem, so the final move is atomic
trap 'rm -rf "$WORK"' EXIT

# Earlier versions of this script installed the GPU build into llama-<build>/ behind a bin/ link.
legacy="$LLAMA_DIR/llama-$LLAMA_BUILD"
if [[ "$OS" == linux && "$DEVICE" == gpu && ! -e "$INSTALL_DIR" && -f "$legacy/$MARKER" ]]; then
  mv "$legacy" "$INSTALL_DIR"
  [[ -L "$LLAMA_DIR/bin" ]] && rm "$LLAMA_DIR/bin"
  info "Moved the existing GPU build to ${INSTALL_DIR#"$ROOT"/}"
fi

installed=0
if [[ -x "$INSTALL_DIR/$SERVER_EXE" && -e "$INSTALL_DIR/$MARKER" ]]; then
  if [[ "$OS" != windows ]] || [[ "$(cat "$INSTALL_DIR/$STAMP_FILE" 2>/dev/null)" == "$STAMP" ]]; then
    installed=1
  fi
fi
if (( ! FORCE && installed )); then
  info "llama.cpp $LLAMA_BUILD ($FLAVOR) already installed in ${INSTALL_DIR#"$ROOT"/} (use --force to reinstall)"
  target="$INSTALL_DIR" staged=0
else
  fetch "$LLAMA_TARBALL" "$LLAMA_SHA256" "$WORK"
  unpack "$WORK/$LLAMA_TARBALL" "$WORK/unpacked"
  # The Linux archives hold a top-level directory; the Windows ones are flat.
  target=$(find "$WORK/unpacked" -maxdepth 2 -name "$SERVER_EXE" -type f -printf '%h\n' | head -1)
  staged=1
  [[ -n "$target" && -x "$target/$SERVER_EXE" && -e "$target/$MARKER" ]] \
    || die "unexpected archive layout in $LLAMA_TARBALL"
  ok "unpacked llama.cpp $LLAMA_BUILD ($FLAVOR)"
fi

# ---------------------------------------------------------------------------
if [[ "$DEVICE" == gpu && "$OS" == windows ]]; then
  # Always use the CUDA runtime next to the binaries, never a system-wide CUDA toolkit.
  info "Checking CUDA runtime libraries"
  if compgen -G "$target/cudart64_*.dll" >/dev/null && compgen -G "$target/cublas64_*.dll" >/dev/null; then
    ok "found: $(cd "$target" && ls cudart64_*.dll | head -1)"
  else
    info "Installing the CUDA ${FLAVOR#win-cuda-} runtime next to the llama.cpp binaries"
    fetch "$CUDART_ARCHIVE" "$CUDART_ARCHIVE_SHA256" "$WORK"
    unpack "$WORK/$CUDART_ARCHIVE" "$WORK/cudart"
    find "$WORK/cudart" -name '*.dll' -exec cp {} "$target/" \;
    compgen -G "$target/cudart64_*.dll" >/dev/null || die "no cudart64_*.dll in $CUDART_ARCHIVE"
    ok "CUDA ${FLAVOR#win-cuda-} runtime installed"
  fi
elif [[ "$DEVICE" == gpu ]]; then
  info "Checking CUDA 12 runtime libraries"
  missing=$(missing_libs "$target/libggml-cuda.so")
  if grep -q '^libcuda\.so' <<<"$missing"; then
    die "libcuda.so.1 (part of the NVIDIA driver) cannot be found: reinstall the driver"
  fi
  if [[ -n "$missing" ]]; then
    warn "not found: $(tr '\n' ' ' <<<"$missing")"
    info "Installing the CUDA 12.8 runtime next to the llama.cpp binaries"
    fetch "$CUDART_ARCHIVE" "$CUDART_ARCHIVE_SHA256" "$WORK"
    mkdir "$WORK/cudart"
    tar -xzf "$WORK/$CUDART_ARCHIVE" -C "$WORK/cudart"
    find "$WORK/cudart" -name '*.so*' -exec cp -P {} "$target/" \;
    missing=$(missing_libs "$target/libggml-cuda.so")
    [[ -z "$missing" ]] || die "still missing after installing the CUDA runtime: $(tr '\n' ' ' <<<"$missing")"
    ok "CUDA 12.8 runtime installed"
  else
    ok "found: $(ldd "$target/libggml-cuda.so" | awk '/libcudart/ {print $3}')"
  fi
elif [[ "$OS" == linux ]]; then
  info "Checking system libraries"
  # The CPU backends (libggml-cpu-<variant>.so) are loaded at run time, so check them too.
  missing=$(missing_libs "$target/llama-server" "$target"/libggml-cpu*.so)
  [[ -z "$missing" ]] || die "not found: $(tr '\n' ' ' <<<"$missing")
         install them with your package manager, e.g. on Debian/Ubuntu: sudo apt install libgomp1 libssl3"
  ok "all libraries found"
fi
# (The Windows CPU build bundles its OpenMP runtime; running it below checks the rest.)

# ---------------------------------------------------------------------------
if (( staged )); then
  echo "$STAMP" > "$target/$STAMP_FILE"
  if [[ -e "$INSTALL_DIR" ]]; then
    mv "$INSTALL_DIR" "$WORK/previous" \
      || die "could not replace ${INSTALL_DIR#"$ROOT"/}: is server/main.py or llama-server still running?"
  fi
  mv "$target" "$INSTALL_DIR"
fi
[[ "$OS" == windows ]] || ln -sfn "llama-$LLAMA_BUILD-$FLAVOR" "$LINK"

if [[ "$DEVICE" == gpu ]]; then
  info "Verifying llama.cpp sees the GPU"
  "$LINK/$SERVER_EXE" --version 2>&1 | tr -d '\r' | awk '/^version/ {print "  " $0}'
  devices=$("$LINK/$SERVER_EXE" --list-devices 2>&1 | tr -d '\r') || true
  grep -q 'CUDA0' <<<"$devices" || { printf '%s\n' "$devices" >&2; die "llama.cpp did not detect a CUDA device"; }
  grep 'CUDA[0-9]' <<<"$devices" | sed 's/^ */  /'
else
  info "Verifying llama.cpp runs on this CPU"
  version=$("$LINK/$SERVER_EXE" --version 2>&1) \
    || { printf '%s\n' "$version" >&2; die "llama-server failed to run on this machine"; }
  version=${version//$'\r'/}
  awk '/^version/ {print "  " $0}' <<<"$version"
  backend=$(grep -oE '(lib)?ggml-cpu[^ ]*\.(so|dll)' <<<"$version" | head -1 || true)
  ok "llama-server runs${backend:+ (CPU backend ${backend})}"
fi

# main.py uses the backend and model set up last unless LLM_DEVICE / LLM_MODEL say otherwise.
echo "$DEVICE" > "$LLAMA_DIR/device"
echo "$MODEL" > "$LLAMA_DIR/model"

info "Done: llama.cpp ($FLAVOR) is installed in ${LINK#"$ROOT"/}; main.py now defaults to $MODEL_NAME on the $DEVICE"
if (( ! model_present )); then
  if [[ "$OS" == windows ]]; then VENV_BIN=".venv/Scripts"; else VENV_BIN=".venv/bin"; fi
  cat <<EOF

Next, download $MODEL_NAME ($MODEL_SIZE):
  $PYTHON -m venv .venv && $VENV_BIN/pip install -r requirements.txt
  $VENV_BIN/hf $MODEL_DOWNLOAD
EOF
fi
