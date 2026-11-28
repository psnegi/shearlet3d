#!/usr/bin/env bash
# One-step setup on Linux: Rust (if missing), a Python virtual environment, shearlet3d
# (with GPU support when an NVIDIA driver is present), a self-check, and the demo.
#
#   ./install.sh               # install into .venv and run the demo
#   ./install.sh --cpu         # skip GPU support even if an NVIDIA GPU is present
#   ./install.sh --no-demo     # install and check only
#   ./install.sh --venv DIR    # use another environment directory
#   ./install.sh --yes         # do not ask before installing Rust
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")"
VENV=.venv
GPU=auto
DEMO=1
YES=0
while [ $# -gt 0 ]; do
  case "$1" in
    --cpu) GPU=no ;;
    --no-demo) DEMO=0 ;;
    --venv) VENV="$2"; shift ;;
    --yes|-y) YES=1 ;;
    -h|--help) sed -n '2,10p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "unknown option: $1 (see --help)" >&2; exit 2 ;;
  esac
  shift
done

if [ -t 1 ]; then B=$'\e[1m'; G=$'\e[32m'; Y=$'\e[33m'; R=$'\e[31m'; N=$'\e[0m'; else B= G= Y= R= N=; fi
step() { printf '\n%s==> %s%s\n' "$B" "$*" "$N"; }
ok()   { printf '    %s✓%s %s\n' "$G" "$N" "$*"; }
warn() { printf '    %s!%s %s\n' "$Y" "$N" "$*"; }
die()  { printf '\n%serror:%s %s\n' "$R" "$N" "$*" >&2; exit 1; }

[ "$(uname -s)" = Linux ] || warn "this script is written for Linux; on other systems follow the manual steps in README.md"

step "Checking prerequisites"
PYTHON=""
for candidate in python3.14 python3.13 python3.12 python3.11 python3.10 python3; do
  if command -v "$candidate" >/dev/null 2>&1 &&
     "$candidate" -c 'import sys; sys.exit(sys.version_info < (3, 10))' 2>/dev/null; then
    PYTHON=$(command -v "$candidate"); break
  fi
done
[ -n "$PYTHON" ] || die "Python 3.10 or newer is required (Debian/Ubuntu: sudo apt install python3 python3-venv)"
ok "Python $("$PYTHON" -c 'import platform; print(platform.python_version())') ($PYTHON)"

command -v cc >/dev/null 2>&1 || die "a C compiler/linker is required to build the Rust extension (Debian/Ubuntu: sudo apt install build-essential)"
ok "C toolchain ($(command -v cc))"

[ -x "$HOME/.cargo/bin/cargo" ] && export PATH="$HOME/.cargo/bin:$PATH"
if ! command -v cargo >/dev/null 2>&1; then
  command -v curl >/dev/null 2>&1 || die "Rust is not installed and curl is missing; install curl or Rust (https://rustup.rs)"
  if [ "$YES" = 0 ] && [ -t 0 ]; then
    read -r -p "    Rust is not installed. Install it now with rustup into ~/.cargo? [Y/n] " answer
    case "${answer:-y}" in [Yy]*) ;; *) die "Rust is required to build shearlet3d" ;; esac
  fi
  curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal
  export PATH="$HOME/.cargo/bin:$PATH"
fi
ok "Rust $(rustc --version | cut -d' ' -f2)"

EXTRA=""
if [ "$GPU" = auto ]; then
  if [ "$(uname -m)" = x86_64 ] && command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L >/dev/null 2>&1; then
    EXTRA="[cuda12]"
    ok "NVIDIA GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1) (installing GPU support)"
  else
    ok "no usable NVIDIA GPU found (CPU only)"
  fi
else
  ok "GPU support skipped (--cpu)"
fi

step "Creating the Python environment in $VENV"
if command -v uv >/dev/null 2>&1; then
  [ -x "$VENV/bin/python" ] || uv venv -q --python "$PYTHON" "$VENV"
  INSTALL=(uv pip install --python "$VENV/bin/python")
else
  if [ ! -x "$VENV/bin/python" ]; then
    "$PYTHON" -m venv "$VENV" || die "could not create a virtual environment (Debian/Ubuntu: sudo apt install python3-venv)"
  fi
  "$VENV/bin/python" -m pip install -q --upgrade pip
  INSTALL=("$VENV/bin/python" -m pip install)
fi
ok "$VENV"

step "Building and installing shearlet3d$EXTRA (compiles the Rust core; a few minutes the first time)"
"${INSTALL[@]}" -q ".$EXTRA"
ok "installed $("$VENV/bin/python" -c 'import shearlet3d; print("shearlet3d", shearlet3d.__version__)')"

step "Self-check"
GPU_OK=$("$VENV/bin/shearlet3d" diagnostics --json | "$VENV/bin/python" -c 'import json, sys; c = json.load(sys.stdin).get("cuda") or {}; print("yes" if c.get("available") else "no")')
"$VENV/bin/python" - <<'PY'
import numpy as np, shearlet3d as sh
x = np.random.default_rng(0).standard_normal((32, 32, 32))
plan = sh.Plan(x.shape)
error = np.abs(plan.inverse(plan.forward(x)) - x).max()
assert error < 1e-9, error
print(f"    ✓ forward + inverse on the CPU reproduces the input (max error {error:.1e})")
PY
if [ -n "$EXTRA" ]; then
  if [ "$GPU_OK" = yes ]; then ok "GPU backend cuda:0 is available"
  else warn "GPU support was installed but cuda:0 is not usable; run: $VENV/bin/shearlet3d diagnostics --json"; fi
fi

if [ "$DEMO" = 1 ]; then
  step "Running the demo (synthetic 96×96×48 video, noise σ = 30)"
  BACKEND=cpu
  [ "$GPU" != no ] && [ "$GPU_OK" = yes ] && BACKEND=cuda:0
  "$VENV/bin/shearlet3d" demo --output results/demo --backend "$BACKEND" --overwrite >/dev/null
  "$VENV/bin/python" - results/demo/metrics.json <<'PY'
import json, sys
m = json.load(open(sys.argv[1]))
print(f"    ✓ PSNR {m['noisy']['volume']['psnr']:.2f} dB -> {m['denoised']['volume']['psnr']:.2f} dB "
      f"in {m['timing']['denoise_transfer_inclusive_seconds']:.2f} s on {m['transform']['backend']}")
PY
  ok "report: results/demo/report.html   animation: results/demo/comparison.gif"
fi

printf '\n%sDone.%s Activate the environment with:  source %s/bin/activate\n' "$B" "$N" "$VENV"
printf 'Then try:  python examples/quickstart.py   or   shearlet3d --help\n'
