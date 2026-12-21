#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$PROJECT_DIR"

if [[ "$(uname -s)" != "Linux" ]]; then
  printf 'Run this setup on Ubuntu or another Linux distribution.\n' >&2
  exit 1
fi
if ! command -v tmux >/dev/null 2>&1; then
  printf 'Install tmux first (on Ubuntu: sudo apt install tmux).\n' >&2
  exit 1
fi
if ! command -v python3 >/dev/null 2>&1; then
  printf 'Install Python 3, venv, and pip first (for Ubuntu: sudo apt install python3 python3-venv python3-pip).\n' >&2
  exit 1
fi
if ! python3 -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)'; then
  printf 'Python 3.10 or newer is required.\n' >&2
  exit 1
fi

VENV="$PROJECT_DIR/.venv-cpu"
if [[ ! -x "$VENV/bin/python" ]]; then
  python3 -m venv "$VENV"
fi

"$VENV/bin/python" -m pip install --upgrade pip
"$VENV/bin/python" -m pip install \
  torch \
  --index-url https://download.pytorch.org/whl/cpu
"$VENV/bin/python" -m pip install -r "$PROJECT_DIR/requirements-wsl.txt"
"$VENV/bin/python" - <<'PY'
import torch

if torch.cuda.is_available():
    print("CUDA is available, but this setup intentionally uses CPU-only PyTorch.")
print("PyTorch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
print("CPU threads:", torch.get_num_threads())
PY

touch "$VENV/.po3_cpu_ready"
printf '\nUbuntu CPU environment is ready. The GTX 750 will not be used by this environment.\n'
