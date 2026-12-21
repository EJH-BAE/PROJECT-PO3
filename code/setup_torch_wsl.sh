#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$PROJECT_DIR"

if [[ "$(uname -s)" != "Linux" || ! -e /dev/dxg ]]; then
  printf 'Run this inside WSL2 with GPU support enabled; /dev/dxg was not found.\n' >&2
  exit 1
fi
if ! command -v python3 >/dev/null 2>&1; then
  printf 'Install Python 3 and python3-venv in this WSL distribution first.\n' >&2
  exit 1
fi
if ! python3 -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)'; then
  printf 'Python 3.10 or newer is required.\n' >&2
  exit 1
fi

VENV="$PROJECT_DIR/.venv-torch"
if [[ ! -x "$VENV/bin/python" ]]; then
  python3 -m venv "$VENV"
fi

"$VENV/bin/python" -m pip install --upgrade pip
"$VENV/bin/python" -m pip install \
  torch \
  --index-url https://download.pytorch.org/whl/cu128
"$VENV/bin/python" -m pip install -r "$PROJECT_DIR/requirements-wsl.txt"
"$VENV/bin/python" - <<'PY'
import torch

if not torch.cuda.is_available():
    raise SystemExit(
        "PyTorch cannot access CUDA. Check the Windows NVIDIA driver and WSL2 GPU support."
    )

print("PyTorch:", torch.__version__)
print("CUDA runtime:", torch.version.cuda)
print("GPU:", torch.cuda.get_device_name(0))
print("bfloat16 supported:", torch.cuda.is_bf16_supported())
PY

touch "$VENV/.po3_cuda_ready"
printf '\nWSL PyTorch environment is ready.\n'
