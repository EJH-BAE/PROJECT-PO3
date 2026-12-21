#!/bin/bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$PROJECT_DIR"

finish() {
  local status=$?
  printf '\n'
  if [[ "$status" -eq 0 ]]; then
    read -r -p "코드 어댑터 테스트가 끝났습니다. Return을 누르면 창이 닫힙니다. " _ || true
  else
    read -r -p "오류가 발생했습니다. 위 내용을 확인하고 Return을 누르세요. " _ || true
  fi
  exit "$status"
}
trap finish EXIT

if ! command -v ssh >/dev/null 2>&1; then
  printf 'This command needs the macOS ssh command.\n' >&2
  exit 1
fi
REMOTE_TARGET="${PO3_SSH_TARGET:-}"
if [[ -z "$REMOTE_TARGET" ]]; then
  read -r -p 'WSL SSH target (for example user@po3-wsl): ' REMOTE_TARGET
fi
if [[ -z "$REMOTE_TARGET" || "$REMOTE_TARGET" == -* || "$REMOTE_TARGET" == *[[:space:]]* ]]; then
  printf 'Enter a valid SSH host or user@host (no spaces or leading dash).\n' >&2
  exit 1
fi
if ssh "$REMOTE_TARGET" 'tmux has-session -t po3-code 2>/dev/null'; then
  printf 'Stop or detach from active code-adapter training before testing it.\n' >&2
  exit 1
fi
if ! ssh "$REMOTE_TARGET" \
  'test -f ~/PROJECT_PO3/runs/po3-code-adapter/adapter_config.json && test -f ~/PROJECT_PO3/runs/po3-code-adapter/code_adapter.safetensors'; then
  printf 'No trained code adapter is present on WSL. Train the adapter first.\n' >&2
  exit 1
fi
ssh -t "$REMOTE_TARGET" \
  'cd ~/PROJECT_PO3 && .venv-torch/bin/python generate_po3_code.py --base-model-dir runs/po3-chat --adapter-dir runs/po3-code-adapter --device cuda --max-new-tokens 160 --temperature 0 --top-k 0 --prompt "# Task: Write a Python function that returns the factorial of a non-negative integer. # Answer:"'
