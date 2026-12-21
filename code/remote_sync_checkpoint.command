#!/bin/bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$PROJECT_DIR"

finish() {
  local status=$?
  printf '\n'
  if [[ "$status" -eq 0 ]]; then
    read -r -p "복사가 끝났습니다. Return을 누르면 창이 닫힙니다. " _ || true
  else
    read -r -p "오류가 발생했습니다. 위 내용을 확인하고 Return을 누르세요. " _ || true
  fi
  exit "$status"
}
trap finish EXIT

if ! command -v ssh >/dev/null 2>&1 || ! command -v rsync >/dev/null 2>&1; then
  printf 'This command needs the macOS ssh and rsync commands.\n' >&2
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
if ssh "$REMOTE_TARGET" "pgrep -f '[t]rain_po3_torch.py' >/dev/null 2>&1"; then
  printf 'Remote training is active. Stop it before copying a consistent checkpoint.\n' >&2
  exit 1
fi

rsync -av "$REMOTE_TARGET:PROJECT_PO3/runs/po3-84m/" \
  "$PROJECT_DIR/runs/po3-84m/"
printf 'Checkpoint copied. Run model_test.command to test it on the Mac.\n'
