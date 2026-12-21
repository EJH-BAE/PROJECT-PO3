#!/bin/bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "$0")" && pwd)"
REMOTE_DIR="PROJECT_PO3"

if ! command -v ssh >/dev/null 2>&1 || ! command -v tar >/dev/null 2>&1; then
  printf 'This command needs the macOS ssh and tar commands.\n' >&2
  exit 1
fi

REMOTE_TARGET="${PO3_SSH_TARGET:-}"
if [[ -z "$REMOTE_TARGET" ]]; then
  read -r -p 'Ubuntu SSH target (예: server-ejh@desktop-ejh): ' REMOTE_TARGET
fi
if [[ -z "$REMOTE_TARGET" || "$REMOTE_TARGET" == -* || "$REMOTE_TARGET" == *[[:space:]]* ]]; then
  printf 'Enter a valid SSH host or user@host (no spaces or leading dash).\n' >&2
  exit 1
fi

printf 'Uploading project source files to ~/%s/.\n' "$REMOTE_DIR"
printf 'Excluded: data, runs/checkpoints, virtual environments, credentials, and caches.\n'
printf 'This uses one SSH connection. Enter the Ubuntu password if SSH keys are not set up.\n'

set -o pipefail
tar -czf - \
  --exclude='./.git' \
  --exclude='./github_PROJECT_PO3' \
  --exclude='./data' \
  --exclude='./runs' \
  --exclude='./.venv' \
  --exclude='./.venv-*' \
  --exclude='./.cache' \
  --exclude='./.ssh' \
  --exclude='./__pycache__' \
  --exclude='./.pytest_cache' \
  --exclude='./.mypy_cache' \
  --exclude='./.DS_Store' \
  --exclude='./.env' \
  --exclude='./.env.*' \
  --exclude='*.safetensors' \
  --exclude='*.pem' \
  --exclude='*.key' \
  --exclude='*.token' \
  --exclude='*.pyc' \
  -C "$PROJECT_DIR" . \
  | ssh "$REMOTE_TARGET" \
    "mkdir -p ~/$REMOTE_DIR && tar -xzf - -C ~/$REMOTE_DIR"

printf '\nUpload complete. Verify on Ubuntu with:\n'
printf '  ls -l ~/%s/requirements-wsl.txt ~/%s/train_chat_ubuntu_cpu.sh\n' \
  "$REMOTE_DIR" "$REMOTE_DIR"
