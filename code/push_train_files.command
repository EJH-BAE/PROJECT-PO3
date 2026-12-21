#!/usr/bin/env bash
# Push training/test Python files and shell commands from Mac to WSL server via rsync.
# Usage: ./push_train_files.command
# Requires: SSH key registered on WSL, Tailscale connected.

set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Read WSL target from environment or prompt interactively.
REMOTE_TARGET="${WSL_TARGET:-}"
if [[ -z "${REMOTE_TARGET}" ]]; then
    read -r -p 'WSL SSH target (for example user@po3-wsl): ' REMOTE_TARGET
fi
if [[ -z "${REMOTE_TARGET}" ]]; then
    echo "ERROR: WSL SSH target is required." >&2
    exit 1
fi

REMOTE_DIR="${WSL_REMOTE_DIR:-~/PROJECT_PO3}"

echo "=== Push training files to ${REMOTE_TARGET}:${REMOTE_DIR} ==="

# Files to push: training, data prep, generation, tests, and shell commands.
FILES=(
    po3_chat_data.py
    po3_training_data.py
    po3_torch_model.py
    po3_code_adapter.py
    train_po3_chat.py
    train_po3_code_adapter.py
    train_po3_torch.py
    generate_po3_chat.py
    generate_po3_code.py
    prepare_hf_code.py
    prepare_hf_corpus.py
    prepare_po3_chat_data.py
    requirements.txt
    requirements-wsl.txt
    conversation_train.command
    remote_chat_train.command
    remote_chat_test.command
    test_po3_chat.command
    test_vocabulary.command
    remote_code_adapter_train.command
    remote_code_adapter_test.command
    run_remote_chat_train_session.sh
    start_remote_chat_train.sh
    run_remote_code_adapter_train_session.sh
    start_remote_code_adapter_train.sh
    setup_torch_wsl.sh
)

# Create remote directory if missing.
ssh "${REMOTE_TARGET}" "mkdir -p ${REMOTE_DIR}"

# Sync files (exclude data/, runs/, .venv/, __pycache__, *.pyc).
rsync -avz --delete \
    --exclude='.venv/' \
    --exclude='__pycache__/' \
    --exclude='*.pyc' \
    --exclude='data/' \
    --exclude='runs/' \
    --exclude='.DS_Store' \
    --exclude='.env' \
    "${FILES[@]}" "${PROJECT_DIR}/" "${REMOTE_TARGET}:${REMOTE_DIR}/"

echo ""
echo "=== Push complete ==="
echo "Next on WSL:"
echo "  cd ${REMOTE_DIR}"
echo "  source .venv/bin/activate  # or setup_torch_wsl.sh"
echo "  ./remote_chat_train.command   # resume chat training"
echo "  ./remote_code_adapter_train.command  # start code adapter training"
