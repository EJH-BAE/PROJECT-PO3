#!/bin/bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$PROJECT_DIR"

finish() {
  local status=$?
  printf '\n'
  if [[ "${PO3_NO_PAUSE:-0}" != "1" ]]; then
    if [[ "$status" -eq 0 || "$status" -eq 130 ]]; then
      read -r -p "대화 학습이 종료되었습니다. Return을 누르면 창이 닫힙니다. " _ || true
    else
      read -r -p "오류가 발생했습니다. 위 내용을 확인하고 Return을 누르세요. " _ || true
    fi
  fi
  exit "$status"
}
trap finish EXIT

DATA_DIR="$PROJECT_DIR/data/po3-chat-corpus"
MODEL_DIR="$PROJECT_DIR/runs/po3-chat"
for file in \
  "$DATA_DIR/train.jsonl" \
  "$DATA_DIR/validation.jsonl" \
  "$DATA_DIR/dataset_summary.json" \
  "$DATA_DIR/ATTRIBUTION.txt"; do
  if [[ ! -f "$file" ]]; then
    printf 'Required chat data is missing: %s\n' "$file" >&2
    printf 'Run conversation_train.command to prepare the approved corpus first.\n' >&2
    exit 1
  fi
done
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
if ! ssh "$REMOTE_TARGET" 'true'; then
  printf 'SSH connection failed. Check Tailscale, the WSL SSH service, and SSH key login.\n' >&2
  exit 1
fi
if ! ssh "$REMOTE_TARGET" 'tmux has-session -t po3-chat 2>/dev/null'; then
  if ssh "$REMOTE_TARGET" "pgrep -f '[t]rain_po3_chat.py|[t]rain_po3_torch.py' >/dev/null 2>&1"; then
    printf 'A training process is active on WSL; refusing to overwrite its files.\n' >&2
    exit 1
  fi

  printf 'Transferring the approved chat corpus and chat-stage training code.\n'
  ssh "$REMOTE_TARGET" 'mkdir -p ~/PROJECT_PO3/data ~/PROJECT_PO3/runs ~/PROJECT_PO3/tests'
  rsync -av \
    "$PROJECT_DIR/po3_chat_data.py" \
    "$PROJECT_DIR/prepare_po3_chat_data.py" \
    "$PROJECT_DIR/po3_torch_model.py" \
    "$PROJECT_DIR/train_po3_chat.py" \
    "$PROJECT_DIR/generate_po3_chat.py" \
    "$PROJECT_DIR/requirements-wsl.txt" \
    "$PROJECT_DIR/setup_torch_wsl.sh" \
    "$PROJECT_DIR/run_remote_chat_train_session.sh" \
    "$PROJECT_DIR/start_remote_chat_train.sh" \
    "$REMOTE_TARGET:PROJECT_PO3/"
  rsync -av "$PROJECT_DIR/tests/test_po3_chat.py" "$REMOTE_TARGET:PROJECT_PO3/tests/"
  rsync -av "$DATA_DIR/" "$REMOTE_TARGET:PROJECT_PO3/data/po3-chat-corpus/"

  if ! ssh "$REMOTE_TARGET" 'test -f ~/PROJECT_PO3/.venv-torch/.po3_cuda_ready'; then
    printf '\nSetting up PyTorch/CUDA in WSL; this may take a while.\n'
    ssh -t "$REMOTE_TARGET" 'cd ~/PROJECT_PO3 && bash setup_torch_wsl.sh'
  fi
  ssh "$REMOTE_TARGET" \
    'cd ~/PROJECT_PO3 && .venv-torch/bin/python -m unittest discover -s tests -p "test_po3_chat.py" -v'
else
  printf 'An existing WSL chat session was found; reconnecting without overwriting its files.\n'
fi

printf '\nStarting fresh chat-stage training on WSL Remote Server.\n'
set +e
ssh -t "$REMOTE_TARGET" 'cd ~/PROJECT_PO3 && bash start_remote_chat_train.sh'
remote_status=$?
set -e

if ssh "$REMOTE_TARGET" 'tmux has-session -t po3-chat 2>/dev/null'; then
  printf '\nChat training remains active on WSL. Re-run this command to reconnect.\n'
  exit 0
fi
if [[ "$remote_status" -ne 0 && "$remote_status" -ne 130 ]]; then
  printf 'Remote chat training exited with status %s; checkpoint was not copied back.\n' \
    "$remote_status" >&2
  exit "$remote_status"
fi
if ssh "$REMOTE_TARGET" 'test -f ~/PROJECT_PO3/runs/po3-chat/model.safetensors'; then
  mkdir -p "$MODEL_DIR"
  rsync -av "$REMOTE_TARGET:PROJECT_PO3/runs/po3-chat/" "$MODEL_DIR/"
  printf 'Chat checkpoint copied back to %s.\n' "$MODEL_DIR"
fi
