#!/bin/bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$PROJECT_DIR"

finish() {
  local status=${1:-$?}
  printf '\n'
  if [[ "$status" -eq 0 ]]; then
    read -r -p "원격 Ubuntu 명령이 끝났습니다. Return을 누르면 창이 닫힙니다. " _ || true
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

pull_chat_checkpoint() {
  local remote_info decision stage
  if ssh -S "$socket_dir/control" "$REMOTE_TARGET" "pgrep -f '[t]rain_po3_chat.py' >/dev/null"; then
    echo "Chat training is active. Stop it before syncing." >&2
    exit 1
  fi
  remote_info=$(ssh -S "$socket_dir/control" "$REMOTE_TARGET" \
    'cd ~/PROJECT_PO3 && python3 - describe runs/po3-chat' < chat_sync.py)
  decision=$(python3 chat_sync.py compare runs/po3-chat --source "$remote_info")
  if [[ "$decision" == install ]]; then
    stage=$(mktemp -d runs/chat-incoming.XXXXXXXX)
    rsync -av "$REMOTE_TARGET:PROJECT_PO3/runs/po3-chat/" "$stage/"
    python3 chat_sync.py install runs/po3-chat --stage "$stage" --source "$remote_info"
  fi
  printf 'Checkpoint sync: %s\n' "$decision"
}

# Parse the entire workflow before attaching to a long-running tmux session.
main() {
printf '학습 단계를 선택하세요.\n'
printf '1) 대화 모델 이어 학습\n'
printf '2) 코드 어댑터 학습\n'
printf '3) 종료된 대화 학습 결과만 Mac으로 가져오기\n'
read -r -p '선택 [1/2/3]: ' stage_choice
case "$stage_choice" in
  1)
    STAGE="chat"
    SESSION="po3-chat-cpu"
    RUNNER="train_chat_ubuntu_cpu.sh"
    ;;
  2)
    STAGE="code"
    SESSION="po3-code-cpu"
    RUNNER="train_code_adapter_ubuntu_cpu.sh"
    ;;
  3)
    STAGE="sync"
    ;;
  *)
    printf '1, 2 또는 3를 선택하세요.\n' >&2
    exit 1
    ;;
esac

REMOTE_TARGET="${PO3_SSH_TARGET:-}"
if [[ -z "$REMOTE_TARGET" ]]; then
  read -r -p 'Ubuntu SSH target (예: user@ubuntu-tailscale-name): ' REMOTE_TARGET
fi
if [[ -z "$REMOTE_TARGET" || "$REMOTE_TARGET" == -* || "$REMOTE_TARGET" == *[[:space:]]* ]]; then
  printf 'Enter a valid SSH host or user@host (no spaces or leading dash).\n' >&2
  exit 1
fi
SSH_OPTIONS=(-fN -M)
if [[ -f "$HOME/.ssh/po3_remote_ed25519" ]]; then
  SSH_OPTIONS+=(-i "$HOME/.ssh/po3_remote_ed25519")
fi
socket_dir="$(mktemp -d /tmp/po3-ssh.XXXXXXXX)"
close_connection() {
  ssh -S "$socket_dir/control" -O exit "$REMOTE_TARGET" 2>/dev/null || true
  rmdir "$socket_dir" 2>/dev/null || true
  finish "$1"
}
trap 'status=$?; close_connection "$status"' EXIT
export RSYNC_RSH="ssh -S $socket_dir/control"
if ! ssh -S "$socket_dir/control" "${SSH_OPTIONS[@]}" "$REMOTE_TARGET"; then
  printf 'SSH connection failed. Check Tailscale/Wi-Fi and the Ubuntu SSH service.\n' >&2
  exit 1
fi
if [[ "$STAGE" == sync ]]; then
  pull_chat_checkpoint
  return
fi
if ! ssh -S "$socket_dir/control" "$REMOTE_TARGET" 'command -v tmux >/dev/null 2>&1'; then
  printf 'Install tmux on Ubuntu first: sudo apt update && sudo apt install -y tmux\n' >&2
  exit 1
fi

if ssh -S "$socket_dir/control" "$REMOTE_TARGET" "tmux has-session -t '$SESSION' 2>/dev/null"; then
  printf 'Reattaching to the existing Ubuntu %s training session.\n' "$STAGE"
elif ssh -S "$socket_dir/control" "$REMOTE_TARGET" \
  'tmux has-session -t po3-chat-cpu 2>/dev/null || tmux has-session -t po3-code-cpu 2>/dev/null'; then
  printf 'Another Ubuntu training session is active. Stop it or reconnect to that session first.\n' >&2
  exit 1
elif ssh -S "$socket_dir/control" "$REMOTE_TARGET" \
  "pgrep -f '[t]rain_po3_chat.py|[t]rain_po3_code_adapter.py' >/dev/null 2>&1"; then
  printf 'A training process is active outside tmux; refusing to overwrite its files.\n' >&2
  exit 1
else
  if [[ "$STAGE" == "chat" ]]; then
    DATA_DIR="$PROJECT_DIR/data/po3-chat-corpus"
    MODEL_DIR="$PROJECT_DIR/runs/po3-chat"
    for file in \
      "$DATA_DIR/train.jsonl" \
      "$DATA_DIR/validation.jsonl" \
      "$DATA_DIR/dataset_summary.json" \
      "$MODEL_DIR/config.json" \
      "$MODEL_DIR/tokenizer.json" \
      "$MODEL_DIR/model.safetensors"; do
      if [[ ! -f "$file" ]]; then
        printf 'Mac is missing a required chat corpus/checkpoint file: %s\n' "$file" >&2
        printf 'Stop current training cleanly and sync the latest checkpoint to the Mac first.\n' >&2
        exit 1
      fi
    done
  else
    DATA_DIR="$PROJECT_DIR/data/po3-code-official"
    MODEL_DIR="$PROJECT_DIR/runs/po3-chat"
    for file in \
      "$DATA_DIR/.metadata/manifest.jsonl" \
      "$MODEL_DIR/config.json" \
      "$MODEL_DIR/tokenizer.json" \
      "$MODEL_DIR/model.safetensors"; do
      if [[ ! -f "$file" ]]; then
        printf 'Mac is missing a required code corpus/chat checkpoint file: %s\n' "$file" >&2
        exit 1
      fi
    done
  fi

  printf 'Sending training code to Ubuntu; existing remote data and checkpoints are preserved.\n'
  ssh -S "$socket_dir/control" "$REMOTE_TARGET" 'mkdir -p ~/PROJECT_PO3/data ~/PROJECT_PO3/runs ~/PROJECT_PO3/tests'
  rsync -av \
    "$PROJECT_DIR/chat_sync.py" \
    "$PROJECT_DIR/po3_chat_data.py" \
    "$PROJECT_DIR/po3_training_data.py" \
    "$PROJECT_DIR/po3_torch_model.py" \
    "$PROJECT_DIR/po3_code_adapter.py" \
    "$PROJECT_DIR/prepare_po3_chat_data.py" \
    "$PROJECT_DIR/train_po3_chat.py" \
    "$PROJECT_DIR/train_po3_code_adapter.py" \
    "$PROJECT_DIR/generate_po3_chat.py" \
    "$PROJECT_DIR/generate_po3_code.py" \
    "$PROJECT_DIR/requirements-wsl.txt" \
    "$PROJECT_DIR/setup_ubuntu_cpu.sh" \
    "$PROJECT_DIR/train_chat_ubuntu_cpu.sh" \
    "$PROJECT_DIR/train_code_adapter_ubuntu_cpu.sh" \
    "$REMOTE_TARGET:PROJECT_PO3/"
  rsync -av \
    "$PROJECT_DIR/tests/test_po3_chat.py" \
    "$PROJECT_DIR/tests/test_po3_code_adapter.py" \
    "$REMOTE_TARGET:PROJECT_PO3/tests/"

  if [[ "$STAGE" == "chat" ]]; then
    if ssh -S "$socket_dir/control" "$REMOTE_TARGET" \
      'test -f ~/PROJECT_PO3/data/po3-chat-corpus/train.jsonl && test -f ~/PROJECT_PO3/data/po3-chat-corpus/validation.jsonl && test -f ~/PROJECT_PO3/data/po3-chat-corpus/dataset_summary.json'; then
      printf 'Using the existing Ubuntu chat corpus.\n'
    elif ssh -S "$socket_dir/control" "$REMOTE_TARGET" 'test -d ~/PROJECT_PO3/data/po3-chat-corpus'; then
      printf 'The Ubuntu chat corpus directory exists but is incomplete; preserving it and stopping.\n' >&2
      exit 1
    else
      rsync -av "$PROJECT_DIR/data/po3-chat-corpus/" \
        "$REMOTE_TARGET:PROJECT_PO3/data/po3-chat-corpus/"
    fi
  else
    rsync -av --delay-updates "$DATA_DIR/" \
      "$REMOTE_TARGET:PROJECT_PO3/data/po3-code-official/"
  fi

  local_info=$(python3 chat_sync.py describe "$MODEL_DIR")
  remote_info=$(ssh -S "$socket_dir/control" "$REMOTE_TARGET" \
    'cd ~/PROJECT_PO3 && python3 chat_sync.py describe runs/po3-chat')
  printf 'Mac %s\nUbuntu %s\n' "$local_info" "$remote_info"
  # compare returns keep when the Mac holds the newer checkpoint.
  if [[ "$remote_info" == null ]]; then
    decision=keep
  else
    decision=$(python3 chat_sync.py compare "$MODEL_DIR" --source "$remote_info")
  fi
  if [[ "$decision" == keep ]]; then
    stage=$(ssh -S "$socket_dir/control" "$REMOTE_TARGET" \
      'cd ~/PROJECT_PO3 && mktemp -d runs/chat-incoming.XXXXXXXX')
    rsync -av "$MODEL_DIR/" "$REMOTE_TARGET:PROJECT_PO3/$stage/"
    ssh -S "$socket_dir/control" "$REMOTE_TARGET" \
      "cd ~/PROJECT_PO3 && python3 chat_sync.py install runs/po3-chat --stage '$stage' --source '$local_info'"
  fi

  if ! ssh -S "$socket_dir/control" "$REMOTE_TARGET" 'test -f ~/PROJECT_PO3/.venv-cpu/.po3_cpu_ready'; then
    printf '\nSetting up CPU-only PyTorch on Ubuntu; this may take a while.\n'
    ssh -S "$socket_dir/control" -t "$REMOTE_TARGET" 'cd ~/PROJECT_PO3 && bash setup_ubuntu_cpu.sh'
  fi
  ssh -S "$socket_dir/control" "$REMOTE_TARGET" \
    'cd ~/PROJECT_PO3 && .venv-cpu/bin/python -m unittest discover -s tests -p "test_po3_chat.py" -v'
  ssh -S "$socket_dir/control" "$REMOTE_TARGET" \
    'cd ~/PROJECT_PO3 && .venv-cpu/bin/python -m unittest discover -s tests -p "test_po3_code_adapter.py" -v'
  printf '\nUbuntu will run %s training on its CPU. This Mac will display the attached log.\n' \
    "$STAGE"
  ssh -S "$socket_dir/control" "$REMOTE_TARGET" \
    "cd ~/PROJECT_PO3 && tmux new-session -d -s '$SESSION' 'bash $RUNNER'"
fi

printf 'Detach without stopping the Ubuntu process: Ctrl+B, then D.\n'
printf 'Stop safely and save: Ctrl+C in the training session.\n'
set +e
ssh -S "$socket_dir/control" -t "$REMOTE_TARGET" "tmux attach-session -t '$SESSION'"
attach_status=$?
set -e

if ssh -S "$socket_dir/control" "$REMOTE_TARGET" "tmux has-session -t '$SESSION' 2>/dev/null"; then
  printf '\nTraining is still running on Ubuntu. Re-run this command and choose the same stage to reconnect.\n'
  exit 0
fi
if [[ "$STAGE" == "chat" ]]; then
  printf '\nCopying the stopped chat checkpoint from Ubuntu back to the Mac.\n'
  pull_chat_checkpoint
else
  printf '\nCopying the stopped code adapter from Ubuntu back to the Mac.\n'
  mkdir -p "$PROJECT_DIR/runs/po3-code-adapter"
  rsync -av "$REMOTE_TARGET:PROJECT_PO3/runs/po3-code-adapter/" \
    "$PROJECT_DIR/runs/po3-code-adapter/"
fi

if [[ "$attach_status" -ne 0 && "$attach_status" -ne 130 ]]; then
  printf 'The SSH/tmux attach command exited with status %s.\n' \
    "$attach_status" >&2
  exit "$attach_status"
fi
}
main "$@"
