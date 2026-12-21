#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$PROJECT_DIR"

if ! command -v tmux >/dev/null 2>&1; then
  printf 'Install tmux in WSL first: sudo apt-get install tmux\n' >&2
  exit 1
fi
if tmux has-session -t po3-84m 2>/dev/null; then
  printf 'The code-training tmux session is active; stop it before using the GPU for chat training.\n' >&2
  exit 1
fi
if pgrep -f '[t]rain_po3_torch.py' >/dev/null 2>&1; then
  printf 'A code-training process is active; stop it before using the GPU for chat training.\n' >&2
  exit 1
fi

SESSION="po3-chat"
if tmux has-session -t "$SESSION" 2>/dev/null; then
  printf 'Reattaching to the existing %s training session.\n' "$SESSION"
else
  tmux new-session -d -s "$SESSION" "$PROJECT_DIR/run_remote_chat_train_session.sh"
  printf 'Started the %s training session.\n' "$SESSION"
fi
printf 'Detach without stopping training: Ctrl+B, then D.\n'
printf 'Stop training: Ctrl+C, then Return to save and close the session.\n'
exec tmux attach-session -t "$SESSION"
