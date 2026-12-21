#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$PROJECT_DIR"

if ! command -v tmux >/dev/null 2>&1; then
  printf 'Install tmux in WSL first: sudo apt-get install tmux\n' >&2
  exit 1
fi
for session in po3-chat po3-84m; do
  if tmux has-session -t "$session" 2>/dev/null; then
    printf 'The %s training session is active; stop it before using the GPU for code-adapter training.\n' \
      "$session" >&2
    exit 1
  fi
done
if pgrep -f '[t]rain_po3_chat.py' >/dev/null 2>&1 \
  || pgrep -f '[t]rain_po3_torch.py' >/dev/null 2>&1; then
  printf 'Another training process is active; stop it before using the GPU for code-adapter training.\n' \
    >&2
  exit 1
fi

SESSION="po3-code"
if tmux has-session -t "$SESSION" 2>/dev/null; then
  printf 'Reattaching to the existing %s training session.\n' "$SESSION"
else
  tmux new-session -d -s "$SESSION" "$PROJECT_DIR/run_remote_code_adapter_train_session.sh"
  printf 'Started the %s training session.\n' "$SESSION"
fi
printf 'Detach without stopping training: Ctrl+B, then D.\n'
printf 'Stop training: Ctrl+C, then Return to save and close the session.\n'
exec tmux attach-session -t "$SESSION"
