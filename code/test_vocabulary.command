#!/bin/bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$PROJECT_DIR"

finish() {
  local status=$?
  printf '\n'
  if [[ "$status" -eq 0 ]]; then
    read -r -p "어휘 테스트가 끝났습니다. Return을 누르면 창이 닫힙니다. " _ || true
  else
    read -r -p "어휘 테스트가 중단되었습니다. 위 내용을 확인하고 Return을 누르세요. " _ || true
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
if ssh "$REMOTE_TARGET" 'tmux has-session -t po3-chat 2>/dev/null'; then
  printf 'Stop or detach from active training before evaluating the checkpoint.\n' >&2
  exit 1
fi
if ! ssh "$REMOTE_TARGET" 'test -f ~/PROJECT_PO3/runs/po3-chat/model.safetensors'; then
  printf 'No chat checkpoint is present on WSL. Train the chat stage first.\n' >&2
  exit 1
fi

run_prompt() {
  local label="$1"
  local prompt="$2"
  printf '\n===== %s =====\n' "$label"
  ssh "$REMOTE_TARGET" \
    "cd ~/PROJECT_PO3 && .venv-torch/bin/python generate_po3_chat.py --model-dir runs/po3-chat --device cuda --max-new-tokens 120 --temperature 0 --top-k 0 --prompt '$prompt'"
  printf '\n'
}

run_prompt "한국어: 뜻과 활용" \
  "성실하다의 뜻을 쉬운 한국어로 설명하고, 유의어와 반의어를 하나씩 제시한 뒤 자연스러운 예문을 만들어 줘."
run_prompt "한국어: 비슷한 단어의 차이" \
  "효율과 효과의 뜻이 어떻게 다른지 간단히 설명하고, 각 단어를 올바르게 쓴 예문을 하나씩 만들어 줘."
run_prompt "영어: 뜻과 활용" \
  "Explain the meaning of curious in simple English, give one synonym and one antonym, and use it in a natural sentence."
run_prompt "영어: 단어 구별" \
  "Explain the difference between affect and effect, then write one correct example sentence for each word."

printf '\n이 테스트는 어휘 생성 예시를 보여줍니다. 정답의 정확성과 안전성은 직접 검토하세요.\n'
