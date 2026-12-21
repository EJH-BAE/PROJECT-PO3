#!/usr/bin/env bash
set -u

PROJECT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$PROJECT_DIR"

if [[ ! -f "$PROJECT_DIR/.venv-torch/.po3_cuda_ready" ]]; then
  printf 'Missing .venv-torch. Run setup_torch_wsl.sh first.\n' >&2
  exit 1
fi
if [[ ! -f "$PROJECT_DIR/data/po3-chat-corpus/train.jsonl" \
  || ! -f "$PROJECT_DIR/data/po3-chat-corpus/validation.jsonl" ]]; then
  printf 'The transferred chat corpus is incomplete.\n' >&2
  exit 1
fi

TRAIN_ARGS=(
  "$PROJECT_DIR/train_po3_chat.py"
  --data-dir "$PROJECT_DIR/data/po3-chat-corpus"
  --output-dir "$PROJECT_DIR/runs/po3-chat"
  --infinite
  --batch-size 1
  --context-length 1024
  --d-model 640
  --layers 12
  --heads 10
  --vocab-size 19072
  --precision bf16
  --device cuda
  --log-interval 250
)

if [[ -f "$PROJECT_DIR/runs/po3-chat/model.safetensors" \
  && -f "$PROJECT_DIR/runs/po3-chat/config.json" \
  && -f "$PROJECT_DIR/runs/po3-chat/tokenizer.json" ]]; then
  TRAIN_ARGS+=(--resume)
else
  shopt -s nullglob dotglob
  model_files=("$PROJECT_DIR/runs/po3-chat"/*)
  if [[ -d "$PROJECT_DIR/runs/po3-chat" && ${#model_files[@]} -gt 0 ]]; then
    printf 'The existing chat output folder is incomplete; preserving it and stopping.\n' >&2
    exit 1
  fi
fi

"$PROJECT_DIR/.venv-torch/bin/python" "${TRAIN_ARGS[@]}"
status=$?

printf '\nChat training process exited with status %s.\n' "$status"
read -r -p 'Press Return to close this training session. ' _ || true
exit "$status"
