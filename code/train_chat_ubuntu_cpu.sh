#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$PROJECT_DIR"

VENV="$PROJECT_DIR/.venv-cpu"
DATA_DIR="$PROJECT_DIR/data/po3-chat-corpus"
MODEL_DIR="$PROJECT_DIR/runs/po3-chat"
THREADS="${PO3_CPU_THREADS:-6}"
EPOCHS="${PO3_CPU_EPOCHS:-1}"

if [[ ! -f "$VENV/.po3_cpu_ready" ]]; then
  printf 'Run setup_ubuntu_cpu.sh first.\n' >&2
  exit 1
fi
for file in \
  "$DATA_DIR/train.jsonl" \
  "$DATA_DIR/validation.jsonl" \
  "$DATA_DIR/dataset_summary.json" \
  "$MODEL_DIR/config.json" \
  "$MODEL_DIR/tokenizer.json" \
  "$MODEL_DIR/model.safetensors"; do
  if [[ ! -f "$file" ]]; then
    printf 'Required chat data/checkpoint is missing: %s\n' "$file" >&2
    exit 1
  fi
done
if ! [[ "$THREADS" =~ ^[1-9][0-9]*$ && "$EPOCHS" =~ ^[1-9][0-9]*$ ]]; then
  printf 'PO3_CPU_THREADS and PO3_CPU_EPOCHS must be positive integers.\n' >&2
  exit 1
fi

export OMP_NUM_THREADS="$THREADS"
export MKL_NUM_THREADS="$THREADS"
printf 'Resuming the existing chat checkpoint on CPU: %s\n' "$MODEL_DIR"
printf 'Threads: %s; complete balanced epochs: %s; context length remains 1024.\n' \
  "$THREADS" "$EPOCHS"
printf 'CPU training can be very slow. Use tmux if you need to disconnect safely.\n'

exec "$VENV/bin/python" -u "$PROJECT_DIR/train_po3_chat.py" \
  --data-dir "$DATA_DIR" \
  --output-dir "$MODEL_DIR" \
  --resume \
  --epochs "$EPOCHS" \
  --batch-size 1 \
  --context-length 1024 \
  --d-model 640 \
  --layers 12 \
  --heads 10 \
  --vocab-size 19072 \
  --device cpu \
  --precision fp32 \
  --save-interval 500 \
  --log-interval 25
