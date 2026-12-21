#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$PROJECT_DIR"

VENV="$PROJECT_DIR/.venv-cpu"
DATA_DIR="$PROJECT_DIR/data/po3-code-official"
BASE_DIR="$PROJECT_DIR/runs/po3-chat"
OUTPUT_DIR="$PROJECT_DIR/runs/po3-code-adapter"
THREADS="${PO3_CPU_THREADS:-6}"
STEPS="${PO3_CPU_STEPS:-10}"

if [[ ! -f "$VENV/.po3_cpu_ready" ]]; then
  printf 'Run setup_ubuntu_cpu.sh first.\n' >&2
  exit 1
fi
for file in \
  "$DATA_DIR/.metadata/manifest.jsonl" \
  "$BASE_DIR/config.json" \
  "$BASE_DIR/tokenizer.json" \
  "$BASE_DIR/model.safetensors"; do
  if [[ ! -f "$file" ]]; then
    printf 'Required code data/chat checkpoint is missing: %s\n' "$file" >&2
    exit 1
  fi
done
if ! [[ "$THREADS" =~ ^[1-9][0-9]*$ && "$STEPS" =~ ^[1-9][0-9]*$ ]]; then
  printf 'PO3_CPU_THREADS and PO3_CPU_STEPS must be positive integers.\n' >&2
  exit 1
fi

export OMP_NUM_THREADS="$THREADS"
export MKL_NUM_THREADS="$THREADS"
TRAIN_ARGS=(
  "$PROJECT_DIR/train_po3_code_adapter.py"
  --base-model-dir "$BASE_DIR"
  --data-dir "$DATA_DIR"
  --output-dir "$OUTPUT_DIR"
  --iterations "$STEPS"
  --batch-size 1
  --context-length 1024
  --adapter-layers 1
  --learning-rate 0.00005
  --max-corpus-mib 1024
  --precision fp32
  --device cpu
  --log-interval 1
)

if [[ -f "$OUTPUT_DIR/code_adapter.safetensors" \
  && -f "$OUTPUT_DIR/adapter_config.json" ]]; then
  TRAIN_ARGS+=(--resume)
elif [[ -d "$OUTPUT_DIR" ]] && [[ -n "$(ls -A "$OUTPUT_DIR")" ]]; then
  printf 'The existing adapter directory is incomplete; preserving it and stopping.\n' >&2
  exit 1
fi

printf 'CPU code-adapter run: %s steps, %s threads. Increase PO3_CPU_STEPS only after testing.\n' \
  "$STEPS" "$THREADS"
"$VENV/bin/python" "${TRAIN_ARGS[@]}"
