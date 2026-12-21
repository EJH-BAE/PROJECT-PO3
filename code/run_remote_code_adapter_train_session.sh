#!/usr/bin/env bash
set -u

PROJECT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$PROJECT_DIR"

if [[ ! -f "$PROJECT_DIR/.venv-torch/.po3_cuda_ready" ]]; then
  printf 'Missing .venv-torch. Run setup_torch_wsl.sh first.\n' >&2
  exit 1
fi

TRAIN_ARGS=(
  "$PROJECT_DIR/train_po3_code_adapter.py"
  --base-model-dir "$PROJECT_DIR/runs/po3-chat"
  --data-dir "$PROJECT_DIR/data/po3-code-official"
  --output-dir "$PROJECT_DIR/runs/po3-code-adapter"
  --infinite
  --batch-size 1
  --context-length 1024
  --adapter-layers 1
  --learning-rate 0.00005
  --max-corpus-mib 1024
  --precision bf16
  --device cuda
  --log-interval 1
)

if [[ -f "$PROJECT_DIR/runs/po3-code-adapter/code_adapter.safetensors" \
  && -f "$PROJECT_DIR/runs/po3-code-adapter/adapter_config.json" ]]; then
  TRAIN_ARGS+=(--resume)
else
  shopt -s nullglob dotglob
  adapter_files=("$PROJECT_DIR/runs/po3-code-adapter"/*)
  if [[ -d "$PROJECT_DIR/runs/po3-code-adapter" && ${#adapter_files[@]} -gt 0 ]]; then
    printf 'The existing code-adapter output folder is incomplete; preserving it and stopping.\n' >&2
    exit 1
  fi
fi

"$PROJECT_DIR/.venv-torch/bin/python" "${TRAIN_ARGS[@]}"
status=$?

printf '\nCode-adapter training process exited with status %s.\n' "$status"
read -r -p 'Press Return to close this training session. ' _ || true
exit "$status"
