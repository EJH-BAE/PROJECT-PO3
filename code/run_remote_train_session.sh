#!/usr/bin/env bash
set -u

PROJECT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$PROJECT_DIR"

if [[ ! -f "$PROJECT_DIR/.venv-torch/.po3_cuda_ready" ]]; then
  printf 'Missing .venv-torch. Run setup_torch_wsl.sh first.\n' >&2
  exit 1
fi

"$PROJECT_DIR/.venv-torch/bin/python" "$PROJECT_DIR/train_po3_torch.py" \
  --data-dir "$PROJECT_DIR/data/po3-84m-corpus" \
  --output-dir "$PROJECT_DIR/runs/po3-84m" \
  --resume \
  --infinite \
  --batch-size 1 \
  --context-length 1024 \
  --d-model 640 \
  --layers 12 \
  --heads 10 \
  --vocab-size 19072 \
  --max-corpus-mib 1024 \
  --precision bf16 \
  --log-interval 1
status=$?

printf '\nTraining process exited with status %s.\n' "$status"
read -r -p 'Press Return to close this training session. ' _ || true
exit "$status"
