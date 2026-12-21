#!/bin/bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$PROJECT_DIR"

finish() {
  local status=$?
  printf '\n'
  if [[ "$status" -eq 0 ]]; then
    read -r -p "테스트가 끝났습니다. Return을 누르면 창이 닫힙니다. " _ || true
  else
    read -r -p "테스트가 중단되었습니다. 위 내용을 확인하고 Return을 누르세요. " _ || true
  fi
  exit "$status"
}
trap finish EXIT

PYTHON="$PROJECT_DIR/.venv/bin/python"
DATA_DIR="$PROJECT_DIR/data/po3-84m-corpus"
MODEL_DIR="$PROJECT_DIR/runs/po3-84m"

if [[ ! -x "$PYTHON" ]]; then
  printf '먼저 setup.command를 실행하세요.\n' >&2
  exit 1
fi
if [[ ! -d "$DATA_DIR" || ! -f "$MODEL_DIR/model.safetensors" ]]; then
  printf '학습 데이터 또는 모델 체크포인트를 찾을 수 없습니다.\n' >&2
  exit 1
fi
if pgrep -f '[t]rain_po3.py' >/dev/null 2>&1; then
  printf '학습 프로세스가 실행 중입니다. 학습이 끝난 뒤 다시 테스트하세요.\n' >&2
  exit 1
fi

run_prompt() {
  local label="$1"
  local prompt="$2"
  printf '\n===== %s =====\nPrompt:\n%s\n\nContinuation:\n' "$label" "$prompt"
  "$PYTHON" "$PROJECT_DIR/generate_po3.py" \
    --model-dir "$MODEL_DIR" \
    --prompt "$prompt" \
    --max-new-tokens 64 \
    --temperature 0 \
    --top-k 0
  printf '\n'
}

run_prompt "간단한 함수" $'def add(a, b):\n    return'
run_prompt "재귀 함수" "def factorial(n):"
run_prompt "클래스" $'class Stack:\n    def __init__(self):'

printf '\n출력이 반복적이거나 유효하지 않으면 추가 학습을 선택하세요.\n'
read -r -p '같은 데이터로 200,000회 더 학습할까요? [y/N] ' train_more
case "$train_more" in
  y|Y|yes|YES)
    "$PYTHON" "$PROJECT_DIR/train_po3.py" \
      --data-dir "$DATA_DIR" \
      --iterations 200000 \
      --output-dir "$MODEL_DIR" \
      --resume
    ;;
  *)
    printf '추가 학습은 실행하지 않았습니다.\n'
    ;;
esac
