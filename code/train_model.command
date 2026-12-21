#!/bin/bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$PROJECT_DIR"

finish() {
  local status=$?
  if [[ "${PO3_NO_PAUSE:-0}" != "1" ]]; then
    printf '\n'
    if [[ "$status" -eq 0 ]]; then
      read -r -p "학습이 끝났습니다. Return을 누르면 창이 닫힙니다. " _ || true
    else
      read -r -p "오류가 발생했습니다. 위 내용을 확인하고 Return을 누르세요. " _ || true
    fi
  fi
  exit "$status"
}
trap finish EXIT

PYTHON="$PROJECT_DIR/.venv/bin/python"
DATA_DIR="$PROJECT_DIR/data/the-stack-smol-python"
MODEL_DIR="$PROJECT_DIR/runs/po3-from-scratch"

if [[ ! -x "$PYTHON" ]]; then
  printf '먼저 setup.command를 실행해 의존성을 설치하세요.\n' >&2
  exit 1
fi
if [[ ! -d "$DATA_DIR" ]]; then
  printf '데이터가 없습니다. 먼저 prepare_data.command를 실행하세요.\n' >&2
  exit 1
fi

TRAIN_ARGS=(
  "$PROJECT_DIR/train_po3.py"
  --data-dir "$DATA_DIR"
  --iterations 100000
  --output-dir "$MODEL_DIR"
)

if [[ -e "$MODEL_DIR" ]]; then
  if [[ -f "$MODEL_DIR/model.safetensors" ]]; then
    read -r -p '기존 체크포인트에서 학습을 이어갈까요? [Y/n] ' resume
    case "$resume" in
      n|N|no|NO)
        MODEL_DIR="$PROJECT_DIR/runs/po3-run-$(date '+%Y%m%d-%H%M%S')"
        TRAIN_ARGS[6]="$MODEL_DIR"
        ;;
      *)
        TRAIN_ARGS+=(--resume)
        ;;
    esac
  else
    MODEL_DIR="$PROJECT_DIR/runs/po3-run-$(date '+%Y%m%d-%H%M%S')"
    TRAIN_ARGS[6]="$MODEL_DIR"
  fi
fi

"$PYTHON" "${TRAIN_ARGS[@]}"
