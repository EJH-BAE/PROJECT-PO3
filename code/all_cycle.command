#!/bin/bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$PROJECT_DIR"

finish() {
  local status=$?
  printf '\n'
  if [[ "$status" -eq 0 ]]; then
    read -r -p "전체 과정이 끝났습니다. Return을 누르면 창이 닫힙니다. " _ || true
  else
    read -r -p "전체 과정이 중단되었습니다. 위 내용을 확인하고 Return을 누르세요. " _ || true
  fi
  exit "$status"
}
trap finish EXIT

printf '\n[1/3] 의존성 설치\n'
PO3_NO_PAUSE=1 "$PROJECT_DIR/setup.command"

printf '\n[2/3] 데이터 준비\n'
PO3_NO_PAUSE=1 "$PROJECT_DIR/prepare_data.command"

printf '\n[3/3] 모델 학습\n'
PO3_NO_PAUSE=1 "$PROJECT_DIR/train_model.command"

printf '\n모든 단계가 완료되었습니다.\n'
