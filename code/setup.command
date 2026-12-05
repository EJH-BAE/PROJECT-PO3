#!/bin/bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$PROJECT_DIR"

finish() {
  local status=$?
  if [[ "${PO3_NO_PAUSE:-0}" != "1" ]]; then
    printf '\n'
    if [[ "$status" -eq 0 ]]; then
      read -r -p "완료되었습니다. Return을 누르면 창이 닫힙니다. " _ || true
    else
      read -r -p "오류가 발생했습니다. 위 내용을 확인하고 Return을 누르세요. " _ || true
    fi
  fi
  exit "$status"
}
trap finish EXIT

if [[ "$(uname -s)" != "Darwin" || "$(uname -m)" != "arm64" ]]; then
  printf '오류: 이 프로젝트는 Apple Silicon Mac에서 실행해야 합니다.\n' >&2
  exit 1
fi

if ! command -v python3 >/dev/null 2>&1; then
  printf '오류: Python 3.9 이상을 먼저 설치하세요.\n' >&2
  exit 1
fi

if ! python3 -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 9) else 1)'; then
  printf '오류: Python 3.9 이상이 필요합니다.\n' >&2
  exit 1
fi

printf '가상환경을 준비합니다: %s/.venv\n' "$PROJECT_DIR"
if [[ ! -x "$PROJECT_DIR/.venv/bin/python" ]]; then
  python3 -m venv "$PROJECT_DIR/.venv"
fi

"$PROJECT_DIR/.venv/bin/python" -m pip install --upgrade pip
"$PROJECT_DIR/.venv/bin/python" -m pip install -r "$PROJECT_DIR/requirements.txt"
"$PROJECT_DIR/.venv/bin/python" -c \
  'import datasets, mlx, numpy, tokenizers; import mlx.core as mx; print("MLX device:", mx.default_device())'

printf '\n의존성 설치가 끝났습니다.\n'
printf 'HF 로그인: %s/.venv/bin/hf auth login\n' "$PROJECT_DIR"
printf '다음에는 prepare_data.command를 실행하세요.\n'
