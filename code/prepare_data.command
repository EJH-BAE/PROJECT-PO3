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

PYTHON="$PROJECT_DIR/.venv/bin/python"
HF_CLI="$PROJECT_DIR/.venv/bin/hf"
DATA_DIR="$PROJECT_DIR/data/the-stack-smol-python"
if [[ ! -x "$PYTHON" || ! -x "$HF_CLI" ]]; then
  printf '먼저 setup.command를 실행해 의존성을 설치하세요.\n' >&2
  exit 1
fi

if [[ -d "$DATA_DIR" ]] && find "$DATA_DIR" -maxdepth 1 -type f -print -quit | grep -q .; then
  read -r -p '준비된 데이터가 이미 있습니다. 이를 다시 사용할까요? [Y/n] ' reuse
  case "$reuse" in
    n|N|no|NO)
      printf '기존 데이터는 보존했습니다. 새 데이터가 필요하면 기존 폴더를 직접 옮긴 뒤 다시 실행하세요.\n'
      exit 1
      ;;
    *)
      printf '기존 데이터 폴더를 재사용합니다: %s\n' "$DATA_DIR"
      exit 0
      ;;
  esac
fi

printf '데이터셋 이용 조건을 확인하세요:\n'
printf 'https://huggingface.co/datasets/bigcode/the-stack-smol\n'
read -r -p '조건을 읽고 동의했으며 원본 라이선스를 준수합니까? [y/N] ' consent
case "$consent" in
  y|Y|yes|YES)
    ;;
  *)
    printf '동의 확인을 받지 못해 데이터 준비를 취소했습니다.\n'
    exit 1
    ;;
esac

if ! "$HF_CLI" auth whoami >/dev/null 2>&1; then
  printf 'Hugging Face 로그인이 필요합니다.\n'
  "$HF_CLI" auth login
fi

"$PYTHON" "$PROJECT_DIR/prepare_hf_code.py" \
  --language python \
  --max-samples 10000 \
  --max-corpus-mib 256 \
  --max-file-mib 1 \
  --output-dir "$DATA_DIR" \
  --acknowledge-stack-terms
