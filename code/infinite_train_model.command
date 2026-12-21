#!/bin/bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$PROJECT_DIR"

finish() {
  local status=$?
  printf '\n'
  if [[ "$status" -eq 0 || "$status" -eq 130 ]]; then
    read -r -p "학습을 종료했습니다. Return을 누르면 창이 닫힙니다. " _ || true
  else
    read -r -p "오류가 발생했습니다. 위 내용을 확인하고 Return을 누르세요. " _ || true
  fi
  exit "$status"
}
trap finish EXIT

PYTHON="$PROJECT_DIR/.venv/bin/python"
DATA_DIR="$PROJECT_DIR/data/po3-84m-expanded-corpus"
MODEL_DIR="$PROJECT_DIR/runs/po3-84m-expanded"

if [[ ! -x "$PYTHON" ]]; then
  printf '먼저 setup.command를 실행해 의존성을 설치하세요.\n' >&2
  exit 1
fi
if pgrep -f '[t]rain_po3.py' >/dev/null 2>&1; then
  printf '이미 학습 프로세스가 실행 중입니다. 중복 실행을 막기 위해 종료합니다.\n' >&2
  exit 1
fi

printf 'STEP 1: Hugging Face 연결 확인\n'
"$PYTHON" -c 'from huggingface_hub import HfApi; info = HfApi().dataset_info("codeparrot/github-code"); print(f"Hugging Face Hub 연결 성공: {info.id}")'
printf '훈련 설정: 목표 약 84.2M 파라미터, 데이터 최대 1024 MiB, 문맥 길이 1024.\n'
printf '8GB 통합 메모리에서는 메모리 압박/OOM이 발생할 수 있습니다.\n'

if [[ -f "$DATA_DIR/.metadata/datasets.txt" ]]; then
  printf '\n'
  cat "$DATA_DIR/.metadata/datasets.txt"
  "$PYTHON" -c 'import json, pathlib, sys; p = pathlib.Path(sys.argv[1]) / ".metadata" / "selection.json"; data = json.loads(p.read_text(encoding="utf-8")); count = len(data.get("datasets", [])); print(f"실제 사용 데이터셋: {count}개"); sys.exit(0 if 4 <= count <= 7 else 1)' "$DATA_DIR" || {
    printf '재사용할 코퍼스에 승인 데이터셋 4~7개 기록이 없습니다.\n' >&2
    exit 1
  }
  read -r -p '이 준비된 데이터셋을 사용할까요? [Y/n] ' reuse_data
  case "$reuse_data" in
    n|N|no|NO)
      printf '기존 데이터는 보존했습니다. 코퍼스를 직접 백업한 뒤 새 경로를 지정하세요.\n' >&2
      exit 1
      ;;
  esac
elif [[ -d "$DATA_DIR" ]] && [[ -n "$(ls -A "$DATA_DIR")" ]]; then
  printf '데이터 폴더가 불완전하며 안전하게 재사용할 수 없습니다: %s\n' "$DATA_DIR" >&2
  exit 1
else
  printf '\n데이터셋 검색 및 접근 조건별 승인 절차를 시작합니다.\n'
  "$PYTHON" "$PROJECT_DIR/prepare_hf_corpus.py" \
    --interactive-workflow \
    --output-dir "$DATA_DIR" \
    --max-corpus-mib 1024 \
    --max-file-mib 1 \
    --max-samples 300000 \
    --max-scan-rows-per-language 50000 \
    --min-datasets 4
fi

printf '\nSTEP 4: 학습 설정 및 실제 사용 데이터 요약\n'
cat "$DATA_DIR/.metadata/datasets.txt"
printf '모델: 640 width, 12 layers, 10 heads, context 1024, target vocab 19072 (~84.2M parameters).\n'
printf '배치 크기: 1. 정확한 파라미터 수와 steps/epoch는 학습기가 데이터/tokenizer를 읽은 뒤 출력합니다.\n'

TRAIN_ARGS=(
  "$PROJECT_DIR/train_po3.py"
  --data-dir "$DATA_DIR"
  --iterations 100000
  --output-dir "$MODEL_DIR"
  --batch-size 1
  --context-length 1024
  --d-model 640
  --layers 12
  --heads 10
  --vocab-size 19072
  --max-corpus-mib 1024
  --infinite
  --epoch-logs \
  --log-interval 1
)

if [[ -f "$MODEL_DIR/model.safetensors" \
  && -f "$MODEL_DIR/config.json" \
  && -f "$MODEL_DIR/tokenizer.json" ]]; then
  TRAIN_ARGS+=(--resume)
else
  shopt -s nullglob dotglob
  model_files=("$MODEL_DIR"/*)
  if [[ -d "$MODEL_DIR" && ${#model_files[@]} -gt 0 ]]; then
    printf '기존 모델 폴더에 체크포인트가 없거나 불완전합니다: %s\n' "$MODEL_DIR" >&2
    printf '파일을 보존하려고 학습을 시작하지 않았습니다.\n' >&2
    exit 1
  fi
fi

printf '\nSTEP 5: 무한 학습 시작. 중지하려면 이 터미널에서 Ctrl+C를 누르세요.\n'
"$PYTHON" "${TRAIN_ARGS[@]}"
