#!/bin/bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$PROJECT_DIR"

finish() {
  local status=$?
  printf '\n'
  if [[ "$status" -eq 0 || "$status" -eq 130 ]]; then
    read -r -p "대화 단계가 종료되었습니다. Return을 누르면 창이 닫힙니다. " _ || true
  else
    read -r -p "오류가 발생했습니다. 위 내용을 확인하고 Return을 누르세요. " _ || true
  fi
  exit "$status"
}
trap finish EXIT

PYTHON="$PROJECT_DIR/.venv/bin/python"
DATA_DIR="$PROJECT_DIR/data/po3-chat-corpus"
if [[ ! -x "$PYTHON" ]]; then
  printf '먼저 setup.command를 실행해 의존성을 설치하세요.\n' >&2
  exit 1
fi
if pgrep -f '[t]rain_po3.py|[t]rain_po3_chat.py' >/dev/null 2>&1; then
  printf 'Mac에서 다른 학습이 실행 중입니다. 중복 학습을 막기 위해 종료합니다.\n' >&2
  exit 1
fi

printf 'STEP 1: Hugging Face 연결 확인\n'
"$PYTHON" -c 'from huggingface_hub import HfApi; info = HfApi().dataset_info("OpenAssistant/oasst1"); print(f"Hugging Face Hub 연결 성공: {info.id}")'
printf '새 대화 모델: 무작위 초기화, 약 84M 목표 파라미터, context 1024.\n'
printf '기존 코드 코퍼스와 체크포인트는 사용하거나 덮어쓰지 않습니다.\n'

if [[ -f "$DATA_DIR/dataset_summary.json" \
  && -f "$DATA_DIR/train.jsonl" \
  && -f "$DATA_DIR/validation.jsonl" \
  && -f "$DATA_DIR/ATTRIBUTION.txt" ]]; then
  "$PYTHON" - "$DATA_DIR/dataset_summary.json" <<'PY'
import json
import sys

summary = json.load(open(sys.argv[1], encoding="utf-8"))
print("Prepared chat corpus:")
print(f"  training conversations: {summary['train_examples']:,}")
print(f"  validation conversations: {summary['validation_examples']:,}")
print(f"  language counts: train={summary['train_languages']}, validation={summary['validation_languages']}")
print(f"  corpus size: {summary['corpus_bytes'] / (1024 * 1024):.1f} MiB")
print("  sources:")
for source in summary["datasets"].values():
    print(f"    {source['id']} ({source['license']}): {source['samples']:,} samples, {source['status']}")
PY
  read -r -p 'Reuse this already-approved corpus? [Y/n] ' reuse_data
  case "$reuse_data" in
    n|N|no|NO)
      printf '기존 대화 코퍼스를 보존했습니다. 별도 디렉터리를 사용해 다시 준비하세요.\n' >&2
      exit 1
      ;;
  esac
elif [[ -d "$DATA_DIR" ]] && [[ -n "$(ls -A "$DATA_DIR")" ]]; then
  printf '대화 코퍼스 폴더가 불완전합니다. 기존 파일을 보존하고 진행을 중단합니다: %s\n' "$DATA_DIR" >&2
  exit 1
else
  printf '\nSTEP 2-3: 데이터셋 검색, 출처별 라이선스 검토, Y/N 승인\n'
  "$PYTHON" "$PROJECT_DIR/prepare_po3_chat_data.py" \
    --interactive-workflow \
    --output-dir "$DATA_DIR" \
    --max-corpus-mib 1024 \
    --max-samples-per-source 100000 \
    --min-datasets 2
fi

printf '\nSTEP 4: 학습 설정 및 사용 데이터 요약\n'
"$PYTHON" - "$DATA_DIR/dataset_summary.json" <<'PY'
import json
import sys

summary = json.load(open(sys.argv[1], encoding="utf-8"))
print(f"Train: {summary['train_examples']:,}; validation: {summary['validation_examples']:,}")
print(f"Languages: train={summary['train_languages']}; validation={summary['validation_languages']}")
print(f"Corpus: {summary['corpus_bytes'] / (1024 * 1024):.1f} MiB")
print("Loss is applied to assistant replies/end-of-turn tokens only.")
print("Epoch windows are language-balanced between Korean and English.")
PY
printf '모델: 640 width, 12 layers, 10 heads, context 1024, target vocab 19072.\n'
printf '학습은 WSL RTX 5060에서 실행합니다. epoch validation/checkpoint가 자동 수행됩니다.\n'
printf '중지는 WSL tmux 세션에서 Ctrl+C; 체크포인트가 저장됩니다.\n'

printf '\nSTEP 5: 원격 대화 학습 시작\n'
PO3_NO_PAUSE=1 "$PROJECT_DIR/remote_chat_train.command"
