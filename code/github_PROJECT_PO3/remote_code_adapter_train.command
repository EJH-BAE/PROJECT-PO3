#!/bin/bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$PROJECT_DIR"

finish() {
  local status=$?
  printf '\n'
  if [[ "$status" -eq 0 ]]; then
    read -r -p "코드 어댑터 학습 명령이 끝났습니다. Return을 누르면 창이 닫힙니다. " _ || true
  else
    read -r -p "오류가 발생했습니다. 위 내용을 확인하고 Return을 누르세요. " _ || true
  fi
  exit "$status"
}
trap finish EXIT

DATA_DIR="$PROJECT_DIR/data/po3-code-official"
if [[ ! -d "$DATA_DIR" || ! -f "$DATA_DIR/.metadata/manifest.jsonl" ]]; then
  printf 'The prepared, provenance-tracked code corpus is missing: %s\n' "$DATA_DIR" >&2
  exit 1
fi
if ! command -v ssh >/dev/null 2>&1 || ! command -v rsync >/dev/null 2>&1; then
  printf 'This command needs the macOS ssh and rsync commands.\n' >&2
  exit 1
fi

read -r -p '대화 학습을 끝내고 결과를 확인했나요? [y/N] ' ready
case "$ready" in
  y|Y|yes|YES) ;;
  *)
    printf '먼저 대화 학습을 완료하고 테스트하세요. 아무 파일도 전송하지 않았습니다.\n'
    exit 1
    ;;
esac

REMOTE_TARGET="${PO3_SSH_TARGET:-}"
if [[ -z "$REMOTE_TARGET" ]]; then
  read -r -p 'WSL SSH target (for example user@po3-wsl): ' REMOTE_TARGET
fi
if [[ -z "$REMOTE_TARGET" || "$REMOTE_TARGET" == -* || "$REMOTE_TARGET" == *[[:space:]]* ]]; then
  printf 'Enter a valid SSH host or user@host (no spaces or leading dash).\n' >&2
  exit 1
fi
if ! ssh "$REMOTE_TARGET" 'true'; then
  printf 'SSH connection failed. Check Tailscale, the WSL SSH service, and SSH key login.\n' >&2
  exit 1
fi
if ! ssh "$REMOTE_TARGET" \
  'test -f ~/PROJECT_PO3/runs/po3-chat/config.json && test -f ~/PROJECT_PO3/runs/po3-chat/tokenizer.json && test -f ~/PROJECT_PO3/runs/po3-chat/model.safetensors'; then
  printf 'No complete chat checkpoint exists on WSL. Finish chat training first.\n' >&2
  exit 1
fi
for session in po3-chat po3-84m po3-code; do
  if ssh "$REMOTE_TARGET" "tmux has-session -t '$session' 2>/dev/null"; then
    printf 'The remote %s training session is active; stop it before proceeding.\n' \
      "$session" >&2
    exit 1
  fi
done
if ssh "$REMOTE_TARGET" \
  "pgrep -f '[t]rain_po3_chat.py|[t]rain_po3_torch.py|[t]rain_po3_code_adapter.py' >/dev/null 2>&1"; then
  printf 'A remote training process is active; refusing to use or overwrite its files.\n' >&2
  exit 1
fi

printf 'Transferring code-adapter scripts and the prepared code corpus. The chat checkpoint remains untouched.\n'
ssh "$REMOTE_TARGET" 'mkdir -p ~/PROJECT_PO3/data ~/PROJECT_PO3/runs ~/PROJECT_PO3/tests'
rsync -av \
  "$PROJECT_DIR/po3_chat_data.py" \
  "$PROJECT_DIR/po3_training_data.py" \
  "$PROJECT_DIR/po3_torch_model.py" \
  "$PROJECT_DIR/po3_code_adapter.py" \
  "$PROJECT_DIR/train_po3_code_adapter.py" \
  "$PROJECT_DIR/generate_po3_code.py" \
  "$PROJECT_DIR/requirements-wsl.txt" \
  "$PROJECT_DIR/setup_torch_wsl.sh" \
  "$PROJECT_DIR/run_remote_code_adapter_train_session.sh" \
  "$PROJECT_DIR/start_remote_code_adapter_train.sh" \
  "$REMOTE_TARGET:PROJECT_PO3/"
rsync -av \
  "$PROJECT_DIR/tests/test_po3_code_adapter.py" \
  "$REMOTE_TARGET:PROJECT_PO3/tests/"
rsync -av "$DATA_DIR/" "$REMOTE_TARGET:PROJECT_PO3/data/po3-code-official/"

if ! ssh "$REMOTE_TARGET" 'test -f ~/PROJECT_PO3/.venv-torch/.po3_cuda_ready'; then
  printf '\nSetting up PyTorch/CUDA in WSL; this may take a while.\n'
  ssh -t "$REMOTE_TARGET" 'cd ~/PROJECT_PO3 && bash setup_torch_wsl.sh'
fi
ssh "$REMOTE_TARGET" \
  'cd ~/PROJECT_PO3 && .venv-torch/bin/python -m unittest discover -s tests -p "test_po3_code_adapter.py" -v'

printf '\nStarting code-adapter training. The chat model weights remain frozen.\n'
set +e
ssh -t "$REMOTE_TARGET" \
  'cd ~/PROJECT_PO3 && bash start_remote_code_adapter_train.sh'
remote_status=$?
set -e

if ssh "$REMOTE_TARGET" 'tmux has-session -t po3-code 2>/dev/null'; then
  printf '\nCode-adapter training remains active on WSL. Re-run this command to reconnect.\n'
  exit 0
fi
if [[ "$remote_status" -ne 0 && "$remote_status" -ne 130 ]]; then
  printf 'Remote code-adapter training exited with status %s.\n' "$remote_status" >&2
  exit "$remote_status"
fi

printf '\nCopying the separate code adapter back to this Mac.\n'
mkdir -p "$PROJECT_DIR/runs/po3-code-adapter"
rsync -av "$REMOTE_TARGET:PROJECT_PO3/runs/po3-code-adapter/" \
  "$PROJECT_DIR/runs/po3-code-adapter/"
