#!/bin/bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$PROJECT_DIR"

finish() {
  local status=$?
  printf '\n'
  if [[ "$status" -eq 0 ]]; then
    read -r -p "원격 학습 명령이 끝났습니다. Return을 누르면 창이 닫힙니다. " _ || true
  else
    read -r -p "오류가 발생했습니다. 위 내용을 확인하고 Return을 누르세요. " _ || true
  fi
  exit "$status"
}
trap finish EXIT

if ! command -v ssh >/dev/null 2>&1 || ! command -v rsync >/dev/null 2>&1; then
  printf 'This command needs the macOS ssh and rsync commands.\n' >&2
  exit 1
fi
for file in \
  data/po3-84m-corpus \
  runs/po3-84m/config.json \
  runs/po3-84m/tokenizer.json \
  runs/po3-84m/model.safetensors; do
  if [[ ! -e "$PROJECT_DIR/$file" ]]; then
    printf 'Required local data/checkpoint is missing: %s\n' "$PROJECT_DIR/$file" >&2
    exit 1
  fi
done
if pgrep -f '[t]rain_po3.py' >/dev/null 2>&1; then
  printf 'Mac MLX training is still running; stop it before copying its checkpoint.\n' >&2
  exit 1
fi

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
if ssh "$REMOTE_TARGET" "pgrep -f '[t]rain_po3_torch.py' >/dev/null 2>&1"; then
  printf 'Remote training is active; refusing to overwrite its files.\n' >&2
  exit 1
fi

printf 'Preparing remote folders and transferring the 1 GiB corpus plus checkpoint.\n'
ssh "$REMOTE_TARGET" 'mkdir -p ~/PROJECT_PO3/data ~/PROJECT_PO3/runs ~/PROJECT_PO3/tests'
rsync -av \
  "$PROJECT_DIR/po3_training_data.py" \
  "$PROJECT_DIR/po3_torch_model.py" \
  "$PROJECT_DIR/train_po3_torch.py" \
  "$PROJECT_DIR/requirements-wsl.txt" \
  "$PROJECT_DIR/setup_torch_wsl.sh" \
  "$PROJECT_DIR/run_remote_train_session.sh" \
  "$PROJECT_DIR/start_remote_train.sh" \
  "$REMOTE_TARGET:PROJECT_PO3/"
rsync -av \
  "$PROJECT_DIR/tests/test_po3_torch_model.py" \
  "$PROJECT_DIR/tests/test_po3_torch_training.py" \
  "$REMOTE_TARGET:PROJECT_PO3/tests/"
rsync -av "$PROJECT_DIR/data/po3-84m-corpus/" \
  "$REMOTE_TARGET:PROJECT_PO3/data/po3-84m-corpus/"
rsync -av "$PROJECT_DIR/runs/po3-84m/" \
  "$REMOTE_TARGET:PROJECT_PO3/runs/po3-84m/"

if ! ssh "$REMOTE_TARGET" 'test -f ~/PROJECT_PO3/.venv-torch/.po3_cuda_ready'; then
  printf '\nSetting up PyTorch/CUDA in WSL; this may take a while.\n'
  ssh -t "$REMOTE_TARGET" 'cd ~/PROJECT_PO3 && bash setup_torch_wsl.sh'
fi
ssh "$REMOTE_TARGET" \
  'cd ~/PROJECT_PO3 && .venv-torch/bin/python -m unittest discover -s tests -p "test_po3_torch*.py" -v'

printf '\nAttaching to remote training. Use Ctrl+B, then D to detach safely.\n'
set +e
ssh -t "$REMOTE_TARGET" 'cd ~/PROJECT_PO3 && bash start_remote_train.sh'
remote_status=$?
set -e

if ssh "$REMOTE_TARGET" 'tmux has-session -t po3-84m 2>/dev/null'; then
  printf '\nTraining remains active on the laptop. Re-run this command to reconnect.\n'
  exit 0
fi
if [[ "$remote_status" -ne 0 && "$remote_status" -ne 130 ]]; then
  printf 'Remote training exited with status %s; checkpoint was not copied back.\n' \
    "$remote_status" >&2
  exit "$remote_status"
fi

printf '\nTraining stopped. Copying the latest checkpoint back to this Mac.\n'
rsync -av "$REMOTE_TARGET:PROJECT_PO3/runs/po3-84m/" \
  "$PROJECT_DIR/runs/po3-84m/"
printf 'Checkpoint updated. Run model_test.command to test it on the Mac.\n'
