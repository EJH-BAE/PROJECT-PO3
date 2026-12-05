# PROJECT PO3

PROJECT PO3 is an experimental, compact language-model project exploring a two-stage workflow:

1. Train a Korean/English conversational model from random initialization.
2. Freeze that conversational model and train a separate code-specific Transformer layer on top.

The code adapter is an experimental addition, not a claim of production-level coding ability. The repository contains source code and tests only. Training corpora, model checkpoints, tokenizer artifacts, credentials, and virtual environments are not included.

## Model design

| Component | Configuration |
|---|---|
| Base model | Decoder-only Transformer, initialized from random weights |
| Base size | 12 layers, width 640, 10 attention heads |
| Context length | 1,024 tokens |
| Vocabulary | 19,072 tokens; the chat tokenizer is shared with the adapter |
| Base parameters | 84,151,040 |
| Code adapter | One additional Transformer layer; 4,923,520 trainable parameters |
| Combined parameter count | 89,074,560 when the code adapter is enabled |

During code training, the conversational model is frozen. Only the new code layer is optimized and saved separately. The original conversation checkpoint is not overwritten. Use the normal chat generator for chat and the code generator with the adapter for code continuation.

The intended training machine is an NVIDIA CUDA GPU in WSL2. A Mac can prepare datasets and connect to WSL over SSH/Tailscale.

## Repository contents

- `prepare_po3_chat_data.py`, `prepare_hf_corpus.py`, `prepare_hf_code.py`: dataset discovery, approval, filtering, and provenance recording. These scripts download data only after explicit user approval.
- `train_po3_chat.py`: fresh-start Korean/English conversation training; loss is applied to assistant responses.
- `train_po3_code_adapter.py`: code continuation training on a frozen chat checkpoint.
- `po3_torch_model.py`, `po3_code_adapter.py`, `po3_training_data.py`, `po3_chat_data.py`: model and data helpers.
- `generate_po3_chat.py`, `generate_po3_code.py`: chat and code generation.
- `conversation_train.command`, `remote_code_adapter_train.command`, and related remote scripts: WSL2 training workflows.
- `tests/`: CPU tests for model behavior, training/resume, and preservation of the frozen base model.

## Setup

### Mac: data preparation and remote controls

Use Python 3.9 or newer:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
hf auth login
```

Configure SSH access from the Mac to the WSL2 machine before running remote training commands. Keep Hugging Face tokens and private SSH keys out of this project.

### WSL2: CUDA training environment

Install WSL2 GPU support and `tmux`, then run:

```bash
bash setup_torch_wsl.sh
```

The script creates `.venv-torch`, installs CUDA-enabled PyTorch and project dependencies, and verifies that PyTorch can see the GPU. It requires WSL2 with `/dev/dxg` and Python 3.10 or newer.

## Training workflow

### 1. Prepare and train the conversation model

Review the listed dataset terms and approve each source when prompted:

```bash
./conversation_train.command
```

This prepares a Korean/English corpus and starts training on the WSL2 GPU. The chat model starts from random initialization; no pretrained model weights are loaded. The default configuration uses batch size 1, context length 1,024, and BF16.

### 2. Test the conversation model

Stop training cleanly so the latest checkpoint is saved, then run:

```bash
./remote_chat_test.command
./test_vocabulary.command
```

Review generated responses manually. Validation loss alone does not establish factuality, safety, or conversational quality.

### 3. Prepare the approved code corpus

Review and approve each dataset and its terms when prompted. This command stores at most 1,024 MiB locally and requires at least four selected sources:

```bash
./.venv/bin/python prepare_hf_corpus.py \
  --interactive-workflow \
  --output-dir data/po3-84m-corpus \
  --max-corpus-mib 1024 \
  --max-file-mib 1 \
  --max-samples 300000 \
  --max-scan-rows-per-language 50000 \
  --min-datasets 4
```

The preparation script records dataset, source, and license provenance under `data/po3-84m-corpus/.metadata/`. Dataset-card declarations and automated license filters do not replace reviewing the original source terms.

### 4. Train and test the code layer

Only proceed after conversation training has stopped and its output has been reviewed:

```bash
./remote_code_adapter_train.command
./remote_code_adapter_test.command
```

Code adapter checkpoints are stored separately under `runs/po3-code-adapter/`. The command refuses to proceed while conflicting remote training is active. Detach from `tmux` with **Ctrl+B**, then **D**; stop training with **Ctrl+C** to save a checkpoint.

## Tests

On WSL2 after environment setup:

```bash
.venv-torch/bin/python -m unittest discover -s tests -v
```

CPU tests use small temporary models and do not download training data. The test that checks an existing large checkpoint skips automatically when no checkpoint is present.

## Limitations

This is a small research experiment trained from random initialization, not a pretrained foundation model. The adapter learns next-token code continuation from a bounded corpus; it does not guarantee executable code, broad language coverage, factual responses, or safe behavior. Evaluate generations and run suitable tests before relying on outputs.
