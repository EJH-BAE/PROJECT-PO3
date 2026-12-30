# PROJECT PO3

PROJECT PO3 is an experimental, compact language-model project exploring a two-stage workflow:

1. Train a Korean/English conversational model from random initialization.
2. Freeze that conversational model and train a separate code-specific Transformer layer on top.

The code adapter is an experimental addition, not a claim of production-level coding ability. Training corpora, model checkpoints, tokenizer artifacts, credentials, and virtual environments are not included.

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

During code training, the conversational model is frozen. Only the new code layer is optimized and saved separately. The original conversation checkpoint is not overwritten.

The intended training machine is an NVIDIA CUDA GPU in WSL2. A Mac can prepare datasets and connect to WSL over SSH/Tailscale.

## Limitations

This is a small research experiment trained from random initialization, not a pretrained foundation model. The adapter learns next-token code continuation from a bounded corpus; it does not guarantee executable code, broad language coverage, factual responses, or safe behavior. Evaluate generations and run suitable tests before relying on outputs.
