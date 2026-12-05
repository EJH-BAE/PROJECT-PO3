#!/usr/bin/env python3
"""Generate code continuations with a frozen chat model and its code adapter."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import load_file

from po3_code_adapter import Po3CodeAdapter
from po3_chat_data import END_OF_DOCUMENT
from train_po3_code_adapter import load_chat_base


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate code with a Po3 chat checkpoint plus its code adapter."
    )
    parser.add_argument("--base-model-dir", type=Path, default=Path("runs/po3-chat"))
    parser.add_argument("--adapter-dir", type=Path, default=Path("runs/po3-code-adapter"))
    parser.add_argument("--prompt", required=True, help="Code or coding-task prefix to continue")
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    return parser


def generate(args: argparse.Namespace) -> str:
    if args.max_new_tokens < 1 or args.temperature < 0 or args.top_k < 0:
        raise ValueError("max-new-tokens must be positive; temperature and top-k non-negative.")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; choose --device cpu or fix the WSL2 GPU setup.")

    device = torch.device(args.device)
    base_model, tokenizer, base_fingerprint = load_chat_base(args.base_model_dir, device)
    config_path = args.adapter_dir / "adapter_config.json"
    weights_path = args.adapter_dir / "code_adapter.safetensors"
    for path in (config_path, weights_path):
        if not path.is_file():
            raise FileNotFoundError(f"Code adapter is incomplete: missing {path}")
    adapter_config = json.loads(config_path.read_text(encoding="utf-8"))
    if adapter_config.get("base_model_fingerprint") != base_fingerprint:
        raise ValueError(
            "The code adapter was trained on a different chat checkpoint. "
            "Use its matching frozen base model."
        )
    model = Po3CodeAdapter(
        base_model,
        adapter_layers=int(adapter_config["adapter_layers"]),
    ).to(device)
    model.adapter_layers.load_state_dict(
        load_file(str(weights_path), device="cpu"),
        strict=True,
    )
    model.eval()

    end_id = tokenizer.token_to_id(END_OF_DOCUMENT)
    if end_id is None:
        raise ValueError("Chat tokenizer is missing its end-of-document token.")
    token_ids = tokenizer.encode(args.prompt).ids
    if not token_ids:
        raise ValueError("Prompt must produce at least one token.")
    generated: list[int] = []
    with torch.inference_mode():
        for _ in range(args.max_new_tokens):
            context = torch.tensor(
                [token_ids[-base_model.config.context_length :]],
                device=device,
                dtype=torch.long,
            )
            logits = model(context)[0, -1].float()
            if args.temperature == 0:
                next_id = int(torch.argmax(logits).item())
            else:
                logits /= args.temperature
                if args.top_k:
                    cutoff = torch.topk(
                        logits, min(args.top_k, logits.numel())
                    ).values[-1]
                    logits[logits < cutoff] = float("-inf")
                next_id = int(torch.multinomial(torch.softmax(logits, dim=-1), 1).item())
            if next_id == end_id:
                break
            token_ids.append(next_id)
            generated.append(next_id)
    return tokenizer.decode(generated, skip_special_tokens=True)


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    try:
        print(generate(args), end="")
    except (FileNotFoundError, KeyError, OSError, RuntimeError, TypeError, ValueError) as error:
        parser.error(str(error))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
