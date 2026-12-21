#!/usr/bin/env python3
"""Generate a code/text continuation from a locally scratch-trained Po3 model."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import mlx.core as mx
from tokenizers import Tokenizer

from po3_model import ModelConfig, Po3LanguageModel
from train_po3 import END_OF_DOCUMENT


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate a continuation with a trained Po3 model.")
    parser.add_argument("--model-dir", type=Path, default=Path("runs/po3-from-scratch"))
    parser.add_argument("--prompt", required=True, help="Text/code prefix to continue")
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    return parser


def generate(args: argparse.Namespace) -> str:
    if args.max_new_tokens < 0 or args.temperature < 0 or args.top_k < 0:
        raise ValueError("max-new-tokens, temperature, and top-k must be non-negative")
    config_path = args.model_dir / "config.json"
    tokenizer_path = args.model_dir / "tokenizer.json"
    weights_path = args.model_dir / "model.safetensors"
    with config_path.open("r", encoding="utf-8") as config_file:
        config = ModelConfig(
            **{
                key: value
                for key, value in json.load(config_file).items()
                if key in {"vocab_size", "context_length", "d_model", "n_layers", "n_heads"}
            }
        )
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    end_id = tokenizer.token_to_id(END_OF_DOCUMENT)
    if end_id is None:
        raise ValueError(f"{tokenizer_path} does not contain {END_OF_DOCUMENT}")

    mx.random.seed(args.seed)
    random.seed(args.seed)
    model = Po3LanguageModel(config)
    model.load_weights(str(weights_path))
    model.eval()

    generated_ids: list[int] = []
    prompt_ids = tokenizer.encode(args.prompt).ids
    if not prompt_ids:
        raise ValueError("Prompt must produce at least one token.")
    for _ in range(args.max_new_tokens):
        context = prompt_ids[-config.context_length :]
        logits = model(mx.array([context], dtype=mx.int32))[:, -1, :]
        if args.temperature == 0:
            next_id = mx.argmax(logits, axis=-1)
        else:
            logits = logits / args.temperature
            if 0 < args.top_k < config.vocab_size:
                threshold = mx.sort(logits, axis=-1)[:, -args.top_k]
                logits = mx.where(logits < threshold[:, None], -1e9, logits)
            next_id = mx.random.categorical(logits)
        mx.eval(next_id)
        token_id = int(next_id.item())
        if token_id == end_id:
            break
        prompt_ids.append(token_id)
        generated_ids.append(token_id)
    return tokenizer.decode(generated_ids, skip_special_tokens=True)


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    try:
        print(generate(args), end="")
    except (OSError, RuntimeError, TypeError, ValueError, KeyError) as error:
        parser.error(str(error))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
