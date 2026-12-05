#!/usr/bin/env python3
"""Train code-only transformer layers while keeping the chat checkpoint frozen."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from tokenizers import Tokenizer
from torch.nn import functional as F

from po3_chat_data import END_OF_DOCUMENT
from po3_code_adapter import Po3CodeAdapter
from po3_torch_model import ModelConfig, Po3LanguageModel
from po3_training_data import (
    collect_documents,
    encode_documents,
    fingerprint_documents,
    sample_token_windows,
    split_documents,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train a code adapter on a frozen Po3 chat checkpoint."
    )
    parser.add_argument("--base-model-dir", type=Path, default=Path("runs/po3-chat"))
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("runs/po3-code-adapter"))
    parser.add_argument("--iterations", type=int, default=100000)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--context-length", type=int, default=1024)
    parser.add_argument("--adapter-layers", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=5e-5)
    parser.add_argument("--validation-ratio", type=float, default=0.05)
    parser.add_argument("--eval-interval", type=int, default=250)
    parser.add_argument("--eval-iters", type=int, default=10)
    parser.add_argument("--log-interval", type=int, default=1)
    parser.add_argument("--max-corpus-mib", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--precision", choices=("bf16", "fp16", "fp32"), default="bf16")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--infinite", action="store_true")
    parser.add_argument("--resume", action="store_true")
    return parser


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as input_file:
        for block in iter(lambda: input_file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_chat_base(model_dir: Path, device: torch.device) -> tuple[
    Po3LanguageModel, Tokenizer, str
]:
    config_path = model_dir / "config.json"
    tokenizer_path = model_dir / "tokenizer.json"
    weights_path = model_dir / "model.safetensors"
    for path in (config_path, tokenizer_path, weights_path):
        if not path.is_file():
            raise FileNotFoundError(f"Chat checkpoint is incomplete: missing {path}")

    values = json.loads(config_path.read_text(encoding="utf-8"))
    if values.get("training_stage") != "chat":
        raise ValueError(
            f"{model_dir} is not marked as a completed chat-stage checkpoint."
        )
    config = ModelConfig(
        **{
            key: values[key]
            for key in ("vocab_size", "context_length", "d_model", "n_layers", "n_heads")
        }
    )
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    if tokenizer.get_vocab_size() != config.vocab_size:
        raise ValueError("Chat tokenizer vocabulary size does not match the model config.")
    if tokenizer.token_to_id(END_OF_DOCUMENT) is None:
        raise ValueError("Chat tokenizer is missing its end-of-document token.")
    model = Po3LanguageModel(config).to(device)
    model.load_state_dict(load_file(str(weights_path), device="cpu"), strict=True)
    model.eval()
    fingerprint = hashlib.sha256()
    for path in (config_path, tokenizer_path, weights_path):
        fingerprint.update(path.name.encode("utf-8"))
        fingerprint.update(sha256_file(path).encode("ascii"))
    return model, tokenizer, fingerprint.hexdigest()


def save_adapter_config(
    output_dir: Path,
    metadata: dict[str, Any],
    step: int,
) -> None:
    values = {**metadata, "torch_step": step}
    temporary_path = output_dir / "adapter_config.json.tmp"
    temporary_path.write_text(
        json.dumps(values, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary_path.replace(output_dir / "adapter_config.json")


def save_adapter(
    model: Po3CodeAdapter,
    output_dir: Path,
    metadata: dict[str, Any],
    step: int,
) -> None:
    temporary_path = output_dir / "code_adapter.tmp.safetensors"
    weights = {
        key: value.detach().to(device="cpu").contiguous()
        for key, value in model.adapter_layers.state_dict().items()
    }
    save_file(weights, str(temporary_path))
    temporary_path.replace(output_dir / "code_adapter.safetensors")
    save_adapter_config(output_dir, metadata, step)


def estimate_loss(
    model: Po3CodeAdapter,
    tokens: np.ndarray,
    batch_size: int,
    context_length: int,
    eval_iters: int,
    rng: random.Random,
    device: torch.device,
    autocast_dtype: torch.dtype | None,
) -> float:
    model.eval()
    losses = []
    with torch.inference_mode():
        for _ in range(eval_iters):
            batch_inputs, batch_targets = sample_token_windows(
                tokens, batch_size, context_length, rng
            )
            inputs = torch.from_numpy(batch_inputs).to(device=device, dtype=torch.long)
            targets = torch.from_numpy(batch_targets).to(device=device, dtype=torch.long)
            with torch.autocast(
                device_type=device.type,
                dtype=autocast_dtype,
                enabled=autocast_dtype is not None,
            ):
                logits = model(inputs)
                loss = F.cross_entropy(
                    logits.reshape(-1, model.base_model.config.vocab_size).float(),
                    targets.reshape(-1),
                )
            losses.append(float(loss.item()))
    model.train()
    return sum(losses) / len(losses)


def run(args: argparse.Namespace) -> int:
    if args.iterations < 1 or args.batch_size < 1 or args.context_length < 2:
        raise ValueError("Iterations, batch size, and context length must be positive.")
    if args.adapter_layers < 1 or args.eval_iters < 1 or args.log_interval < 1:
        raise ValueError("Adapter layers, eval iterations, and log interval must be positive.")
    if args.learning_rate <= 0 or args.eval_interval < 1:
        raise ValueError("Learning rate and eval interval must be positive.")
    if not 0 < args.validation_ratio < 0.5 or args.max_corpus_mib < 1:
        raise ValueError("Validation ratio must be between 0 and 0.5; corpus limit >= 1 MiB.")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; verify the WSL2 NVIDIA driver and PyTorch setup.")

    output_has_files = args.output_dir.exists() and any(args.output_dir.iterdir())
    if output_has_files and not args.resume:
        raise FileExistsError(
            f"{args.output_dir} is not empty. Choose another output directory or use --resume."
        )
    required_adapter_files = ("adapter_config.json", "code_adapter.safetensors")
    if args.resume and not all((args.output_dir / name).is_file() for name in required_adapter_files):
        raise FileNotFoundError("The code adapter output directory is incomplete.")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if args.device == "cuda":
        torch.cuda.manual_seed_all(args.seed)
        torch.set_float32_matmul_precision("high")
    rng = random.Random(args.seed)
    device = torch.device(args.device)
    base_model, tokenizer, base_fingerprint = load_chat_base(args.base_model_dir, device)
    base_config = base_model.config
    if args.context_length > base_config.context_length:
        raise ValueError(
            f"Context length {args.context_length} exceeds chat model limit "
            f"{base_config.context_length}."
        )

    documents = collect_documents(
        args.data_dir, args.max_corpus_mib * 1024 * 1024
    )
    corpus_fingerprint = fingerprint_documents(args.data_dir, documents)
    training_documents, validation_documents = split_documents(
        documents, args.validation_ratio, args.seed
    )
    end_id = tokenizer.token_to_id(END_OF_DOCUMENT)
    if end_id is None:
        raise ValueError("Chat tokenizer is missing its end-of-document token.")
    training_tokens = encode_documents(training_documents, tokenizer, end_id)
    validation_tokens = encode_documents(validation_documents, tokenizer, end_id)
    for name, tokens in (("training", training_tokens), ("validation", validation_tokens)):
        if len(tokens) < args.context_length + 1:
            raise ValueError(
                f"The {name} split has {len(tokens)} tokens; need at least "
                f"{args.context_length + 1}."
            )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    metadata: dict[str, Any] = {
        "training_stage": "code-adapter",
        "base_model_fingerprint": base_fingerprint,
        "base_model_dir": str(args.base_model_dir),
        "corpus_fingerprint": corpus_fingerprint,
        "context_length": args.context_length,
        "adapter_layers": args.adapter_layers,
        "seed": args.seed,
        "validation_ratio": args.validation_ratio,
        "tokenizer_vocab_size": tokenizer.get_vocab_size(),
        "learning_rate": args.learning_rate,
        "adapter_trainable_only": True,
    }
    starting_step = 0
    if args.resume:
        saved = json.loads(
            (args.output_dir / "adapter_config.json").read_text(encoding="utf-8")
        )
        for key, value in metadata.items():
            if saved.get(key) != value:
                raise ValueError(
                    f"Cannot resume: saved {key} does not match. "
                    "Use the same chat checkpoint, corpus, and adapter settings."
                )
        starting_step = int(saved.get("torch_step", 0))

    model = Po3CodeAdapter(base_model, adapter_layers=args.adapter_layers).to(device)
    if args.resume:
        model.adapter_layers.load_state_dict(
            load_file(str(args.output_dir / "code_adapter.safetensors"), device="cpu"),
            strict=True,
        )
    trainable_parameters = [
        parameter for parameter in model.parameters() if parameter.requires_grad
    ]
    optimizer = torch.optim.Adam(trainable_parameters, lr=args.learning_rate)
    autocast_dtype = {
        "bf16": torch.bfloat16,
        "fp16": torch.float16,
        "fp32": None,
    }[args.precision]
    if (
        args.precision == "bf16"
        and args.device == "cuda"
        and not torch.cuda.is_bf16_supported()
    ):
        raise RuntimeError(
            "This CUDA device does not report bfloat16 support; rerun with --precision fp16."
        )
    scaler = torch.amp.GradScaler(
        "cuda", enabled=args.device == "cuda" and args.precision == "fp16"
    )
    if not args.resume:
        save_adapter_config(args.output_dir, metadata, starting_step)

    print(
        f"Training {len(trainable_parameters):,} adapter parameters over "
        f"{len(training_documents):,} code files ({len(training_tokens):,} tokens); "
        f"validation {len(validation_tokens):,} tokens."
    )
    print(
        f"Frozen chat base: {base_config.n_layers} layers, width {base_config.d_model}, "
        f"context {base_config.context_length}, vocab {base_config.vocab_size}; "
        f"trainable code layers: {args.adapter_layers}; device {device}."
    )
    if args.device == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(device)}")
    if args.resume:
        print("Resuming code-adapter weights; the chat checkpoint remains frozen.")

    started_at = time.perf_counter()
    step = starting_step
    try:
        while args.infinite or step < starting_step + args.iterations:
            step += 1
            batch_inputs, batch_targets = sample_token_windows(
                training_tokens, args.batch_size, args.context_length, rng
            )
            inputs = torch.from_numpy(batch_inputs).to(device=device, dtype=torch.long)
            targets = torch.from_numpy(batch_targets).to(device=device, dtype=torch.long)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type=device.type,
                dtype=autocast_dtype,
                enabled=autocast_dtype is not None,
            ):
                logits = model(inputs)
                loss = F.cross_entropy(
                    logits.reshape(-1, base_config.vocab_size).float(),
                    targets.reshape(-1),
                )
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            should_evaluate = (
                step == starting_step + 1
                or step % args.eval_interval == 0
                or (not args.infinite and step == starting_step + args.iterations)
            )
            validation_loss = None
            if should_evaluate:
                validation_loss = estimate_loss(
                    model,
                    validation_tokens,
                    args.batch_size,
                    args.context_length,
                    args.eval_iters,
                    rng,
                    device,
                    autocast_dtype,
                )
                save_adapter(model, args.output_dir, metadata, step)

            if should_evaluate or step % args.log_interval == 0:
                total_steps = (
                    "unlimited"
                    if args.infinite
                    else str(starting_step + args.iterations)
                )
                progress = (
                    f"step {step:>7}/{total_steps} | "
                    f"train loss {float(loss.item()):.4f}"
                )
                if validation_loss is not None:
                    progress += f" | validation loss {validation_loss:.4f}"
                elapsed = time.perf_counter() - started_at
                print(f"{progress} | {elapsed:.1f}s", flush=True)
    except KeyboardInterrupt:
        print("\nCtrl+C received. Saving the latest code adapter...", file=sys.stderr)
        save_adapter(model, args.output_dir, metadata, step)
        print(f"Stopped at step {step}; adapter saved to {args.output_dir}.")
        return 130
    print(f"Saved code adapter to {args.output_dir}")
    return 0


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    try:
        return run(args)
    except (FileExistsError, KeyError, OSError, RuntimeError, ValueError) as error:
        parser.error(str(error))
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
