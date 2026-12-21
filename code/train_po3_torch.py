#!/usr/bin/env python3
"""Continue Po3 training with PyTorch on an NVIDIA CUDA device."""

from __future__ import annotations

import argparse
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

from po3_torch_model import ModelConfig, Po3LanguageModel
from po3_training_data import (
    END_OF_DOCUMENT,
    collect_documents,
    encode_documents,
    fingerprint_documents,
    sample_token_windows,
    split_documents,
    train_tokenizer,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Continue Po3 language-model training on an NVIDIA GPU."
    )
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("runs/po3-84m"))
    parser.add_argument("--iterations", type=int, default=100000)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--context-length", type=int, default=1024)
    parser.add_argument("--d-model", type=int, default=640)
    parser.add_argument("--layers", type=int, default=12)
    parser.add_argument("--heads", type=int, default=10)
    parser.add_argument("--vocab-size", type=int, default=19072)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--validation-ratio", type=float, default=0.05)
    parser.add_argument("--eval-interval", type=int, default=250)
    parser.add_argument("--eval-iters", type=int, default=10)
    parser.add_argument("--log-interval", type=int, default=1)
    parser.add_argument("--max-corpus-mib", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--precision", choices=("bf16", "fp16", "fp32"), default="bf16"
    )
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--infinite", action="store_true")
    parser.add_argument("--resume", action="store_true")
    return parser


def save_config(
    config: ModelConfig, output_dir: Path, metadata: dict[str, Any]
) -> None:
    values = config.to_dict()
    values.update(metadata)
    temporary_path = output_dir / "config.json.tmp"
    with temporary_path.open("w", encoding="utf-8") as output_file:
        json.dump(values, output_file, indent=2)
        output_file.write("\n")
    temporary_path.replace(output_dir / "config.json")


def save_checkpoint(
    model: Po3LanguageModel,
    config: ModelConfig,
    output_dir: Path,
    metadata: dict[str, Any],
    step: int,
) -> None:
    temporary_path = output_dir / "model.tmp.safetensors"
    weights = {
        key: value.detach().to(device="cpu").contiguous()
        for key, value in model.state_dict().items()
    }
    save_file(weights, str(temporary_path))
    temporary_path.replace(output_dir / "model.safetensors")
    updated_metadata = dict(metadata)
    updated_metadata["torch_step"] = step
    save_config(config, output_dir, updated_metadata)


def estimate_loss(
    model: Po3LanguageModel,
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
                    logits.reshape(-1, model.config.vocab_size).float(),
                    targets.reshape(-1),
                )
            losses.append(float(loss.item()))
    model.train()
    return sum(losses) / len(losses)


def run(args: argparse.Namespace) -> int:
    if args.iterations < 1 or args.batch_size < 1 or args.context_length < 2:
        raise ValueError("iterations and batch size must be positive; context length must be >= 2")
    if args.layers < 1 or args.heads < 1 or args.d_model < 1:
        raise ValueError("layers, heads, and model width must be positive")
    if args.d_model % args.heads != 0:
        raise ValueError("--d-model must be divisible by --heads")
    if args.vocab_size < 258 or args.vocab_size > np.iinfo(np.uint16).max:
        raise ValueError("--vocab-size must be between 258 and 65535")
    if args.learning_rate <= 0 or args.eval_interval < 1 or args.eval_iters < 1:
        raise ValueError("learning rate, eval interval, and eval iterations must be positive")
    if args.log_interval < 1 or not 0 < args.validation_ratio < 0.5:
        raise ValueError("log interval must be positive and validation ratio between 0 and 0.5")
    if args.max_corpus_mib < 1:
        raise ValueError("--max-corpus-mib must be positive")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is not available. In WSL2, verify `nvidia-smi` and the Windows NVIDIA driver."
        )

    output_has_files = args.output_dir.exists() and any(args.output_dir.iterdir())
    if output_has_files and not args.resume:
        raise FileExistsError(
            f"{args.output_dir} is not empty. Use --resume to preserve and continue it."
        )
    if args.resume and not all(
        (args.output_dir / name).is_file()
        for name in ("config.json", "tokenizer.json", "model.safetensors")
    ):
        raise FileNotFoundError(
            f"{args.output_dir} does not contain a complete model checkpoint to resume."
        )

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if args.device == "cuda":
        torch.cuda.manual_seed_all(args.seed)
        torch.set_float32_matmul_precision("high")
    rng = random.Random(args.seed)
    device = torch.device(args.device)

    documents = collect_documents(
        args.data_dir, args.max_corpus_mib * 1024 * 1024
    )
    corpus_fingerprint = fingerprint_documents(args.data_dir, documents)
    training_documents, validation_documents = split_documents(
        documents, args.validation_ratio, args.seed
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)

    tokenizer_path = args.output_dir / "tokenizer.json"
    metadata: dict[str, Any] = {
        "tokenizer_vocab_size": args.vocab_size,
        "corpus_fingerprint": corpus_fingerprint,
        "seed": args.seed,
        "validation_ratio": args.validation_ratio,
    }
    starting_step = 0
    if args.resume:
        with (args.output_dir / "config.json").open("r", encoding="utf-8") as config_file:
            saved_values = json.load(config_file)
        for key, value in metadata.items():
            if saved_values.get(key) != value:
                raise ValueError(
                    f"Cannot resume: saved {key} does not match this run. "
                    "Use the original corpus, seed, and vocabulary settings."
                )
        tokenizer = Tokenizer.from_file(str(tokenizer_path))
        end_id = tokenizer.token_to_id(END_OF_DOCUMENT)
        if end_id is None:
            raise ValueError(f"{tokenizer_path} does not contain {END_OF_DOCUMENT}")
        config = ModelConfig(
            **{
                key: saved_values[key]
                for key in ("vocab_size", "context_length", "d_model", "n_layers", "n_heads")
            }
        )
        requested_architecture = (
            args.context_length,
            args.d_model,
            args.layers,
            args.heads,
        )
        saved_architecture = (
            config.context_length,
            config.d_model,
            config.n_layers,
            config.n_heads,
        )
        if requested_architecture != saved_architecture:
            raise ValueError(
                "Cannot resume with different context length, width, layer count, or head count."
            )
        starting_step = int(saved_values.get("torch_step", 0))
        metadata = {
            key: value
            for key, value in saved_values.items()
            if key not in config.to_dict()
        }
        print(f"Resuming weights from {args.output_dir / 'model.safetensors'}")
    else:
        tokenizer, end_id = train_tokenizer(
            training_documents, args.vocab_size, tokenizer_path
        )
        config = ModelConfig(
            vocab_size=tokenizer.get_vocab_size(),
            context_length=args.context_length,
            d_model=args.d_model,
            n_layers=args.layers,
            n_heads=args.heads,
        )

    training_tokens = encode_documents(training_documents, tokenizer, end_id)
    validation_tokens = encode_documents(validation_documents, tokenizer, end_id)
    for name, tokens in (("training", training_tokens), ("validation", validation_tokens)):
        if len(tokens) < config.context_length + 1:
            raise ValueError(
                f"The {name} split has {len(tokens)} tokens; need at least "
                f"{config.context_length + 1}. Add more files or lower --context-length."
            )

    model = Po3LanguageModel(config).to(device)
    if args.resume:
        state = load_file(str(args.output_dir / "model.safetensors"), device="cpu")
        model.load_state_dict(state, strict=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    autocast_dtype = {
        "bf16": torch.bfloat16,
        "fp16": torch.float16,
        "fp32": None,
    }[args.precision]
    if args.precision == "bf16" and args.device == "cuda" and not torch.cuda.is_bf16_supported():
        raise RuntimeError(
            "This CUDA device does not report bfloat16 support; rerun with --precision fp16."
        )
    scaler = torch.amp.GradScaler(
        "cuda", enabled=args.device == "cuda" and args.precision == "fp16"
    )

    if not args.resume:
        save_config(config, args.output_dir, metadata)
    action = "Continuing training" if args.resume else "Training from random weights"
    print(
        f"{action} on {len(training_documents)} files ({len(training_tokens):,} tokens); "
        f"validating on {len(validation_documents)} files ({len(validation_tokens):,} tokens)."
    )
    print(
        f"Model: {config.n_layers} layers, width {config.d_model}, "
        f"{config.n_heads} heads, context {config.context_length}, "
        f"vocab {config.vocab_size}; device {device}."
    )
    if args.device == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(device)}")
    if args.resume:
        print("The weights are resumed; optimizer state starts fresh.")

    started_at = time.perf_counter()
    step = starting_step
    try:
        while args.infinite or step < starting_step + args.iterations:
            step += 1
            batch_inputs, batch_targets = sample_token_windows(
                training_tokens, args.batch_size, config.context_length, rng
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
                    logits.reshape(-1, config.vocab_size).float(),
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
                    config.context_length,
                    args.eval_iters,
                    rng,
                    device,
                    autocast_dtype,
                )
                save_checkpoint(model, config, args.output_dir, metadata, step)

            if should_evaluate or step % args.log_interval == 0:
                elapsed = time.perf_counter() - started_at
                total_steps = "unlimited" if args.infinite else str(starting_step + args.iterations)
                progress = (
                    f"step {step:>7}/{total_steps} | "
                    f"train loss {float(loss.item()):.4f}"
                )
                if validation_loss is not None:
                    progress += f" | validation loss {validation_loss:.4f}"
                print(f"{progress} | {elapsed:.1f}s", flush=True)
    except KeyboardInterrupt:
        print("\nCtrl+C received. Saving the latest checkpoint...", file=sys.stderr)
        save_checkpoint(model, config, args.output_dir, metadata, step)
        print(f"Stopped at step {step}; checkpoint saved to {args.output_dir}.")
        return 130
    print(f"Saved model to {args.output_dir}")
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
