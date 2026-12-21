#!/usr/bin/env python3
"""Train a small decoder-only language model from random initialization on Apple Silicon."""

from __future__ import annotations

import argparse
import json
import math
import platform
import random
import sys
import time
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
from tokenizers import Tokenizer

from po3_model import ModelConfig, Po3LanguageModel
from po3_training_data import (
    END_OF_DOCUMENT,
    collect_documents,
    encode_documents,
    fingerprint_documents,
    sample_token_windows,
    split_documents,
    train_tokenizer,
)


def sample_batch(
    tokens: np.ndarray, batch_size: int, context_length: int, rng: random.Random
) -> tuple[mx.array, mx.array]:
    inputs, targets = sample_token_windows(tokens, batch_size, context_length, rng)
    return mx.array(inputs), mx.array(targets)


def count_parameters(parameters: Any) -> int:
    if isinstance(parameters, dict):
        return sum(count_parameters(value) for value in parameters.values())
    if isinstance(parameters, (list, tuple)):
        return sum(count_parameters(value) for value in parameters)
    shape = getattr(parameters, "shape", None)
    return int(np.prod(shape)) if shape is not None else 0


def dataset_source_names(data_dir: Path) -> str:
    selection_path = data_dir / ".metadata" / "selection.json"
    if selection_path.is_file():
        with selection_path.open("r", encoding="utf-8") as selection_file:
            datasets = json.load(selection_file).get("datasets", [])
        if datasets:
            return ", ".join(datasets)

    summary_path = data_dir / ".metadata" / "datasets.txt"
    if summary_path.is_file():
        names = []
        for line in summary_path.read_text(encoding="utf-8").splitlines():
            if line.startswith("- ") and ":" in line:
                names.append(line[2:].split(":", 1)[0])
        if names:
            return ", ".join(names)
    return data_dir.name


def format_duration(seconds: float) -> str:
    total_seconds = max(0, int(seconds))
    hours, remainder = divmod(total_seconds, 3600)
    minutes, seconds_part = divmod(remainder, 60)
    return f"{hours:02}:{minutes:02}:{seconds_part:02}"


def estimate_loss(
    model: Po3LanguageModel,
    tokens: np.ndarray,
    batch_size: int,
    context_length: int,
    eval_iters: int,
    rng: random.Random,
) -> float:
    model.eval()
    losses = []
    for _ in range(eval_iters):
        inputs, targets = sample_batch(tokens, batch_size, context_length, rng)
        logits = model(inputs)
        loss = nn.losses.cross_entropy(
            logits.reshape(-1, model.config.vocab_size), targets.reshape(-1)
        ).mean()
        mx.eval(loss)
        losses.append(float(loss.item()))
    model.train()
    return sum(losses) / len(losses)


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


def save_checkpoint(model: Po3LanguageModel, output_dir: Path) -> None:
    temporary_path = output_dir / "model.tmp.safetensors"
    model.save_weights(str(temporary_path))
    temporary_path.replace(output_dir / "model.safetensors")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train a small coding/text language model from random initialization."
    )
    parser.add_argument("--data-dir", type=Path, required=True, help="Directory of UTF-8 code/text files")
    parser.add_argument(
        "--output-dir", type=Path, default=Path("runs/po3-from-scratch")
    )
    parser.add_argument("--iterations", type=int, default=100000)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--context-length", type=int, default=256)
    parser.add_argument("--d-model", type=int, default=256)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--vocab-size", type=int, default=8192)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--validation-ratio", type=float, default=0.05)
    parser.add_argument("--eval-interval", type=int, default=250)
    parser.add_argument("--eval-iters", type=int, default=10)
    parser.add_argument("--log-interval", type=int, default=250)
    parser.add_argument("--max-corpus-mib", type=int, default=256)
    parser.add_argument(
        "--epoch-logs",
        action="store_true",
        help="Print corpus-token-budget epoch summaries with validation loss and ETA",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--infinite",
        action="store_true",
        help="Train until interrupted with Ctrl+C, saving a checkpoint on exit",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Continue from this output directory's latest model checkpoint",
    )
    return parser


def run(args: argparse.Namespace) -> int:
    if sys.platform != "darwin" or platform.machine() != "arm64":
        raise ValueError("This MLX trainer requires macOS on Apple Silicon (arm64).")
    if args.iterations < 1 or args.batch_size < 1 or args.context_length < 2:
        raise ValueError("iterations and batch size must be positive; context length must be >= 2")
    if args.layers < 1 or args.heads < 1 or args.d_model < 1:
        raise ValueError("layers, heads, and model width must be positive")
    if args.d_model % args.heads != 0:
        raise ValueError("--d-model must be divisible by --heads")
    if args.vocab_size < 258 or args.vocab_size > np.iinfo(np.uint16).max:
        raise ValueError("--vocab-size must be between 258 and 65535")
    if (
        args.learning_rate <= 0
        or args.eval_interval < 1
        or args.eval_iters < 1
        or args.log_interval < 1
    ):
        raise ValueError(
            "learning rate, eval interval, eval iterations, and log interval must be positive"
        )
    if not 0 < args.validation_ratio < 0.5 or args.max_corpus_mib < 1:
        raise ValueError("validation ratio must be between 0 and 0.5 and corpus limit >= 1 MiB")
    output_has_files = args.output_dir.exists() and any(args.output_dir.iterdir())
    if output_has_files and not args.resume:
        raise FileExistsError(
            f"{args.output_dir} is not empty. Choose a new --output-dir "
            "to preserve existing model files."
        )
    if args.resume and not all(
        (args.output_dir / name).is_file()
        for name in ("config.json", "tokenizer.json", "model.safetensors")
    ):
        raise FileNotFoundError(
            f"{args.output_dir} does not contain a complete model checkpoint to resume."
        )

    random.seed(args.seed)
    mx.random.seed(args.seed)
    rng = random.Random(args.seed)
    documents = collect_documents(args.data_dir, args.max_corpus_mib * 1024 * 1024)
    corpus_fingerprint = fingerprint_documents(args.data_dir, documents)
    training_documents, validation_documents = split_documents(
        documents, args.validation_ratio, args.seed
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)

    tokenizer_path = args.output_dir / "tokenizer.json"
    metadata = {
        "tokenizer_vocab_size": args.vocab_size,
        "corpus_fingerprint": corpus_fingerprint,
        "seed": args.seed,
        "validation_ratio": args.validation_ratio,
    }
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
        if len(tokens) < args.context_length + 1:
            raise ValueError(
                f"The {name} split has {len(tokens)} tokens; need at least "
                f"{args.context_length + 1}. Add more files or lower --context-length."
            )

    model = Po3LanguageModel(config)
    if args.resume:
        model.load_weights(str(args.output_dir / "model.safetensors"))
    optimizer = optim.Adam(learning_rate=args.learning_rate)

    def loss_fn(current_model, inputs, targets):
        logits = current_model(inputs)
        return nn.losses.cross_entropy(
            logits.reshape(-1, config.vocab_size), targets.reshape(-1)
        ).mean()

    loss_and_grad = nn.value_and_grad(model, loss_fn)
    if not args.resume:
        save_config(config, args.output_dir, metadata)
    action = "Continuing training" if args.resume else "Training from random weights"
    print(
        f"{action} on {len(training_documents)} files ({len(training_tokens):,} tokens); "
        f"validating on {len(validation_documents)} files ({len(validation_tokens):,} tokens)."
    )
    print(
        f"Model: {args.layers} layers, width {args.d_model}, {args.heads} heads, "
        f"context {args.context_length}, vocab {config.vocab_size}."
    )
    steps_per_epoch = max(
        1,
        math.ceil(
            len(training_tokens) / (args.batch_size * args.context_length)
        ),
    )
    dataset_names = dataset_source_names(args.data_dir)
    print(
        f"Training summary: {count_parameters(model.parameters()):,} parameters; "
        f"batch size {args.batch_size}; {steps_per_epoch:,} steps/epoch "
        f"(one corpus-token budget); datasets: {dataset_names}."
    )
    if not args.resume:
        print("No pretrained model weights are loaded.")
    else:
        print("Resuming scratch-trained weights; Adam optimizer state starts fresh.")

    started_at = time.perf_counter()
    epoch_started_at = started_at
    epoch_loss_total = 0.0
    epoch_steps = 0
    epoch_number = 0
    step = 0
    try:
        while args.infinite or step < args.iterations:
            step += 1
            inputs, targets = sample_batch(
                training_tokens, args.batch_size, args.context_length, rng
            )
            train_loss, gradients = loss_and_grad(model, inputs, targets)
            optimizer.update(model, gradients)
            mx.eval(model.parameters(), optimizer.state, train_loss)
            epoch_loss_total += float(train_loss.item())
            epoch_steps += 1
            epoch_boundary = epoch_steps >= steps_per_epoch
            show_epoch_summary = getattr(args, "epoch_logs", False) or args.infinite

            should_evaluate = (
                step == 1
                or step % args.eval_interval == 0
                or (not args.infinite and step == args.iterations)
                or (show_epoch_summary and epoch_boundary)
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
                )
                save_checkpoint(model, args.output_dir)

            if should_evaluate or step % args.log_interval == 0:
                elapsed = time.perf_counter() - started_at
                total_steps = "unlimited" if args.infinite else str(args.iterations)
                progress = (
                    f"step {step:>7}/{total_steps} | "
                    f"train loss {float(train_loss.item()):.4f}"
                )
                if validation_loss is not None:
                    progress += f" | validation loss {validation_loss:.4f}"
                print(f"{progress} | {elapsed:.1f}s", flush=True)

            if show_epoch_summary and epoch_boundary:
                epoch_number += 1
                epoch_elapsed = time.perf_counter() - epoch_started_at
                average_loss = epoch_loss_total / epoch_steps
                validation_display = (
                    f"{validation_loss:.4f}"
                    if validation_loss is not None
                    else "not measured"
                )
                epoch_total = "(inf)" if args.infinite else str(
                    math.ceil(args.iterations / steps_per_epoch)
                )
                print(
                    f"Epoch {epoch_number} / {epoch_total} - "
                    f"loss {average_loss:.4f} | val loss {validation_display} | "
                    f"dataset : {dataset_names} | ETA : {format_duration(epoch_elapsed)}",
                    flush=True,
                )
                epoch_loss_total = 0.0
                epoch_steps = 0
                epoch_started_at = time.perf_counter()
    except KeyboardInterrupt:
        print("\nCtrl+C received. Saving the latest checkpoint...", file=sys.stderr)
        save_checkpoint(model, args.output_dir)
        print(f"Stopped at step {step}; checkpoint saved to {args.output_dir}.")
        return 130
    print(f"Saved scratch-trained model to {args.output_dir}")
    return 0


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    try:
        return run(args)
    except (FileExistsError, OSError, RuntimeError, ValueError) as error:
        parser.error(str(error))
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
