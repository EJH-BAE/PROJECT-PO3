#!/usr/bin/env python3
"""Train Po3's fresh-start assistant model with assistant-only conversation loss."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import signal
import sys
import os
import tempfile
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Iterator

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
from torch.nn import functional as F

from po3_chat_data import (
    CHAT_SPECIAL_TOKENS,
    END_OF_DOCUMENT,
    END_OF_TURN,
    ROLE_TOKENS,
    UNKNOWN_TOKEN,
    canonical_language,
    validate_messages,
)
from po3_torch_model import ModelConfig, Po3LanguageModel


IGNORE_INDEX = -100


@dataclass(frozen=True)
class TrainingWindow:
    inputs: np.ndarray
    targets: np.ndarray
    language: str


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train Po3 as a Korean/English assistant from random weights."
    )
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("runs/po3-chat"))
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--infinite", action="store_true")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--context-length", type=int, default=1024)
    parser.add_argument("--d-model", type=int, default=640)
    parser.add_argument("--layers", type=int, default=12)
    parser.add_argument("--heads", type=int, default=10)
    parser.add_argument("--vocab-size", type=int, default=19072)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--eval-iters", type=int, default=64)
    parser.add_argument("--log-interval", type=int, default=250)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--precision", choices=("bf16", "fp16", "fp32"), default="bf16")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--save-interval", type=int, default=1000)
    parser.add_argument("--max-steps", type=int, help="Stop after this many additional updates.")
    parser.add_argument("--resume", action="store_true")
    return parser


def iter_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as input_file:
        for line_number, line in enumerate(input_file, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
                record["messages"] = validate_messages(record.get("messages"))
                language = canonical_language(record.get("language"))
                if language is None:
                    raise ValueError(f"unsupported language: {record.get('language')!r}")
                record["language"] = language
            except (json.JSONDecodeError, KeyError, TypeError, ValueError) as error:
                raise ValueError(f"{path}:{line_number}: invalid conversation: {error}") from error
            yield record


def corpus_fingerprint(data_dir: Path) -> str:
    digest = hashlib.sha256()
    for name in ("train.jsonl", "validation.jsonl", "dataset_summary.json"):
        path = data_dir / name
        if not path.is_file():
            raise FileNotFoundError(f"Missing chat corpus file: {path}")
        digest.update(name.encode("utf-8"))
        digest.update(b"\0")
        with path.open("rb") as input_file:
            for block in iter(lambda: input_file.read(1024 * 1024), b""):
                digest.update(block)
    return digest.hexdigest()


def train_chat_tokenizer(
    training_records: Iterable[dict[str, Any]], vocab_size: int, save_path: Path
) -> Tokenizer:
    tokenizer = Tokenizer(models.BPE(unk_token=UNKNOWN_TOKEN))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=2,
        special_tokens=CHAT_SPECIAL_TOKENS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    tokenizer.train_from_iterator(
        (
            message["content"]
            for record in training_records
            for message in record["messages"]
        ),
        trainer=trainer,
    )
    if tokenizer.get_vocab_size() > np.iinfo(np.uint16).max:
        raise ValueError("The chat tokenizer exceeds the supported 16-bit token ID range.")
    tokenizer.save(str(save_path))
    return tokenizer


def serialize_training_windows(
    record: dict[str, Any],
    tokenizer: Tokenizer,
    context_length: int,
) -> list[TrainingWindow]:
    token_ids: list[int] = []
    target_ids: list[int] = []
    for message in record["messages"]:
        role_id = tokenizer.token_to_id(ROLE_TOKENS[message["role"]])
        end_turn_id = tokenizer.token_to_id(END_OF_TURN)
        if role_id is None or end_turn_id is None:
            raise ValueError("The tokenizer is missing a required chat role token.")
        token_ids.append(role_id)
        target_ids.append(IGNORE_INDEX)
        body_ids = tokenizer.encode(message["content"], add_special_tokens=False).ids
        token_ids.extend(body_ids)
        if message["role"] == "assistant":
            target_ids.extend(body_ids)
        else:
            target_ids.extend([IGNORE_INDEX] * len(body_ids))
        token_ids.append(end_turn_id)
        target_ids.append(end_turn_id if message["role"] == "assistant" else IGNORE_INDEX)
    end_document_id = tokenizer.token_to_id(END_OF_DOCUMENT)
    if end_document_id is None:
        raise ValueError("The tokenizer is missing its end-of-document token.")
    token_ids.append(end_document_id)
    target_ids.append(IGNORE_INDEX)

    windows: list[TrainingWindow] = []
    for start in range(0, len(token_ids) - 1, context_length):
        input_ids = token_ids[start : start + context_length]
        labels = target_ids[start + 1 : start + context_length + 1]
        if len(labels) != len(input_ids):
            missing = len(input_ids) - len(labels)
            labels.extend([IGNORE_INDEX] * missing)
        if len(input_ids) < context_length:
            padding = context_length - len(input_ids)
            input_ids.extend([end_document_id] * padding)
            labels.extend([IGNORE_INDEX] * padding)
        if any(label != IGNORE_INDEX for label in labels):
            windows.append(
                TrainingWindow(
                    inputs=np.asarray(input_ids, dtype=np.uint16),
                    targets=np.asarray(labels, dtype=np.int32),
                    language=record["language"],
                )
            )
    return windows


def encode_records(
    records: Iterable[dict[str, Any]],
    tokenizer: Tokenizer,
    context_length: int,
) -> list[TrainingWindow]:
    windows: list[TrainingWindow] = []
    for record in records:
        windows.extend(
            serialize_training_windows(record, tokenizer, context_length)
        )
    return windows


def make_balanced_epoch_indices(
    windows: list[TrainingWindow], rng: random.Random
) -> list[int]:
    buckets: dict[str, list[int]] = {"ko": [], "en": []}
    for index, window in enumerate(windows):
        buckets[window.language].append(index)
    if not buckets["ko"] or not buckets["en"]:
        raise ValueError(
            "Training windows must contain both Korean and English assistant targets."
        )
    per_language = min(len(buckets["ko"]), len(buckets["en"]))
    epoch_indices: list[int] = []
    for language in ("ko", "en"):
        rng.shuffle(buckets[language])
        epoch_indices.extend(buckets[language][:per_language])
    rng.shuffle(epoch_indices)
    return epoch_indices


def batch_from_windows(
    windows: list[TrainingWindow],
    indices: list[int],
    start: int,
    batch_size: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    selected = [windows[index] for index in indices[start : start + batch_size]]
    inputs = torch.from_numpy(np.stack([window.inputs for window in selected])).to(
        device=device, dtype=torch.long
    )
    targets = torch.from_numpy(np.stack([window.targets for window in selected])).to(
        device=device, dtype=torch.long
    )
    return inputs, targets


def estimate_validation_loss(
    model: Po3LanguageModel,
    windows: list[TrainingWindow],
    eval_iters: int,
    rng: random.Random,
    batch_size: int,
    device: torch.device,
    autocast_dtype: torch.dtype | None,
) -> dict[str, float]:
    by_language: dict[str, list[int]] = {"ko": [], "en": []}
    for index, window in enumerate(windows):
        by_language[window.language].append(index)
    model.eval()
    loss_sums: dict[str, float] = {"ko": 0.0, "en": 0.0}
    token_counts: dict[str, int] = {"ko": 0, "en": 0}
    with torch.inference_mode():
        for language in ("ko", "en"):
            indices = by_language[language].copy()
            if not indices:
                continue
            rng.shuffle(indices)
            indices = indices[:eval_iters]
            for batch_start in range(0, len(indices), batch_size):
                inputs, targets = batch_from_windows(
                    windows, indices, batch_start, batch_size, device
                )
                with torch.autocast(
                    device_type=device.type,
                    dtype=autocast_dtype,
                    enabled=autocast_dtype is not None,
                ):
                    logits = model(inputs)
                    loss = F.cross_entropy(
                        logits.reshape(-1, model.config.vocab_size).float(),
                        targets.reshape(-1),
                        ignore_index=IGNORE_INDEX,
                        reduction="sum",
                    )
                valid_targets = int((targets != IGNORE_INDEX).sum().item())
                loss_sums[language] += float(loss.item())
                token_counts[language] += valid_targets
    model.train()
    language_losses = {
        language: loss_sums[language] / token_counts[language]
        for language in ("ko", "en")
        if token_counts[language]
    }
    if not language_losses:
        raise ValueError("No validation windows contain assistant answer tokens.")
    language_losses["mean"] = sum(language_losses.values()) / len(language_losses)
    return language_losses


def save_config(
    config: ModelConfig,
    output_dir: Path,
    metadata: dict[str, Any],
    step: int,
    epoch: int,
) -> None:
    values = config.to_dict()
    values.update(metadata)
    values["torch_step"] = step
    values["chat_epoch"] = epoch
    temporary_path = output_dir / "config.json.tmp"
    with temporary_path.open("w", encoding="utf-8") as output_file:
        json.dump(values, output_file, indent=2)
        output_file.write("\n")
    temporary_path.replace(output_dir / "config.json")


def file_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def save_checkpoint(model, output_dir, metadata, step, epoch, training_state):
    # Keep a recoverable previous generation even if the disk fills mid-save.
    with tempfile.TemporaryDirectory(dir=output_dir.parent) as temporary:
        stage = Path(temporary)
        weights = {key: value.detach().cpu().contiguous()
                   for key, value in model.state_dict().items()}
        save_file(weights, str(stage / "model.safetensors"))
        torch.save(training_state, stage / "training.pt")
        files = ("model.safetensors", "training.pt")
        hashes = {name: file_digest(stage / name) for name in files}
        hashes["tokenizer.json"] = file_digest(output_dir / "tokenizer.json")
        save_config(model.config, stage, dict(metadata, checkpoint_hashes=hashes), step, epoch)
        if (output_dir / "model.safetensors").exists():
            backup = output_dir.with_name(output_dir.name + ".previous")
            backup.mkdir(exist_ok=True)
            for name in (*files, "tokenizer.json", "config.json"):
                if (output_dir / name).exists():
                    link = stage / ("old-" + name)
                    os.link(output_dir / name, link)
                    link.replace(backup / name)
        for name in (*files, "config.json"):
            (stage / name).replace(output_dir / name)


def _format_duration(seconds: float) -> str:
    seconds = max(0, int(seconds))
    hours, remainder = divmod(seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    if hours:
        return f"{hours}h {minutes}m"
    if minutes:
        return f"{minutes}m {seconds}s"
    return f"{seconds}s"


def run(args: argparse.Namespace) -> int:
    if args.epochs < 1 and not args.infinite:
        raise ValueError("--epochs must be positive unless --infinite is used.")
    if args.batch_size < 1 or args.context_length < 3:
        raise ValueError("Batch size must be positive and chat context length must be >= 3.")
    if min(
        args.d_model,
        args.layers,
        args.heads,
        args.vocab_size,
        args.eval_iters,
        args.log_interval,
    ) < 1:
        raise ValueError(
            "Model dimensions, vocabulary size, eval iterations, and log interval must be positive."
        )
    if args.d_model % args.heads != 0:
        raise ValueError("--d-model must be divisible by --heads.")
    if args.vocab_size < 258 or args.vocab_size > np.iinfo(np.uint16).max:
        raise ValueError("--vocab-size must be between 258 and 65535.")
    if args.learning_rate <= 0:
        raise ValueError("--learning-rate must be positive.")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; verify the WSL2 NVIDIA driver and PyTorch setup.")

    output_has_files = args.output_dir.exists() and any(args.output_dir.iterdir())
    if output_has_files and not args.resume:
        raise FileExistsError(
            f"{args.output_dir} is not empty. Use --resume to preserve and continue it."
        )
    required = ("config.json", "tokenizer.json", "model.safetensors")
    if args.resume and not all((args.output_dir / name).is_file() for name in required):
        raise FileNotFoundError("The chat output directory has no complete checkpoint to resume.")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if args.device == "cuda":
        torch.cuda.manual_seed_all(args.seed)
        torch.set_float32_matmul_precision("high")
    if args.save_interval < 1 or (args.max_steps is not None and args.max_steps < 1):
        raise ValueError("Step limits must be positive.")
    device = torch.device(args.device)
    data_fingerprint = corpus_fingerprint(args.data_dir)
    with (args.data_dir / "dataset_summary.json").open(
        "r", encoding="utf-8"
    ) as summary_file:
        summary_values = json.load(summary_file)
    dataset_provenance = {
        source_name: {
            key: source[key]
            for key in ("id", "license", "url", "samples", "status")
            if key in source
        }
        for source_name, source in summary_values["datasets"].items()
        if source.get("samples", 0)
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    tokenizer_path = args.output_dir / "tokenizer.json"
    starting_step = starting_epoch = 0

    metadata: dict[str, Any] = {
        "training_stage": "chat",
        "corpus_fingerprint": data_fingerprint,
        "seed": args.seed,
        "requested_vocab_size": args.vocab_size,
        "loss_mask": "assistant-only",
        "language_sampling": "balanced-ko-en",
        "dataset_sources": dataset_provenance,
    }
    if args.resume:
        saved_values = json.loads(
            (args.output_dir / "config.json").read_text(encoding="utf-8")
        )
        for key, value in metadata.items():
            if saved_values.get(key) != value:
                raise ValueError(
                    f"Cannot resume: saved {key} differs from this run's chat corpus or settings."
                )
        hashes = saved_values.get("checkpoint_hashes")
        if hashes is not None:
            for name in ("model.safetensors", "training.pt", "tokenizer.json"):
                if file_digest(args.output_dir / name) != hashes[name]:
                    raise ValueError(f"Checkpoint mismatch in {name}. Check the .previous backup.")
        tokenizer = Tokenizer.from_file(str(tokenizer_path))
        config = ModelConfig(
            **{
                key: saved_values[key]
                for key in ("vocab_size", "context_length", "d_model", "n_layers", "n_heads")
            }
        )
        requested = (args.context_length, args.d_model, args.layers, args.heads)
        existing = (
            config.context_length,
            config.d_model,
            config.n_layers,
            config.n_heads,
        )
        if requested != existing:
            raise ValueError("Cannot resume with different chat model dimensions.")
        starting_step = int(saved_values.get("torch_step", 0))
        starting_epoch = int(saved_values.get("chat_epoch", 0))
        print(f"Resuming chat weights from {args.output_dir / 'model.safetensors'}")
    else:
        tokenizer = train_chat_tokenizer(
            iter_jsonl(args.data_dir / "train.jsonl"),
            args.vocab_size,
            tokenizer_path,
        )
        config = ModelConfig(
            vocab_size=tokenizer.get_vocab_size(),
            context_length=args.context_length,
            d_model=args.d_model,
            n_layers=args.layers,
            n_heads=args.heads,
        )

    training_windows = encode_records(
        iter_jsonl(args.data_dir / "train.jsonl"),
        tokenizer,
        config.context_length,
    )
    validation_windows = encode_records(
        iter_jsonl(args.data_dir / "validation.jsonl"),
        tokenizer,
        config.context_length,
    )
    training_counts = Counter(window.language for window in training_windows)
    validation_counts = Counter(window.language for window in validation_windows)
    if not training_counts["ko"] or not training_counts["en"]:
        raise ValueError("The prepared training data needs assistant targets in Korean and English.")
    if not validation_counts["ko"] or not validation_counts["en"]:
        raise ValueError(
            "The prepared validation data needs assistant targets in both languages; "
            "re-prepare the corpus with the current 5% split."
        )

    model = Po3LanguageModel(config).to(device)
    if args.resume:
        state = load_file(str(args.output_dir / "model.safetensors"), device="cpu")
        model.load_state_dict(state, strict=True)
        del state
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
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
        raise RuntimeError("This CUDA device does not support bf16; rerun with --precision fp16.")
    scaler = torch.amp.GradScaler(
        "cuda", enabled=args.device == "cuda" and args.precision == "fp16"
    )
    if args.device == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(device)}")
    print(
        f"Chat model: {sum(parameter.numel() for parameter in model.parameters()):,} "
        f"parameters; {len(training_windows):,} training windows "
        f"(ko={training_counts['ko']:,}, en={training_counts['en']:,}); "
        f"{len(validation_windows):,} validation windows "
        f"(ko={validation_counts['ko']:,}, en={validation_counts['en']:,})."
    )
    balanced_windows = 2 * min(training_counts["ko"], training_counts["en"])
    steps_per_epoch = (balanced_windows + args.batch_size - 1) // args.batch_size
    print(
        f"Balanced epoch: {balanced_windows:,} windows, {steps_per_epoch:,} steps; "
        f"batch {args.batch_size}, context {config.context_length}, vocab {config.vocab_size}."
    )
    dataset_names = ",".join(
        sorted(
            source["id"].split("/")[-1]
            for source in summary_values["datasets"].values()
            if source.get("samples", 0)
        )
    )
    cursor = 0
    epoch_loss_sum = 0.0
    epoch_target_count = 0
    if args.resume and hashes is not None:
        progress = torch.load(args.output_dir / "training.pt", map_location="cpu", weights_only=True)
        optimizer.load_state_dict(progress["optimizer"])
        if scaler.is_enabled() and progress["scaler"]:
            scaler.load_state_dict(progress["scaler"])
        cursor = progress["cursor"]
        epoch_loss_sum = progress["loss_sum"]
        epoch_target_count = progress["target_count"]
        if not 0 <= cursor <= balanced_windows:
            raise ValueError("Invalid position in the saved epoch.")
        del progress
    elif args.resume:
        print("Legacy weights restored. Starting AdamW and the next epoch from scratch.")
    else:
        save_config(config, args.output_dir, metadata, 0, 0)
    print(f"Completed epochs: {starting_epoch}, global step: {starting_step}, "
          f"next window offset: {cursor}", flush=True)

    max_epoch = float("inf") if args.infinite else starting_epoch + args.epochs
    epoch = starting_epoch
    completed_epoch = starting_epoch
    global_step = starting_step
    epoch_durations: list[float] = []
    def checkpoint():
        save_checkpoint(model, args.output_dir, metadata, global_step, completed_epoch, {
            "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(),
            "cursor": cursor, "loss_sum": epoch_loss_sum, "target_count": epoch_target_count,
        })
        print(f"Saved step {global_step} (window {cursor}).", flush=True)

    stop_requested = False

    def request_stop(signum, frame):
        nonlocal stop_requested
        stop_requested = True

    previous_handler = signal.signal(signal.SIGINT, request_stop)
    try:
        while epoch < max_epoch:
            epoch += 1
            epoch_started = time.perf_counter()
            epoch_indices = make_balanced_epoch_indices(
                training_windows, random.Random(args.seed + epoch)
            )
            recent_loss_sum = 0.0
            recent_target_count = 0
            model.train()
            for batch_start in range(cursor, len(epoch_indices), args.batch_size):
                if stop_requested:
                    raise KeyboardInterrupt
                inputs, targets = batch_from_windows(
                    training_windows,
                    epoch_indices,
                    batch_start,
                    args.batch_size,
                    device,
                )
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
                        ignore_index=IGNORE_INDEX,
                    )
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                global_step += 1
                loss_value = float(loss.item())
                target_count = int((targets != IGNORE_INDEX).sum().item())
                epoch_loss_sum += loss_value * target_count
                epoch_target_count += target_count
                recent_loss_sum += loss_value * target_count
                recent_target_count += target_count
                cursor = min(batch_start + args.batch_size, len(epoch_indices))
                if stop_requested:
                    raise KeyboardInterrupt
                if args.max_steps and global_step - starting_step >= args.max_steps and cursor < balanced_windows:
                    checkpoint()
                    return 0
                if global_step % args.save_interval == 0 and cursor < balanced_windows:
                    checkpoint()
                if global_step % args.log_interval == 0 or global_step == starting_step + 1:
                    print(
                        f"epoch {epoch} step {batch_start // args.batch_size + 1}"
                        f"/{steps_per_epoch} | assistant train loss "
                        f"{recent_loss_sum / recent_target_count:.4f}",
                        flush=True,
                    )
                    recent_loss_sum = 0.0
                    recent_target_count = 0

            validation = estimate_validation_loss(
                model,
                validation_windows,
                args.eval_iters,
                random.Random(args.seed + epoch),
                args.batch_size,
                device,
                autocast_dtype,
            )
            completed_epoch = epoch
            mean_train_loss = epoch_loss_sum / epoch_target_count
            cursor = epoch_target_count = 0
            epoch_loss_sum = 0.0
            checkpoint()
            elapsed = time.perf_counter() - epoch_started
            epoch_durations.append(elapsed)
            remaining = 1 if args.infinite else max(0, max_epoch - epoch)
            eta = _format_duration(
                sum(epoch_durations) / len(epoch_durations) * remaining
            )
            val_parts = [
                f"val loss {validation['mean']:.4f}",
                *(f"val {language} {validation[language]:.4f}" for language in ("ko", "en")),
            ]
            total_epochs = "(inf)" if args.infinite else str(max_epoch)
            print(
                f"Epoch {epoch} / {total_epochs} - "
                f"loss {mean_train_loss:.4f} | "
                f"{' | '.join(val_parts)} | dataset : {dataset_names} | "
                f"ETA : {eta} | {elapsed:.1f}s",
                flush=True,
            )
            if stop_requested or (args.max_steps and global_step - starting_step >= args.max_steps):
                break
    except KeyboardInterrupt:
        checkpoint()
        return 130
    finally:
        signal.signal(signal.SIGINT, previous_handler)
    print(f"Saved chat model to {args.output_dir}")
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
