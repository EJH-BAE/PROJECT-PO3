"""Backend-independent corpus, tokenizer, and token-window helpers."""

from __future__ import annotations

import hashlib
import random
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers


TEXT_SUFFIXES = {
    ".asm", ".bat", ".c", ".cc", ".cmake", ".cmd", ".cpp", ".cs", ".css",
    ".dockerfile", ".f", ".f03", ".f08", ".f77", ".f90", ".f95", ".for",
    ".fpp", ".go", ".h", ".h++", ".hh", ".hpp", ".hs", ".html", ".java",
    ".jl", ".js", ".json", ".jsx", ".kt", ".lua", ".md", ".markdown",
    ".php", ".pl", ".ps1", ".psd1", ".psm1", ".py", ".rb", ".rs", ".sh",
    ".bash", ".zsh", ".sql", ".swift", ".tex", ".toml", ".ts", ".tsx",
    ".txt", ".vb", ".xml", ".yaml", ".yml", ".jsonl",
}
EXCLUDED_DIRS = {
    ".git", ".hg", ".svn", ".venv", "venv", "node_modules", "__pycache__",
    "build", "dist", "target", ".tox", ".mypy_cache", ".pytest_cache",
}
END_OF_DOCUMENT = "<|endoftext|>"
UNKNOWN_TOKEN = "<unk>"


def collect_documents(root: Path, max_corpus_bytes: int) -> list[tuple[Path, str]]:
    """Read unique, UTF-8 text/code files, with an explicit corpus-size ceiling."""
    if not root.is_dir():
        raise ValueError(f"--data-dir is not a directory: {root}")

    documents: list[tuple[Path, str]] = []
    seen_hashes: set[str] = set()
    corpus_bytes = 0
    paths = sorted(
        path
        for path in root.rglob("*")
        if path.is_file()
        and not path.is_symlink()
        and path.suffix.lower() in TEXT_SUFFIXES
        and not any(
            part in EXCLUDED_DIRS or part.startswith(".")
            for part in path.relative_to(root).parts
        )
    )
    for path in paths:
        corpus_bytes += path.stat().st_size
        if corpus_bytes > max_corpus_bytes:
            raise ValueError(
                f"Text corpus exceeds the {max_corpus_bytes / (1024 * 1024):.0f} MiB "
                "memory-conscious limit. Remove files or increase --max-corpus-mib carefully."
            )
        raw = path.read_bytes()
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError as error:
            raise ValueError(f"{path}: expected UTF-8 text ({error})") from error
        if not text.strip():
            continue
        digest = hashlib.sha256(raw).hexdigest()
        if digest in seen_hashes:
            continue
        seen_hashes.add(digest)
        documents.append((path, text))

    if len(documents) < 2:
        raise ValueError(
            f"Need at least two unique, non-empty text/code files under {root} "
            "to create separate training and validation sets."
        )
    return documents


def fingerprint_documents(
    root: Path, documents: list[tuple[Path, str]]
) -> str:
    digest = hashlib.sha256()
    for path, text in documents:
        digest.update(path.relative_to(root).as_posix().encode("utf-8"))
        digest.update(b"\0")
        digest.update(text.encode("utf-8"))
        digest.update(b"\0")
    return digest.hexdigest()


def split_documents(
    documents: list[tuple[Path, str]], validation_ratio: float, seed: int
) -> tuple[list[tuple[Path, str]], list[tuple[Path, str]]]:
    shuffled = documents.copy()
    random.Random(seed).shuffle(shuffled)
    valid_count = max(1, round(len(shuffled) * validation_ratio))
    valid_count = min(valid_count, len(shuffled) - 1)
    return shuffled[valid_count:], shuffled[:valid_count]


def train_tokenizer(
    training_documents: list[tuple[Path, str]], vocab_size: int, save_path: Path
) -> tuple[Tokenizer, int]:
    tokenizer = Tokenizer(models.BPE(unk_token=UNKNOWN_TOKEN))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=2,
        special_tokens=[UNKNOWN_TOKEN, END_OF_DOCUMENT],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    tokenizer.train_from_iterator((text for _, text in training_documents), trainer=trainer)
    tokenizer.save(str(save_path))
    end_id = tokenizer.token_to_id(END_OF_DOCUMENT)
    if end_id is None:
        raise RuntimeError("Tokenizer training did not create its end-of-document token. Check tokens and tokenizer.")
    if tokenizer.get_vocab_size() > np.iinfo(np.uint16).max:
        raise ValueError("Vocabulary exceeds the supported 16-bit token ID range. Check your data.")
    return tokenizer, end_id


def encode_documents(
    documents: list[tuple[Path, str]], tokenizer: Tokenizer, end_id: int
) -> np.ndarray:
    encoded: list[np.ndarray] = []
    for _, text in documents:
        token_ids = tokenizer.encode(text).ids
        token_ids.append(end_id)
        encoded.append(np.asarray(token_ids, dtype=np.uint16))
    return np.concatenate(encoded)


def sample_token_windows(
    tokens: np.ndarray, batch_size: int, context_length: int, rng: random.Random
) -> tuple[np.ndarray, np.ndarray]:
    max_start = len(tokens) - context_length - 1
    if max_start < 0:
        raise ValueError(
            f"Token split has {len(tokens)} tokens; need at least "
            f"{context_length + 1}. Add more documents or reduce --context-length."
        )
    starts = [rng.randrange(max_start + 1) for _ in range(batch_size)]
    inputs = np.stack([tokens[start : start + context_length] for start in starts])
    targets = np.stack(
        [tokens[start + 1 : start + context_length + 1] for start in starts]
    )
    return inputs.astype(np.int32), targets.astype(np.int32)
