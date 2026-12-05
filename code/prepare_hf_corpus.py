#!/usr/bin/env python3
"""Prepare a bounded, license-filtered, multilingual Hugging Face code corpus."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any, Callable, Iterator

import httpx

from prepare_hf_code import (
    DEFAULT_LICENSES,
    load_stream as load_stack_smoll_stream,
    parse_license_allowlist,
    row_has_allowed_license,
    safe_extension,
)


GITHUB_CODE_DATASET = "codeparrot/github-code"
STACK_SMOL_DATASET = "bigcode/the-stack-smol"
COMMITPACKFT_DATASET = "bigcode/commitpackft"
CODE_CONTESTS_DATASET = "deepmind/code_contests"
CODESEARCHNET_DATASET = "Nan-Do/code-search-net-python"
CODEFEEDBACK_DATASET = "m-a-p/CodeFeedback-Filtered-Instruction"
FLYTECH_PYTHON_DATASET = "flytech/python-codes-25k"
DATASET_CARD_LICENSES = {
    CODESEARCHNET_DATASET: "apache-2.0",
    CODEFEEDBACK_DATASET: "apache-2.0",
    FLYTECH_PYTHON_DATASET: "mit",
}
COMMITPACKFT_LANGUAGES = (
    "python", "javascript", "typescript", "rust", "go", "java", "c++", "c", "c#"
)
LANGUAGES = (
    "Assembly", "Batchfile", "C", "C#", "C++", "CMake", "CSS", "Dockerfile",
    "FORTRAN", "GO", "Haskell", "HTML", "Java", "JavaScript", "Julia", "Lua",
    "Makefile", "Markdown", "PHP", "Perl", "PowerShell", "Python", "Ruby",
    "Rust", "SQL", "Scala", "Shell", "TypeScript", "TeX", "Visual Basic",
)
SOURCE_CATALOG: tuple[dict[str, str], ...] = (
    {
        "id": GITHUB_CODE_DATASET,
        "include_arg": "include_github_code",
        "ack_arg": "acknowledge_source_licenses",
        "description": "Large multilingual repository code; filters by row-level SPDX license.",
        "license": "Per-file SPDX license; MIT/Apache/BSD/ISC/CC0/Unlicense allowlist.",
        "terms": "Review the dataset card and original repository-license terms.",
    },
    {
        "id": STACK_SMOL_DATASET,
        "include_arg": "include_stack_smol",
        "ack_arg": "acknowledge_stack_terms",
        "description": "Gated Python source-code subset with per-file provenance.",
        "license": "Per-file source license; gated access approval required.",
        "terms": "Confirm that your Hugging Face account has access and you accept its gated terms.",
    },
    {
        "id": COMMITPACKFT_DATASET,
        "include_arg": "include_commitpackft",
        "ack_arg": "acknowledge_commitpackft",
        "description": "Multilingual code changes paired with natural-language commit messages.",
        "license": "Per-row original repository SPDX license allowlist.",
        "terms": "Review the dataset card and original repository-license terms.",
    },
    {
        "id": CODE_CONTESTS_DATASET,
        "include_arg": "include_code_contests",
        "ack_arg": "acknowledge_code_contests",
        "description": "Programming problem statements and reference solutions from train split.",
        "license": "CC BY 4.0; attribution recorded. Test payloads are excluded.",
        "terms": "Review and accept the CC BY 4.0 attribution requirements.",
    },
    {
        "id": CODESEARCHNET_DATASET,
        "include_arg": "include_codesearchnet",
        "ack_arg": "acknowledge_codesearchnet",
        "description": "455k Python functions with summaries/docstrings; code paired with natural-language intent.",
        "license": "Apache-2.0 as declared by the dataset card.",
        "terms": "Review the dataset card and Apache-2.0 terms.",
    },
    {
        "id": CODEFEEDBACK_DATASET,
        "include_arg": "include_codefeedback",
        "ack_arg": "acknowledge_codefeedback",
        "description": "156k complexity-filtered coding instructions and answers; includes model-generated content.",
        "license": "Apache-2.0 as declared by the dataset card.",
        "terms": "Review the dataset card, Apache-2.0 terms, and its generated-content note.",
    },
    {
        "id": FLYTECH_PYTHON_DATASET,
        "include_arg": "include_flytech_python",
        "ack_arg": "acknowledge_flytech_python",
        "description": "About 25k MIT-licensed Python task/code examples; single-language instructional data.",
        "license": "MIT as declared by the dataset card.",
        "terms": "Review the dataset card and MIT terms.",
    },
)


def load_github_code_stream(
    language: str,
    licenses: set[str],
    seed: int,
    shuffle_buffer: int,
):
    try:
        from datasets import load_dataset
    except ImportError as error:
        raise RuntimeError(
            "The Hugging Face datasets package is required. Install with "
            "`python -m pip install -r requirements.txt`."
        ) from error

    dataset = load_dataset(
        GITHUB_CODE_DATASET,
        split="train",
        streaming=True,
        languages=[language],
        licenses=sorted(licenses),
    )
    return dataset.shuffle(seed=seed, buffer_size=shuffle_buffer)


def load_commitpackft_stream(language: str, seed: int, shuffle_buffer: int):
    try:
        from datasets import load_dataset
    except ImportError as error:
        raise RuntimeError(
            "The Hugging Face datasets package is required. Install with "
            "`python -m pip install -r requirements.txt`."
        ) from error

    dataset = load_dataset(
        COMMITPACKFT_DATASET,
        name=language,
        split="train",
        streaming=True,
    )
    return dataset.shuffle(seed=seed, buffer_size=shuffle_buffer)


def load_code_contests_stream(seed: int, shuffle_buffer: int):
    try:
        from datasets import load_dataset
    except ImportError as error:
        raise RuntimeError(
            "The Hugging Face datasets package is required. Install with "
            "`python -m pip install -r requirements.txt`."
        ) from error

    dataset = load_dataset(
        CODE_CONTESTS_DATASET,
        split="train",
        streaming=True,
    )
    return dataset.shuffle(seed=seed, buffer_size=shuffle_buffer)


def load_codesearchnet_stream(seed: int, shuffle_buffer: int):
    try:
        from datasets import load_dataset
    except ImportError as error:
        raise RuntimeError(
            "The Hugging Face datasets package is required. Install with "
            "`python -m pip install -r requirements.txt`."
        ) from error

    dataset = load_dataset(
        CODESEARCHNET_DATASET,
        split="train",
        streaming=True,
    )
    return dataset.shuffle(seed=seed, buffer_size=shuffle_buffer)


def load_codefeedback_stream(seed: int, shuffle_buffer: int):
    try:
        from datasets import load_dataset
    except ImportError as error:
        raise RuntimeError(
            "The Hugging Face datasets package is required. Install with "
            "`python -m pip install -r requirements.txt`."
        ) from error

    dataset = load_dataset(
        CODEFEEDBACK_DATASET,
        split="train",
        streaming=True,
    )
    return dataset.shuffle(seed=seed, buffer_size=shuffle_buffer)


def load_flytech_python_stream(seed: int, shuffle_buffer: int):
    try:
        from datasets import load_dataset
    except ImportError as error:
        raise RuntimeError(
            "The Hugging Face datasets package is required. Install with "
            "`python -m pip install -r requirements.txt`."
        ) from error

    dataset = load_dataset(
        FLYTECH_PYTHON_DATASET,
        data_files="python-codes-25k.jsonl",
        split="train",
        streaming=True,
    )
    return dataset.shuffle(seed=seed, buffer_size=shuffle_buffer)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Stream a diverse, license-filtered code corpus from Hugging Face."
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-corpus-mib", type=int, default=256)
    parser.add_argument("--max-file-mib", type=int, default=1)
    parser.add_argument("--max-samples", type=int, default=100000)
    parser.add_argument("--max-scan-rows-per-language", type=int, default=25000)
    parser.add_argument("--shuffle-buffer", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--licenses", default=DEFAULT_LICENSES)
    parser.add_argument("--include-stack-smol", action="store_true")
    parser.add_argument("--include-commitpackft", action="store_true")
    parser.add_argument("--include-code-contests", action="store_true")
    parser.add_argument("--include-codesearchnet", action="store_true")
    parser.add_argument("--include-codefeedback", action="store_true")
    parser.add_argument("--include-flytech-python", action="store_true")
    parser.add_argument(
        "--no-github-code",
        dest="include_github_code",
        action="store_false",
        help="Skip the default public multilingual source",
    )
    parser.add_argument("--acknowledge-source-licenses", action="store_true")
    parser.add_argument("--acknowledge-stack-terms", action="store_true")
    parser.add_argument("--acknowledge-commitpackft", action="store_true")
    parser.add_argument("--acknowledge-code-contests", action="store_true")
    parser.add_argument("--acknowledge-codesearchnet", action="store_true")
    parser.add_argument("--acknowledge-codefeedback", action="store_true")
    parser.add_argument("--acknowledge-flytech-python", action="store_true")
    parser.add_argument("--min-datasets", type=int, default=1)
    parser.add_argument("--interactive-workflow", action="store_true")
    parser.set_defaults(include_github_code=True)
    return parser


def print_dataset_plan(max_corpus_mib: int) -> None:
    print("Hugging Face dataset sources available for this run:")
    for source in SOURCE_CATALOG:
        print(
            f"- {source['id']}: {source['description']} "
            f"License: {source['license']}"
        )
    print(
        f"Only up to {max_corpus_mib} MiB will be stored locally; "
        "the full upstream datasets are not downloaded."
    )
    print(
        "The GitHub Code dataset card warns that public repositories may contain "
        "sensitive information; review source terms and use the local corpus responsibly."
    )


def code_contest_solution_rows(row: dict[str, Any]):
    solutions = row.get("solutions")
    if isinstance(solutions, dict):
        language_values = solutions.get("language", [])
        code_values = solutions.get("solution", [])
        if not isinstance(language_values, (list, tuple)) or not isinstance(
            code_values, (list, tuple)
        ):
            return
        pairs = zip(language_values, code_values)
    elif isinstance(solutions, list):
        pairs = (
            (item.get("language"), item.get("solution"))
            for item in solutions
            if isinstance(item, dict)
        )
    else:
        return

    language_names = {
        1: "python",
        2: "cpp",
        3: "python3",
        4: "java",
        "python": "python",
        "cpp": "cpp",
        "python3": "python3",
        "java": "java",
        "PYTHON": "python",
        "CPP": "cpp",
        "PYTHON3": "python3",
        "JAVA": "java",
    }
    extensions = {"python": ".py", "python3": ".py", "cpp": ".cpp", "java": ".java"}
    for index, (raw_language, solution) in enumerate(pairs):
        language = language_names.get(raw_language)
        if language not in extensions or not isinstance(solution, str):
            continue
        name = row.get("name")
        description = row.get("description")
        content = (
            f"# Problem: {name}\n# Description:\n{description}\n\n"
            f"# Correct solution ({language}):\n{solution}"
        )
        yield {
            **row,
            "content": content,
            "license": "cc-by-4.0",
            "repo_name": "deepmind/code_contests",
            "path": f"{row.get('cf_contest_id', 'problem')}-{index}{extensions[language]}",
        }, language


def iter_source_rows(
    dataset_id: str,
    stream_factory: Callable[[], Any],
    source_errors: list[dict[str, str]],
    failed_sources: set[str],
) -> Iterator[Any]:
    try:
        yield from stream_factory()
    except (OSError, httpx.TransportError, httpx.StreamError) as error:
        record_source_error(dataset_id, error, source_errors, failed_sources)
    except RuntimeError as error:
        if str(error) != "Cannot send a request, as the client has been closed.":
            raise
        record_source_error(dataset_id, error, source_errors, failed_sources)


def record_source_error(
    dataset_id: str,
    error: Exception,
    source_errors: list[dict[str, str]],
    failed_sources: set[str],
) -> None:
    failed_sources.add(dataset_id)
    failure = f"{type(error).__name__}: {error}"
    source_errors.append({"dataset": dataset_id, "error": failure})
    print(
        f"WARNING: {dataset_id} stream stopped after a file/network error "
        f"({failure}). Keeping its downloaded samples and continuing with "
        "other approved datasets.",
        file=sys.stderr,
        flush=True,
    )


def search_huggingface_code_datasets() -> dict[str, list[str]]:
    try:
        from huggingface_hub import HfApi
        from huggingface_hub.errors import HfHubHTTPError
    except ImportError as error:
        raise RuntimeError(
            "The huggingface_hub package is required. Install with "
            "`python -m pip install -r requirements.txt`."
        ) from error

    api = HfApi()
    results: dict[str, list[str]] = {}
    for query in ("code instruction", "python code", "code completion", "code generation"):
        try:
            results[query] = [
                dataset.id
                for dataset in api.list_datasets(
                    search=query,
                    sort="downloads",
                    limit=6,
                )
            ]
        except (HfHubHTTPError, httpx.TransportError) as error:
            print(
                f"WARNING: Hub search for {query!r} failed: {error}",
                file=sys.stderr,
                flush=True,
            )
    return results


def prepare(args: argparse.Namespace) -> tuple[int, int]:
    selected_sources = [
        source["id"]
        for source in SOURCE_CATALOG
        if getattr(
            args,
            source["include_arg"],
            source["id"] == GITHUB_CODE_DATASET,
        )
    ]
    for source in SOURCE_CATALOG:
        if source["id"] not in selected_sources:
            continue
        if not getattr(args, source["ack_arg"], False):
            raise ValueError(
                f"Review https://huggingface.co/datasets/{source['id']} and "
                f"confirm with --{source['ack_arg'].replace('_', '-')}."
            )
    include_github = GITHUB_CODE_DATASET in selected_sources
    include_stack = STACK_SMOL_DATASET in selected_sources
    include_commitpackft = COMMITPACKFT_DATASET in selected_sources
    include_code_contests = CODE_CONTESTS_DATASET in selected_sources
    include_codesearchnet = CODESEARCHNET_DATASET in selected_sources
    include_codefeedback = CODEFEEDBACK_DATASET in selected_sources
    include_flytech_python = FLYTECH_PYTHON_DATASET in selected_sources
    if not selected_sources:
        raise ValueError("Select at least one Hugging Face dataset.")
    if getattr(args, "min_datasets", 1) < 1:
        raise ValueError("--min-datasets must be positive.")
    if len(selected_sources) < getattr(args, "min_datasets", 1):
        raise ValueError(
            f"Select at least {args.min_datasets} dataset sources; "
            f"only {len(selected_sources)} were approved."
        )
    if (
        args.max_corpus_mib < 1
        or args.max_file_mib < 1
        or args.max_samples < 1
        or args.max_scan_rows_per_language < 1
        or args.shuffle_buffer < 1
    ):
        raise ValueError(
            "Corpus, file, sample, scan, and shuffle-buffer limits must be positive."
        )
    if args.max_samples < len(selected_sources):
        raise ValueError(
            "--max-samples must allow at least one sample for each selected dataset."
        )
    if args.output_dir.exists():
        if any(args.output_dir.iterdir()):
            raise FileExistsError(
                f"{args.output_dir} is not empty. Existing data was preserved."
            )
        args.output_dir.rmdir()

    allowed_licenses = parse_license_allowlist(args.licenses)
    allowed_licenses.update(
        DATASET_CARD_LICENSES[dataset_id]
        for dataset_id in selected_sources
        if dataset_id in DATASET_CARD_LICENSES
    )
    if include_code_contests:
        allowed_licenses.add("cc-by-4.0")
    max_bytes = args.max_corpus_mib * 1024 * 1024
    max_file_bytes = args.max_file_mib * 1024 * 1024
    size_base, size_extra = divmod(max_bytes, len(selected_sources))
    sample_base, sample_extra = divmod(args.max_samples, len(selected_sources))
    source_byte_limits = {
        dataset_id: size_base + (index < size_extra)
        for index, dataset_id in enumerate(selected_sources)
    }
    source_sample_limits = {
        dataset_id: sample_base + (index < sample_extra)
        for index, dataset_id in enumerate(selected_sources)
    }
    args.output_dir.parent.mkdir(parents=True, exist_ok=True)
    staging_dir = Path(
        tempfile.mkdtemp(prefix=".po3-hf-corpus-", dir=args.output_dir.parent)
    )

    total_bytes = 0
    accepted = 0
    skipped_license = 0
    skipped_size = 0
    seen_content: set[str] = set()
    source_stats: dict[str, dict[str, Any]] = {}
    source_errors: list[dict[str, str]] = []
    failed_sources: set[str] = set()
    manifest_path = staging_dir / ".metadata" / "manifest.jsonl"

    def add_row(row: dict[str, Any], dataset_id: str, language: str) -> None:
        nonlocal total_bytes, accepted, skipped_license, skipped_size
        if dataset_id == COMMITPACKFT_DATASET:
            old_content = row.get("old_contents")
            new_content = row.get("new_contents")
            if not isinstance(new_content, str):
                return
            subject = row.get("subject")
            content = f"# Commit: {subject}\n"
            if isinstance(old_content, str) and old_content.strip():
                content += f"# Previous version:\n{old_content}\n"
            content += f"# Updated version:\n{new_content}"
        elif dataset_id == CODESEARCHNET_DATASET:
            code = row.get("original_string") or row.get("code")
            if not isinstance(code, str):
                return
            summary = row.get("summary") or row.get("docstring")
            content = f"# Function summary:\n{summary}\n\n{code}"
        elif dataset_id == CODEFEEDBACK_DATASET:
            query = row.get("query")
            answer = row.get("answer")
            if not isinstance(query, str) or not isinstance(answer, str):
                return
            content = f"# Coding task:\n{query}\n\n# Answer:\n{answer}"
        elif dataset_id == FLYTECH_PYTHON_DATASET:
            text = row.get("text")
            if isinstance(text, str) and text.strip():
                content = text
            else:
                instruction = row.get("instruction")
                output = row.get("output")
                if not isinstance(instruction, str) or not isinstance(output, str):
                    return
                context = row.get("input")
                content = f"# Task:\n{instruction}\n"
                if isinstance(context, str) and context.strip():
                    content += f"\n# Context:\n{context}\n"
                content += f"\n# Answer:\n{output}"
        else:
            content = row.get("content")
            if not isinstance(content, str):
                content = row.get("code")

        license_row = row
        if dataset_id == CODE_CONTESTS_DATASET:
            license_row = {**row, "license": "cc-by-4.0"}
        elif (
            dataset_id in DATASET_CARD_LICENSES
            and "license" not in row
            and "licenses" not in row
        ):
            license_row = {"license": DATASET_CARD_LICENSES[dataset_id]}
        if not row_has_allowed_license(license_row, allowed_licenses):
            skipped_license += 1
            return

        if not isinstance(content, str) or not content.strip():
            return

        encoded = content.encode("utf-8")
        content_bytes = len(encoded)
        current_source_stats = source_stats.get(dataset_id, {})
        if current_source_stats.get("files", 0) >= source_sample_limits[dataset_id]:
            return
        if current_source_stats.get("bytes", 0) + content_bytes > source_byte_limits[dataset_id]:
            return
        if content_bytes > max_file_bytes:
            skipped_size += 1
            return
        if total_bytes + content_bytes > max_bytes:
            return
        digest = hashlib.sha256(encoded).hexdigest()
        if digest in seen_content:
            return

        accepted += 1
        total_bytes += content_bytes
        seen_content.add(digest)
        source_stats.setdefault(
            dataset_id, {"files": 0, "bytes": 0, "languages": {}}
        )
        stats = source_stats[dataset_id]
        stats["files"] += 1
        stats["bytes"] += content_bytes
        stats["languages"][language] = stats["languages"].get(language, 0) + 1

        source_path = row.get("path", row.get("new_file"))
        extension = safe_extension(
            Path(source_path).suffix if isinstance(source_path, str) else None
        )
        filename = f"sample-{accepted:06d}{extension}"
        staging_dir.joinpath(filename).write_text(content, encoding="utf-8")
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        record = {
            "file": filename,
            "dataset": dataset_id,
            "language": language,
            "bytes": content_bytes,
            "sha256": digest,
            "dataset_url": f"https://huggingface.co/datasets/{dataset_id}",
            "license": row.get(
                "license",
                row.get(
                    "licenses",
                    "cc-by-4.0"
                    if dataset_id == CODE_CONTESTS_DATASET
                    else DATASET_CARD_LICENSES.get(dataset_id),
                ),
            ),
            "repository": row.get(
                "repo_name", row.get("repository_name", row.get("repos"))
            ),
            "path": source_path,
        }
        if dataset_id == CODE_CONTESTS_DATASET:
            record["attribution"] = "DeepMind, Code Contests"
            record["license_url"] = "https://creativecommons.org/licenses/by/4.0/"
        with manifest_path.open("a", encoding="utf-8") as manifest:
            manifest.write(json.dumps(record, ensure_ascii=False) + "\n")
        if accepted % 500 == 0:
            print(f"Prepared {accepted} files ({total_bytes / (1024 * 1024):.1f} MiB)")

    try:
        if include_github:
            github_limit = source_byte_limits[GITHUB_CODE_DATASET]
            for index, language in enumerate(LANGUAGES):
                source_bytes = source_stats.get(GITHUB_CODE_DATASET, {}).get("bytes", 0)
                if (
                    source_bytes >= github_limit
                    or accepted >= args.max_samples
                    or source_stats.get(GITHUB_CODE_DATASET, {}).get("files", 0)
                    >= source_sample_limits[GITHUB_CODE_DATASET]
                ):
                    break
                remaining_languages = len(LANGUAGES) - index
                language_limit = max(
                    1, (github_limit - source_bytes) // remaining_languages
                )
                language_start_bytes = source_bytes
                for scanned_rows, row in enumerate(
                    iter_source_rows(
                        GITHUB_CODE_DATASET,
                        lambda: load_github_code_stream(
                            language,
                            allowed_licenses,
                            args.seed + index,
                            args.shuffle_buffer,
                        ),
                        source_errors,
                        failed_sources,
                    ),
                    start=1,
                ):
                    if scanned_rows > args.max_scan_rows_per_language:
                        break
                    language_bytes = (
                        source_stats.get(GITHUB_CODE_DATASET, {}).get("bytes", 0)
                        - language_start_bytes
                    )
                    if (
                        language_bytes >= language_limit
                        or accepted >= args.max_samples
                        or source_stats.get(GITHUB_CODE_DATASET, {}).get("files", 0)
                        >= source_sample_limits[GITHUB_CODE_DATASET]
                    ):
                        break
                    if isinstance(row, dict):
                        add_row(row, GITHUB_CODE_DATASET, language)
                if GITHUB_CODE_DATASET in failed_sources:
                    break

        if include_stack:
            for scanned_rows, row in enumerate(
                iter_source_rows(
                    STACK_SMOL_DATASET,
                    lambda: load_stack_smoll_stream(
                        "python", args.seed, args.shuffle_buffer
                    ),
                    source_errors,
                    failed_sources,
                ),
                start=1,
            ):
                stack_stats = source_stats.get(STACK_SMOL_DATASET, {})
                if (
                    scanned_rows > args.max_scan_rows_per_language
                    or stack_stats.get("bytes", 0)
                    >= source_byte_limits[STACK_SMOL_DATASET]
                    or stack_stats.get("files", 0) >= source_sample_limits[STACK_SMOL_DATASET]
                    or accepted >= args.max_samples
                ):
                    break
                if isinstance(row, dict):
                    add_row(row, STACK_SMOL_DATASET, "Python")

        if include_commitpackft:
            commitpack_limit = source_byte_limits[COMMITPACKFT_DATASET]
            for index, language in enumerate(COMMITPACKFT_LANGUAGES):
                commitpack_stats = source_stats.get(COMMITPACKFT_DATASET, {})
                if (
                    commitpack_stats.get("bytes", 0) >= commitpack_limit
                    or commitpack_stats.get("files", 0)
                    >= source_sample_limits[COMMITPACKFT_DATASET]
                    or accepted >= args.max_samples
                ):
                    break
                remaining_languages = len(COMMITPACKFT_LANGUAGES) - index
                language_limit = max(
                    1,
                    (commitpack_limit - commitpack_stats.get("bytes", 0))
                    // remaining_languages,
                )
                language_start_bytes = commitpack_stats.get("bytes", 0)
                for scanned_rows, row in enumerate(
                    iter_source_rows(
                        COMMITPACKFT_DATASET,
                        lambda: load_commitpackft_stream(
                            language, args.seed + index, args.shuffle_buffer
                        ),
                        source_errors,
                        failed_sources,
                    ),
                    start=1,
                ):
                    if scanned_rows > args.max_scan_rows_per_language:
                        break
                    current_stats = source_stats.get(COMMITPACKFT_DATASET, {})
                    if (
                        current_stats.get("bytes", 0) - language_start_bytes
                        >= language_limit
                        or current_stats.get("files", 0)
                        >= source_sample_limits[COMMITPACKFT_DATASET]
                        or accepted >= args.max_samples
                    ):
                        break
                    if isinstance(row, dict):
                        add_row(row, COMMITPACKFT_DATASET, language)
                if COMMITPACKFT_DATASET in failed_sources:
                    break

        if include_code_contests:
            for scanned_rows, row in enumerate(
                iter_source_rows(
                    CODE_CONTESTS_DATASET,
                    lambda: load_code_contests_stream(args.seed, args.shuffle_buffer),
                    source_errors,
                    failed_sources,
                ),
                start=1,
            ):
                contests_stats = source_stats.get(CODE_CONTESTS_DATASET, {})
                if (
                    scanned_rows > args.max_scan_rows_per_language
                    or contests_stats.get("bytes", 0)
                    >= source_byte_limits[CODE_CONTESTS_DATASET]
                    or contests_stats.get("files", 0)
                    >= source_sample_limits[CODE_CONTESTS_DATASET]
                    or accepted >= args.max_samples
                ):
                    break
                if not isinstance(row, dict):
                    continue
                for solution_row, language in code_contest_solution_rows(row):
                    add_row(solution_row, CODE_CONTESTS_DATASET, language)
                    contests_stats = source_stats.get(CODE_CONTESTS_DATASET, {})
                    if (
                        contests_stats.get("bytes", 0)
                        >= source_byte_limits[CODE_CONTESTS_DATASET]
                        or contests_stats.get("files", 0)
                        >= source_sample_limits[CODE_CONTESTS_DATASET]
                        or accepted >= args.max_samples
                    ):
                        break

        additional_sources = (
            (include_codesearchnet, CODESEARCHNET_DATASET, load_codesearchnet_stream, "Python"),
            (include_codefeedback, CODEFEEDBACK_DATASET, load_codefeedback_stream, "Python"),
            (include_flytech_python, FLYTECH_PYTHON_DATASET, load_flytech_python_stream, "Python"),
        )
        for enabled, dataset_id, loader, default_language in additional_sources:
            if not enabled:
                continue
            for scanned_rows, row in enumerate(
                iter_source_rows(
                    dataset_id,
                    lambda loader=loader: loader(args.seed, args.shuffle_buffer),
                    source_errors,
                    failed_sources,
                ),
                start=1,
            ):
                source_stats_for_dataset = source_stats.get(dataset_id, {})
                if (
                    scanned_rows > args.max_scan_rows_per_language
                    or source_stats_for_dataset.get("bytes", 0)
                    >= source_byte_limits[dataset_id]
                    or source_stats_for_dataset.get("files", 0)
                    >= source_sample_limits[dataset_id]
                    or accepted >= args.max_samples
                ):
                    break
                if isinstance(row, dict):
                    language = row.get("language", row.get("lang", default_language))
                    add_row(
                        row,
                        dataset_id,
                        language if isinstance(language, str) else default_language,
                    )

        if accepted == 0:
            raise ValueError(
                "No eligible files were prepared. Check Hub access, source licenses, "
                "and the SPDX allowlist."
            )
        minimum_sources = getattr(args, "min_datasets", 1)
        if len(source_stats) < minimum_sources:
            used = ", ".join(sorted(source_stats)) or "none"
            raise ValueError(
                f"Only {len(source_stats)} selected dataset sources yielded licensed "
                f"code; at least {minimum_sources} are required. Sources used: {used}."
            )

        summary_path = staging_dir / ".metadata" / "datasets.txt"
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary_lines = ["Dataset sources used in this corpus:"]
        for dataset_id, stats in source_stats.items():
            languages = ", ".join(sorted(stats["languages"]))
            summary_lines.append(
                f"- {dataset_id}: {stats['files']} files, "
                f"{stats['bytes'] / (1024 * 1024):.1f} MiB; languages: {languages}"
            )
        if source_errors:
            summary_lines.append("Warnings: incomplete source streams; saved samples are partial:")
            summary_lines.extend(
                f"- {failure['dataset']}: {failure['error']}"
                for failure in source_errors
            )
        summary_path.write_text("\n".join(summary_lines) + "\n", encoding="utf-8")
        selection_path = staging_dir / ".metadata" / "selection.json"
        selection_path.write_text(
            json.dumps(
                {
                    "datasets": sorted(source_stats),
                    "approved_datasets": selected_sources,
                    "max_corpus_mib": args.max_corpus_mib,
                    "max_samples": args.max_samples,
                    "licenses": sorted(allowed_licenses),
                    "source_errors": source_errors,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        staging_dir.rename(args.output_dir)
    finally:
        if staging_dir.exists():
            shutil.rmtree(staging_dir)

    print(
        f"Prepared {accepted} unique files ({total_bytes / (1024 * 1024):.1f} MiB); "
        f"skipped {skipped_license} files outside the license allowlist and "
        f"{skipped_size} oversized files."
    )
    print((args.output_dir / ".metadata" / "datasets.txt").read_text(encoding="utf-8"))
    print(f"Source and license provenance: {args.output_dir / '.metadata' / 'manifest.jsonl'}")
    return accepted, total_bytes


def _confirm(prompt: str) -> bool:
    return input(prompt).strip().lower() in {"y", "yes"}


def run_interactive_workflow(args: argparse.Namespace) -> tuple[int, int]:
    print("\nSTEP 2: Search Hugging Face code training datasets")
    search_results = search_huggingface_code_datasets()
    if search_results:
        print("Live Hub discovery results (sorted by downloads; not auto-approved):")
        for query, datasets in search_results.items():
            print(f"\nSearch: {query}")
            for dataset_id in datasets:
                print(f"- {dataset_id}")
    else:
        print("Hub search unavailable; proceeding with the reviewed source catalog.")

    print("\nSTEP 3: Review and individually approve supported datasets")
    approved_sources = 0
    for source in SOURCE_CATALOG:
        dataset_id = source["id"]
        print(f"\n{dataset_id}\n{source['description']}")
        print(f"Declared license: {source['license']}")
        print(f"https://huggingface.co/datasets/{dataset_id}")
        if not _confirm(
            f"{source['terms']} Approve this dataset for this run? [y/N] "
        ):
            setattr(args, source["include_arg"], False)
            print(f"Skipped {dataset_id}.")
            continue
        setattr(args, source["include_arg"], True)
        setattr(args, source["ack_arg"], True)
        approved_sources += 1

    if approved_sources < args.min_datasets:
        raise ValueError(
            f"At least {args.min_datasets} datasets must be approved; "
            f"you approved {approved_sources}. No data was downloaded."
        )
    args.acknowledge_source_licenses = True
    print(
        f"\nApproved {approved_sources} datasets. The corpus limit is "
        f"{args.max_corpus_mib} MiB ({args.max_samples:,} unique files maximum); "
        "the size and sample budgets are divided across selected sources."
    )
    return prepare(args)


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    try:
        if args.interactive_workflow:
            run_interactive_workflow(args)
        else:
            print_dataset_plan(args.max_corpus_mib)
            if not args.acknowledge_source_licenses:
                args.acknowledge_source_licenses = _confirm(
                    "Have you reviewed the dataset terms and repository-license filter? [y/N] "
                )
            if args.include_stack_smol and not args.acknowledge_stack_terms:
                print(
                    f"Review the gated dataset terms: "
                    f"https://huggingface.co/datasets/{STACK_SMOL_DATASET}"
                )
                args.acknowledge_stack_terms = _confirm(
                    "Have you obtained access and accepted these terms? [y/N] "
                )
                if not args.acknowledge_stack_terms:
                    print("Skipping the gated dataset.")
                    args.include_stack_smol = False
            elif not args.include_stack_smol:
                include_stack = _confirm(
                    "Also include the gated The Stack Smol Python subset? [y/N] "
                )
                if include_stack:
                    print(
                        f"Review the gated dataset terms: "
                        f"https://huggingface.co/datasets/{STACK_SMOL_DATASET}"
                    )
                    args.include_stack_smol = True
                    args.acknowledge_stack_terms = _confirm(
                        "Have you obtained access and accepted these terms? [y/N] "
                    )
                    if not args.acknowledge_stack_terms:
                        print("Skipping the gated dataset.")
                        args.include_stack_smol = False
            prepare(args)
    except (FileExistsError, OSError, RuntimeError, ValueError) as error:
        parser.error(str(error))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
