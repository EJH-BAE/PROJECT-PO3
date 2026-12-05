#!/usr/bin/env python3
"""Stream a licensed Python subset from The Stack Smol into a local text corpus."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import Any


DATASET_ID = "bigcode/the-stack-smol"
DEFAULT_LICENSES = (
    "mit,apache-2.0,bsd-3-clause,bsd-2-clause,isc,cc0-1.0,unlicense"
)


def parse_license_allowlist(value: str) -> set[str]:
    licenses = {license_id.strip().lower() for license_id in value.split(",")}
    licenses.discard("")
    if not licenses:
        raise ValueError("Provide at least one SPDX license ID in --licenses.")
    return licenses


def row_has_allowed_license(row: dict[str, Any], allowed_licenses: set[str]) -> bool:
    raw_licenses = row.get("licenses", row.get("license"))
    if isinstance(raw_licenses, str):
        license_values = [raw_licenses]
    elif isinstance(raw_licenses, list):
        license_values = raw_licenses
    else:
        return False
    return any(
        isinstance(license_id, str) and license_id.strip().lower() in allowed_licenses
        for license_id in license_values
    )


def safe_extension(value: Any) -> str:
    if isinstance(value, str) and re.fullmatch(r"\.[A-Za-z0-9]{1,10}", value):
        return value.lower()
    return ".txt"


def load_stream(language: str, seed: int, shuffle_buffer: int):
    try:
        from datasets import load_dataset
    except ImportError as error:
        raise RuntimeError(
            "The Hugging Face datasets package is required. Install with "
            "`python -m pip install -r requirements.txt`."
        ) from error

    dataset = load_dataset(
        DATASET_ID,
        data_dir=f"data/{language.lower()}",
        split="train",
        streaming=True,
        token=True,
    )
    return dataset.shuffle(seed=seed, buffer_size=shuffle_buffer)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Stream a bounded, license-filtered subset of The Stack Smol."
    )
    parser.add_argument(
        "--language", default="python", help="Dataset language folder (default: python)"
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("data/the-stack-smol-python")
    )
    parser.add_argument("--max-samples", type=int, default=10000)
    parser.add_argument("--max-corpus-mib", type=int, default=256)
    parser.add_argument("--max-file-mib", type=int, default=1)
    parser.add_argument("--shuffle-buffer", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--licenses",
        default=DEFAULT_LICENSES,
        help="Comma-separated SPDX allowlist (default: permissive licenses)",
    )
    parser.add_argument(
        "--acknowledge-stack-terms",
        action="store_true",
        help="Confirm that you accepted the dataset terms and will follow source licenses",
    )
    return parser


def prepare(args: argparse.Namespace) -> tuple[int, int]:
    if not args.acknowledge_stack_terms:
        raise ValueError(
            "Review and accept the dataset terms at "
            "https://huggingface.co/datasets/bigcode/the-stack-smol, "
            "then pass --acknowledge-stack-terms."
        )
    if args.max_samples < 1 or args.max_corpus_mib < 1 or args.max_file_mib < 1:
        raise ValueError("sample and size limits must be positive")
    if args.shuffle_buffer < 1:
        raise ValueError("--shuffle-buffer must be positive")
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError(
            f"{args.output_dir} is not empty. Choose a new --output-dir "
            "to preserve existing data."
        )

    allowed_licenses = parse_license_allowlist(args.licenses)
    stream = load_stream(args.language, args.seed, args.shuffle_buffer)
    max_bytes = args.max_corpus_mib * 1024 * 1024
    max_file_bytes = args.max_file_mib * 1024 * 1024
    total_bytes = 0
    accepted = 0
    skipped_license = 0
    skipped_size = 0
    seen_content: set[str] = set()
    manifest_path: Path | None = None

    for row in stream:
        if not isinstance(row, dict):
            continue
        if not row_has_allowed_license(row, allowed_licenses):
            skipped_license += 1
            continue
        content = row.get("content")
        if not isinstance(content, str) or not content.strip():
            continue

        encoded = content.encode("utf-8")
        content_bytes = len(encoded)
        if content_bytes > max_file_bytes:
            skipped_size += 1
            continue
        if total_bytes + content_bytes > max_bytes:
            break
        digest = hashlib.sha256(encoded).hexdigest()
        if digest in seen_content:
            continue

        args.output_dir.mkdir(parents=True, exist_ok=True)
        metadata_dir = args.output_dir / ".metadata"
        metadata_dir.mkdir(exist_ok=True)
        manifest_path = metadata_dir / "manifest.jsonl"
        source_path = row.get("path")
        source_extension = Path(source_path).suffix if isinstance(source_path, str) else None
        extension = safe_extension(source_extension)
        filename = f"sample-{accepted + 1:06d}{extension}"
        (args.output_dir / filename).write_text(content, encoding="utf-8")
        manifest_record = {
            "file": filename,
            "bytes": content_bytes,
            "sha256": digest,
            "licenses": row.get("licenses"),
            "repository_name": row.get("repository_name"),
            "path": row.get("path"),
        }
        with manifest_path.open("a", encoding="utf-8") as manifest:
            manifest.write(json.dumps(manifest_record, ensure_ascii=False) + "\n")

        seen_content.add(digest)
        total_bytes += content_bytes
        accepted += 1
        if accepted % 500 == 0:
            print(f"Prepared {accepted} files ({total_bytes / (1024 * 1024):.1f} MiB)")
        if accepted >= args.max_samples:
            break

    if accepted == 0:
        raise ValueError(
            "No eligible code files were prepared. Check dataset access, language, "
            "and the SPDX license allowlist."
        )
    print(
        f"Prepared {accepted} unique files ({total_bytes / (1024 * 1024):.1f} MiB) "
        f"in {args.output_dir}; skipped {skipped_license} rows outside the "
        f"license allowlist and {skipped_size} oversized files."
    )
    print(f"Source provenance is recorded in {manifest_path}.")
    return accepted, total_bytes


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    try:
        prepare(args)
    except (FileExistsError, OSError, RuntimeError, ValueError) as error:
        parser.error(str(error))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
