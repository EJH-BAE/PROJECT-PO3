"""Check chat checkpoint compatibility and promote verified transfers."""
import argparse
import hashlib
import json
import tempfile
from pathlib import Path


def digest(path):
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


def describe(path):
    if not path.exists():
        return None
    config = json.loads((path / "config.json").read_text())
    if config.get("training_stage") != "chat":
        raise ValueError("Expected a chat checkpoint")
    files = ["model.safetensors", "tokenizer.json"]
    if "checkpoint_hashes" in config:
        files.append("training.pt")
    hashes = {name: digest(path / name) for name in files}
    if config.get("checkpoint_hashes", hashes) != hashes:
        raise ValueError(f"Incomplete or damaged checkpoint in {path}")
    return {"epoch": config["chat_epoch"], "step": config["torch_step"],
            "corpus": config["corpus_fingerprint"], "hashes": hashes,
            "architecture": [config[k] for k in
                             ("vocab_size", "context_length", "d_model", "n_layers", "n_heads", "seed")]}


def compare(current, incoming):
    if incoming is None:
        raise ValueError("Missing source checkpoint")
    if current is None:
        return "install"
    if any(current[k] != incoming[k] for k in ("corpus", "architecture")) or (
        current["hashes"]["tokenizer.json"] != incoming["hashes"]["tokenizer.json"]
    ):
        raise ValueError("Different corpus, architecture or tokenizer. Both copies preserved.")
    if incoming["step"] == current["step"]:
        if incoming != current:
            raise ValueError("Different checkpoints at the same step. Both copies preserved.")
        return "same"
    if incoming["step"] < current["step"]:
        return "keep"
    if incoming["epoch"] < current["epoch"]:
        raise ValueError("Step and epoch counters disagree.")
    return "install"


def promote(path, stage, expected):
    if describe(stage) != expected:
        raise ValueError("Transfer verification failed")
    if compare(describe(path), expected) != "install":
        return
    backup = None
    if path.exists():
        backup = Path(tempfile.mkdtemp(prefix="chat-backup-", dir=path.parent)) / path.name
        path.rename(backup)
        print(f"Previous checkpoint preserved in {backup}")
    try:
        stage.rename(path)
    except OSError:
        if backup:
            backup.rename(path)
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["describe", "compare", "install"])
    parser.add_argument("path", type=Path)
    parser.add_argument("--source", type=json.loads)
    parser.add_argument("--stage", type=Path)
    args = parser.parse_args()
    if args.action == "describe":
        print(json.dumps(describe(args.path), separators=(",", ":")))
    elif args.action == "compare":
        print(compare(describe(args.path), args.source))
    else:
        promote(args.path, args.stage, args.source)
