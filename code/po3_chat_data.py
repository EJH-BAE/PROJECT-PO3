"""Conversation serialization and data helpers for Po3's chat-training stage."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


ROLE_TOKENS = {
    "user": "<|user|>",
    "assistant": "<|assistant|>",
}
END_OF_TURN = "<|end_turn|>"
END_OF_DOCUMENT = "<|endoftext|>"
UNKNOWN_TOKEN = "<unk>"
CHAT_SPECIAL_TOKENS = [
    UNKNOWN_TOKEN,
    END_OF_DOCUMENT,
    END_OF_TURN,
    *ROLE_TOKENS.values(),
]


def canonical_language(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    normalized = value.strip().lower().replace("_", "-")
    if normalized in {"ko", "kor", "korean", "ko-kr", "kor-hang"}:
        return "ko"
    if normalized in {"en", "eng", "english", "en-us", "en-gb"}:
        return "en"
    return None


def validate_messages(value: Any) -> list[dict[str, str]]:
    if not isinstance(value, list) or not value:
        raise ValueError("A conversation must contain at least one message.")
    messages: list[dict[str, str]] = []
    for message in value:
        if not isinstance(message, dict):
            raise ValueError("Conversation messages must be objects.")
        role = message.get("role")
        content = message.get("content")
        if role not in ROLE_TOKENS or not isinstance(content, str) or not content.strip():
            raise ValueError("Messages need a user/assistant role and non-empty content.")
        messages.append({"role": role, "content": content.strip()})
    if messages[0]["role"] != "user" or messages[-1]["role"] != "assistant":
        raise ValueError("A training conversation must start with a user and end with an assistant.")
    if any(left["role"] == right["role"] for left, right in zip(messages, messages[1:])):
        raise ValueError("Conversation roles must alternate between user and assistant.")
    return messages


def conversation_fingerprint(messages: list[dict[str, str]]) -> str:
    canonical = json.dumps(messages, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def read_conversations(path: Path) -> list[dict[str, Any]]:
    conversations: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as input_file:
        for line_number, line in enumerate(input_file, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
                record["messages"] = validate_messages(record.get("messages"))
            except (json.JSONDecodeError, KeyError, TypeError, ValueError) as error:
                raise ValueError(f"{path}:{line_number}: invalid conversation: {error}") from error
            conversations.append(record)
    if not conversations:
        raise ValueError(f"No conversations found in {path}.")
    return conversations
