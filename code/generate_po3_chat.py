#!/usr/bin/env python3
"""Generate assistant replies from a trained Po3 chat checkpoint."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import load_file
from tokenizers import Tokenizer

from po3_chat_data import END_OF_DOCUMENT, END_OF_TURN, ROLE_TOKENS
from po3_torch_model import ModelConfig, Po3LanguageModel


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Chat with a trained Po3 chat-stage model.")
    parser.add_argument("--model-dir", type=Path, default=Path("runs/po3-chat"))
    parser.add_argument("--prompt")
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    return parser


def load_chat_model(model_dir: Path, device: torch.device) -> tuple[
    Po3LanguageModel, Tokenizer
]:
    config_path = model_dir / "config.json"
    tokenizer_path = model_dir / "tokenizer.json"
    weights_path = model_dir / "model.safetensors"
    for path in (config_path, tokenizer_path, weights_path):
        if not path.is_file():
            raise FileNotFoundError(f"Chat checkpoint is incomplete: missing {path}")
    values = json.loads(config_path.read_text(encoding="utf-8"))
    config = ModelConfig(
        **{
            key: values[key]
            for key in ("vocab_size", "context_length", "d_model", "n_layers", "n_heads")
        }
    )
    if config.context_length < 3:
        raise ValueError("Chat model context length must be at least 3.")
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    model = Po3LanguageModel(config).to(device)
    model.load_state_dict(load_file(str(weights_path), device="cpu"), strict=True)
    model.eval()
    return model, tokenizer


def generate_reply(
    model: Po3LanguageModel,
    tokenizer: Tokenizer,
    prompt: str,
    max_new_tokens: int,
    temperature: float,
    top_k: int,
    device: torch.device,
    history: list[dict[str, str]] | None = None,
) -> str:
    user_id = tokenizer.token_to_id(ROLE_TOKENS["user"])
    assistant_id = tokenizer.token_to_id(ROLE_TOKENS["assistant"])
    end_turn_id = tokenizer.token_to_id(END_OF_TURN)
    end_document_id = tokenizer.token_to_id(END_OF_DOCUMENT)
    if None in (user_id, assistant_id, end_turn_id, end_document_id):
        raise ValueError("The tokenizer is missing required chat special tokens.")
    messages = [*(history or []), {"role": "user", "content": prompt}]
    chunks: list[list[int]] = []
    for message in messages:
        message_role_id = tokenizer.token_to_id(ROLE_TOKENS[message["role"]])
        if message_role_id is None:
            raise ValueError(f"Unknown conversation role: {message['role']}")
        chunks.append(
            [
                message_role_id,
                *tokenizer.encode(
                    message["content"], add_special_tokens=False
                ).ids,
                int(end_turn_id),
            ]
        )
    while len(chunks) > 1 and sum(map(len, chunks)) + 1 > model.config.context_length:
        chunks = chunks[2:] if len(chunks) > 2 else chunks[1:]
    prompt_ids = [token for chunk in chunks for token in chunk]
    if len(prompt_ids) + 1 > model.config.context_length:
        latest_user = chunks[-1]
        room_for_content = model.config.context_length - 3
        prompt_ids = [
            int(user_id),
            *(
                latest_user[1:-1][-room_for_content:]
                if room_for_content
                else []
            ),
            int(end_turn_id),
        ]
    prompt_ids.append(int(assistant_id))
    generated: list[int] = []
    with torch.inference_mode():
        for _ in range(max_new_tokens):
            context = torch.tensor([prompt_ids], device=device, dtype=torch.long)
            logits = model(context)[0, -1].float()
            if temperature == 0:
                next_id = int(torch.argmax(logits).item())
            else:
                logits /= temperature
                if top_k:
                    cutoff = torch.topk(logits, min(top_k, logits.numel())).values[-1]
                    logits[logits < cutoff] = float("-inf")
                probabilities = torch.softmax(logits, dim=-1)
                next_id = int(torch.multinomial(probabilities, num_samples=1).item())
            if next_id in (end_turn_id, end_document_id):
                break
            generated.append(next_id)
            prompt_ids.append(next_id)
            if len(prompt_ids) > model.config.context_length:
                prompt_ids = prompt_ids[-model.config.context_length :]
    return tokenizer.decode(generated, skip_special_tokens=True).strip()


def run(args: argparse.Namespace) -> int:
    if args.max_new_tokens < 1:
        raise ValueError("--max-new-tokens must be positive.")
    if args.temperature < 0:
        raise ValueError("--temperature cannot be negative.")
    if args.top_k < 0:
        raise ValueError("--top-k cannot be negative.")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; choose --device cpu or fix the WSL2 GPU setup.")
    device = torch.device(args.device)
    model, tokenizer = load_chat_model(args.model_dir, device)
    if args.prompt is not None:
        print(
            generate_reply(
                model,
                tokenizer,
                args.prompt,
                args.max_new_tokens,
                args.temperature,
                args.top_k,
                device,
            )
        )
        return 0
    print("Po3 chat test. Enter /exit to quit.")
    history: list[dict[str, str]] = []
    while True:
        try:
            prompt = input("You: ")
        except EOFError:
            break
        if prompt.strip().lower() in {"/exit", "/quit"}:
            break
        if not prompt.strip():
            continue
        response = generate_reply(
            model,
            tokenizer,
            prompt,
            args.max_new_tokens,
            args.temperature,
            args.top_k,
            device,
            history,
        )
        print(f"Po3: {response}")
        history.extend(
            [
                {"role": "user", "content": prompt},
                {"role": "assistant", "content": response},
            ]
        )
    return 0


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    try:
        return run(args)
    except (FileNotFoundError, KeyError, OSError, RuntimeError, ValueError) as error:
        parser.error(str(error))
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
