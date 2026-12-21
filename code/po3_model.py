"""Small decoder-only transformer architecture used by the scratch trainer."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import mlx.core as mx
import mlx.nn as nn


@dataclass(frozen=True)
class ModelConfig:
    vocab_size: int
    context_length: int
    d_model: int
    n_layers: int
    n_heads: int

    def to_dict(self) -> dict[str, int]:
        return asdict(self)


class CausalSelfAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.output = nn.Linear(d_model, d_model)

    def __call__(self, x: mx.array) -> mx.array:
        batch, sequence, width = x.shape
        qkv = self.qkv(x).reshape(batch, sequence, 3, self.n_heads, self.head_dim)
        query = qkv[:, :, 0].transpose(0, 2, 1, 3)
        key = qkv[:, :, 1].transpose(0, 2, 1, 3)
        value = qkv[:, :, 2].transpose(0, 2, 1, 3)
        attended = mx.fast.scaled_dot_product_attention(
            query, key, value, scale=self.head_dim**-0.5, mask="causal"
        )
        attended = attended.transpose(0, 2, 1, 3).reshape(batch, sequence, width)
        return self.output(attended)


class TransformerBlock(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.attention_norm = nn.LayerNorm(config.d_model)
        self.attention = CausalSelfAttention(config.d_model, config.n_heads)
        self.mlp_norm = nn.LayerNorm(config.d_model)
        self.mlp_up = nn.Linear(config.d_model, 4 * config.d_model)
        self.mlp_down = nn.Linear(4 * config.d_model, config.d_model)
        self.activation = nn.GELU()

    def __call__(self, x: mx.array) -> mx.array:
        x = x + self.attention(self.attention_norm(x))
        return x + self.mlp_down(self.activation(self.mlp_up(self.mlp_norm(x))))


class Po3LanguageModel(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        self.token_embedding = nn.Embedding(config.vocab_size, config.d_model)
        self.position_embedding = nn.Embedding(config.context_length, config.d_model)
        self.layers = [TransformerBlock(config) for _ in range(config.n_layers)]
        self.final_norm = nn.LayerNorm(config.d_model)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)

    def __call__(self, token_ids: mx.array) -> mx.array:
        _, sequence = token_ids.shape
        if sequence > self.config.context_length:
            raise ValueError(
                f"Input length {sequence} exceeds context length {self.config.context_length}."
            )
        positions = mx.arange(sequence)[None, :]
        hidden = self.token_embedding(token_ids) + self.position_embedding(positions)
        for layer in self.layers:
            hidden = layer(hidden)
        return self.lm_head(self.final_norm(hidden))
