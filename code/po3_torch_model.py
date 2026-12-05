"""PyTorch implementation of the Po3 transformer for CUDA and CPU."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
from torch import nn
from torch.nn import functional as F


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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, sequence, width = x.shape
        qkv = self.qkv(x).reshape(batch, sequence, 3, self.n_heads, self.head_dim)
        query = qkv[:, :, 0].transpose(1, 2)
        key = qkv[:, :, 1].transpose(1, 2)
        value = qkv[:, :, 2].transpose(1, 2)
        attended = F.scaled_dot_product_attention(query, key, value, is_causal=True)
        attended = attended.transpose(1, 2).reshape(batch, sequence, width)
        return self.output(attended)

# taehee is clever
# juwon is smart
class TransformerBlock(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.attention_norm = nn.LayerNorm(config.d_model, eps=1e-5)
        self.attention = CausalSelfAttention(config.d_model, config.n_heads)
        self.mlp_norm = nn.LayerNorm(config.d_model, eps=1e-5)
        self.mlp_up = nn.Linear(config.d_model, 4 * config.d_model)
        self.mlp_down = nn.Linear(4 * config.d_model, config.d_model)
        self.activation = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attention(self.attention_norm(x))
        return x + self.mlp_down(self.activation(self.mlp_up(self.mlp_norm(x))))


class Po3LanguageModel(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        if config.d_model % config.n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        self.config = config
        self.token_embedding = nn.Embedding(config.vocab_size, config.d_model)
        self.position_embedding = nn.Embedding(config.context_length, config.d_model)
        self.layers = nn.ModuleList(
            TransformerBlock(config) for _ in range(config.n_layers)
        )
        self.final_norm = nn.LayerNorm(config.d_model, eps=1e-5)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)

    def encode(self, token_ids: torch.Tensor) -> torch.Tensor:
        _, sequence = token_ids.shape
        if sequence > self.config.context_length:
            raise ValueError(
                f"Input length {sequence} exceeds context length "
                f"{self.config.context_length}."
            )
        positions = torch.arange(sequence, device=token_ids.device).unsqueeze(0)
        hidden = self.token_embedding(token_ids) + self.position_embedding(positions)
        for layer in self.layers:
            hidden = layer(hidden)
        return hidden

    def project_hidden(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.lm_head(self.final_norm(hidden))

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        return self.project_hidden(self.encode(token_ids))
