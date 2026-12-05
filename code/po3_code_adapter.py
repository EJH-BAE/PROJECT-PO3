"""Code-specific transformer layers on top of a frozen Po3 chat model."""

from __future__ import annotations

import torch
from torch import nn

from po3_torch_model import Po3LanguageModel, TransformerBlock


class Po3CodeAdapter(nn.Module):
    def __init__(self, base_model: Po3LanguageModel, adapter_layers: int = 1):
        super().__init__()
        if adapter_layers < 1:
            raise ValueError("adapter_layers must be positive.")
        self.base_model = base_model
        for parameter in self.base_model.parameters():
            parameter.requires_grad_(False)
        self.base_model.eval()
        self.adapter_layers = nn.ModuleList(
            TransformerBlock(base_model.config) for _ in range(adapter_layers)
        )

    def train(self, mode: bool = True) -> Po3CodeAdapter:
        super().train(mode)
        self.base_model.eval()
        return self

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            hidden = self.base_model.encode(token_ids)
        for layer in self.adapter_layers:
            hidden = layer(hidden)
        return self.base_model.project_hidden(hidden)
