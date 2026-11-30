"""Core FT-Transformer-style multitask architecture from the original experiment.

This is the model excerpt, not the original training pipeline. It demonstrates
shared feature representations and independent heads for four player traits.
"""
from __future__ import annotations

import torch
from torch import nn

TASK_CLASSES = {"gender": 2, "hold racket handed": 2, "play years": 3, "level": 4}


class MultiTaskFTTransformer(nn.Module):
    def __init__(
        self,
        num_numeric: int,
        cat_cardinalities: list[int],
        task_classes: dict[str, int] | None = None,
        embed_dim: int = 64,
        num_heads: int = 4,
        num_layers: int = 2,
    ) -> None:
        super().__init__()
        self.n_categories = len(cat_cardinalities)
        self.num_proj = nn.Linear(num_numeric, embed_dim)
        self.cat_embeddings = nn.ModuleList(
            [nn.Embedding(cardinality, embed_dim) for cardinality in cat_cardinalities]
        )
        self.transformer = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d_model=embed_dim, nhead=num_heads, dim_feedforward=128,
                batch_first=True,
            ),
            num_layers=num_layers,
        )
        self.heads = nn.ModuleDict({
            task: nn.Sequential(nn.Linear(embed_dim, embed_dim), nn.ReLU(), nn.Linear(embed_dim, n))
            for task, n in (task_classes or TASK_CLASSES).items()
        })

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        if self.n_categories:
            x_num = x[:, :-self.n_categories]
            x_cat = x[:, -self.n_categories:].long()
        else:
            x_num = x
            x_cat = None
        tokens = [self.num_proj(x_num).unsqueeze(1)]
        if x_cat is not None:
            tokens.extend(
                embed(x_cat[:, i]).unsqueeze(1)
                for i, embed in enumerate(self.cat_embeddings)
            )
        context = self.transformer(torch.cat(tokens, dim=1)).mean(dim=1)
        return {task: head(context) for task, head in self.heads.items()}
