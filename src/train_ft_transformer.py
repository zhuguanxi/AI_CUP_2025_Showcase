"""Train the multitask FT-Transformer with class weighting and early stopping.

Adapted from train_ft_transformer.py in the private competition repository.
Data files are intentionally not distributed in this showcase.

The validation set drives early stopping, so its AUC is a model-selection
score rather than an unbiased estimate of test performance.
"""
from __future__ import annotations

import argparse
import copy
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.ft_transformer import TASK_CLASSES, MultiTaskFTTransformer
from src.metrics import task_auc
from src.train_catboost import prepare

CATEGORICAL = "mode"


def to_tensors(frame: pd.DataFrame) -> tuple[torch.Tensor, torch.Tensor]:
    """Return features (categorical column last) and labels in TASK_CLASSES order."""
    x, y = prepare(frame)
    x = x[[c for c in x.columns if c != CATEGORICAL] + [CATEGORICAL]]
    return (
        torch.tensor(x.to_numpy(dtype=np.float32)),
        torch.tensor(y[list(TASK_CLASSES)].to_numpy(dtype=np.int64)),
    )


def class_weights(labels: torch.Tensor, n_classes: int) -> torch.Tensor:
    """Dampened inverse-frequency weights, normalised to average one."""
    counts = torch.bincount(labels, minlength=n_classes).float()
    weights = 1.0 / (torch.log1p(counts) + 1e-6)
    return weights / weights.sum() * n_classes


@torch.no_grad()
def validation_auc(
    model: nn.Module, x: torch.Tensor, y: torch.Tensor
) -> dict[str, float]:
    model.eval()
    outputs = model(x)
    scores = {}
    for i, (task, n_classes) in enumerate(TASK_CLASSES.items()):
        # Softmax in float64 so that each row sums to one within tolerance.
        proba = outputs[task].double().softmax(dim=1).cpu().numpy()
        if n_classes == 2:
            proba = proba[:, 1]
        scores[task] = task_auc(y[:, i].cpu().numpy(), proba)
    return scores


def fit(
    train: pd.DataFrame,
    val: pd.DataFrame,
    epochs: int = 1000,
    patience: int = 50,
    batch_size: int = 32,
    learning_rate: float = 1e-4,
    seed: int = 42,
) -> tuple[MultiTaskFTTransformer, dict[str, float]]:
    """Return the model from the best epoch and its per-task validation AUC."""
    if epochs < 1:
        raise ValueError("epochs must be at least 1")
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    x_train, y_train = to_tensors(train)
    x_val, y_val = to_tensors(val)
    x_val = x_val.to(device)

    cardinality = int(max(x_train[:, -1].max(), x_val[:, -1].max())) + 1
    model = MultiTaskFTTransformer(x_train.shape[1] - 1, [cardinality]).to(device)
    # As in the original experiment, only the binary tasks are class-weighted.
    criteria = [
        nn.CrossEntropyLoss(
            weight=class_weights(y_train[:, i], n).to(device) if n == 2 else None
        )
        for i, n in enumerate(TASK_CLASSES.values())
    ]
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    loader = DataLoader(
        TensorDataset(x_train, y_train), batch_size=batch_size, shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )

    best_mean, best_scores, best_state, stale = float("-inf"), {}, None, 0
    for epoch in range(1, epochs + 1):
        model.train()
        for x_batch, y_batch in loader:
            outputs = model(x_batch.to(device))
            y_batch = y_batch.to(device)
            loss = sum(
                criteria[i](outputs[task], y_batch[:, i])
                for i, task in enumerate(TASK_CLASSES)
            )
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        scores = validation_auc(model, x_val, y_val)
        mean = float(np.mean(list(scores.values())))
        print(f"epoch {epoch}: mean validation AUC {mean:.4f}")
        if mean > best_mean:
            best_mean, best_scores, stale = mean, scores, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            stale += 1
            if stale >= patience:
                break

    if best_state is None:
        raise RuntimeError("Validation AUC was never finite")
    model.load_state_dict(best_state)
    return model, best_scores


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--val", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=1000)
    parser.add_argument("--patience", type=int, default=50)
    parser.add_argument("--output", type=Path, help="Optional path for model weights")
    args = parser.parse_args()
    model, scores = fit(
        pd.read_csv(args.train), pd.read_csv(args.val),
        epochs=args.epochs, patience=args.patience,
    )
    for task, score in scores.items():
        print(f"{task}: ROC AUC {score:.4f}")
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), args.output)


if __name__ == "__main__":
    main()
