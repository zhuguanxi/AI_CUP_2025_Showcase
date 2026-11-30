"""Probability-based per-target ROC AUC (binary and multiclass)."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score


def task_auc(labels: np.ndarray, probabilities: np.ndarray) -> float:
    """Require probability scores; never compute ROC AUC from hard labels."""
    labels = np.asarray(labels)
    p = np.asarray(probabilities, dtype=float)
    if p.ndim == 1:
        p = p[:, None]
    if not np.isfinite(p).all() or np.any(p < 0) or np.any(p > 1):
        raise ValueError("Probability inputs must be finite numbers in [0,1]")
    if p.shape[1] == 1:
        return float(roc_auc_score(labels, p[:, 0]))
    if not np.allclose(p.sum(axis=1), 1.0, atol=1e-4):
        raise ValueError("Multiclass probabilities must sum to one")
    return float(roc_auc_score(labels, p, multi_class="ovr", average="macro"))
