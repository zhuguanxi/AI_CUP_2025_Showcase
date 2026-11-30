"""Player-disjoint train/validation split to prevent identity leakage."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

TARGETS = ("gender", "hold racket handed", "play years", "level")


def split_by_player(
    frame: pd.DataFrame, test_size: float = 0.3, random_state: int = 42
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if "player_id" not in frame:
        raise ValueError("player_id column is required")
    if frame.player_id.isna().any() or frame.player_id.nunique() < 2:
        raise ValueError("At least two non-null player groups are needed")
    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1")
    targets = [name for name in TARGETS if name in frame]
    if not targets:
        raise ValueError("No target columns found")

    for target in targets:
        if frame[target].isna().any():
            raise ValueError(f"Missing labels for {target}")
        if (frame.groupby("player_id")[target].nunique() > 1).any():
            raise ValueError(f"{target} is not constant within each player")

    overall = {name: frame[name].value_counts(normalize=True).sort_index()
               for name in targets}
    splitter = GroupShuffleSplit(n_splits=256, test_size=test_size, random_state=random_state)
    best = None
    best_score = float("inf")

    for train_ids, val_ids in splitter.split(frame, groups=frame.player_id):
        train, val = frame.iloc[train_ids], frame.iloc[val_ids]
        if any(set(train[t]) != set(overall[t].index) or
               set(val[t]) != set(overall[t].index) for t in targets):
            continue
        distribution_gap = sum(
            float((partition[t].value_counts(normalize=True).sort_index() - overall[t]).abs().mean())
            for t in targets for partition in (train, val)
        )
        score = distribution_gap + abs(len(val) / len(frame) - test_size)
        if score < best_score:
            best, best_score = (train_ids, val_ids), score

    if best is None:
        raise ValueError("No group split preserves every target class in both partitions")
    train, val = (frame.iloc[ids].copy() for ids in best)
    assert set(train.player_id).isdisjoint(set(val.player_id))
    return train, val
