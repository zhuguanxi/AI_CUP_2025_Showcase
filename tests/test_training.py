"""End-to-end training smoke test on synthetic data only."""
import numpy as np
import pandas as pd

from src.ft_transformer import TASK_CLASSES
from src.train_ft_transformer import fit, to_tensors


def synthetic_frame(first_player: int, players: int = 24) -> pd.DataFrame:
    ids = np.arange(first_player, first_player + players)
    rng = np.random.default_rng(first_player)
    return pd.DataFrame({
        'acc_x_mean': rng.normal(size=players),
        'gyro_x_mean': rng.normal(size=players),
        'unique_id': ids,
        'player_id': ids,
        'mode': ids % 3,
        'gender': ids % 2 + 1,
        'hold racket handed': (ids // 2) % 2 + 1,
        'play years': ids % 3,
        'level': ids % 4 + 2,
    })


def test_labels_are_zero_based_and_mode_is_last():
    x, y = to_tensors(synthetic_frame(0))
    assert x.shape == (24, 3)
    assert x[:, -1].tolist() == [i % 3 for i in range(24)]
    for i, n_classes in enumerate(TASK_CLASSES.values()):
        assert sorted(set(y[:, i].tolist())) == list(range(n_classes))


def test_fit_returns_per_task_auc():
    model, scores = fit(synthetic_frame(0), synthetic_frame(24), epochs=2, batch_size=8)
    assert set(scores) == set(TASK_CLASSES)
    assert all(0.0 <= score <= 1.0 for score in scores.values())
    assert not model.training
