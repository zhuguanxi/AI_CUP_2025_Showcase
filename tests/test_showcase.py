"""Synthetic-only smoke tests: no competition data used."""
import numpy as np
import pandas as pd
import pytest
import torch

from src.preprocess import extract_recording_features, parse_cut_point
from src.split_by_player import split_by_player
from src.ft_transformer import MultiTaskFTTransformer, TASK_CLASSES
from src.metrics import task_auc


def test_imu_features():
    recording = np.arange(120, dtype=float).reshape(20, 6)
    result = extract_recording_features(recording, [9, 19])
    assert len(result) == 30  # 6 channels x 5 statistics
    assert result['acc_x_mean'] == pytest.approx((recording[:10, 0].mean() + recording[10:, 0].mean()) / 2)
    assert parse_cut_point('[0 10 20]') == [0, 10, 20]


def test_split_avoids_player_leakage():
    players = np.arange(24)
    frame = pd.DataFrame({
        'unique_id': np.arange(48),
        'player_id': np.repeat(players, 2),
        'gender': np.repeat(players % 2, 2),
        'hold racket handed': np.repeat((players // 2) % 2, 2),
        'play years': np.repeat(players % 3, 2),
        'level': np.repeat(players % 4 + 2, 2),
    })
    train, val = split_by_player(frame, test_size=0.3, random_state=42)
    assert set(train.player_id).isdisjoint(set(val.player_id))
    assert len(train) + len(val) == len(frame)


def test_multitask_model_shape():
    model = MultiTaskFTTransformer(num_numeric=4, cat_cardinalities=[3])
    x = torch.randn(6, 5)
    x[:, -1] = torch.arange(6) % 3
    predictions = model(x)
    for task, n in TASK_CLASSES.items():
        assert predictions[task].shape == (6, n)


def test_auc_uses_probabilities():
    assert task_auc(np.array([0, 1, 0, 1]), np.array([0.1, 0.9, 0.2, 0.8])) == 1.0
    with pytest.raises(ValueError):
        task_auc(np.array([0, 1]), np.array([1.2, -0.2]))
