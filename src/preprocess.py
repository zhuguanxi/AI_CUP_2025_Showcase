"""Feature extraction for six-axis smart-racket IMU recordings.

Portfolio excerpt adapted from the private AI CUP 2025 repository. No dataset included.
"""
from __future__ import annotations

import re
import numpy as np
import pandas as pd

CHANNELS = ("acc_x", "acc_y", "acc_z", "gyro_x", "gyro_y", "gyro_z")
STATS = {
    "mean": np.mean,
    "std": np.std,
    "min": np.min,
    "max": np.max,
    "median": np.median,
}


def parse_cut_point(cut_point_str: object) -> list[int]:
    """Parse numeric boundaries from metadata's `cut_point` field."""
    if pd.isna(cut_point_str) or not str(cut_point_str).strip():
        return []
    return [int(value) for value in re.findall(r"\d+", str(cut_point_str))]


def extract_segment_features(segment: np.ndarray) -> dict[str, float]:
    if segment.ndim != 2 or segment.shape[1] != len(CHANNELS):
        raise ValueError(f"Expected (N,6) array, got {segment.shape}")
    if len(segment) == 0:
        raise ValueError("Empty segment")
    return {
        f"{channel}_{name}": float(function(segment[:, index]))
        for index, channel in enumerate(CHANNELS)
        for name, function in STATS.items()
    }


def extract_recording_features(data: np.ndarray, cut_points: list[int]) -> dict[str, float]:
    """Average segment-level statistics, as in the original experiment.

    Note: the historical segmentation treated cut points as inclusive. Recheck
    the dataset's own indexing conventions before reproducing leaderboard runs.
    """
    if data.ndim != 2 or data.shape[1] != 6 or len(data) == 0:
        raise ValueError("Expected nonempty (N,6) recording")
    if not cut_points:
        cut_points = [len(data) - 1]
    if cut_points != sorted(set(cut_points)):
        raise ValueError("Cut points must be strictly increasing")
    if cut_points[0] < 0 or cut_points[-1] > len(data):
        raise ValueError("Cut point is beyond the recording")
    boundaries = list(cut_points)
    if boundaries[-1] < len(data) - 1:
        boundaries.append(len(data) - 1)

    segments = []
    start = 0
    for end in boundaries:
        part = data[start : end + 1]
        if len(part) >= 3:
            segments.append(extract_segment_features(part))
        start = end + 1
    if not segments:
        raise ValueError("Recording has no valid segment")
    return pd.DataFrame(segments).mean().to_dict()
