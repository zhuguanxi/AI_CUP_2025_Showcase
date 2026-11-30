# AI CUP 2025 — Smart Racket Player Classification

**Portfolio showcase · Machine Learning / Time-Series Classification**

This is a **curated, lightweight code showcase** based on my team's AI CUP 2025 Spring project, *Precise Analysis of Table Tennis Smart Racket Data*. The competition project received an **Honorable Mention (佳作)**.

> **Scope:** Selected, adapted excerpts only. This is **not** the original full training repository, and it does **not** contain competition datasets, trained checkpoints, or official submission files. The original private repository remains unchanged.

## Problem

Given six-axis IMU signals from a table-tennis smart racket (3-axis accelerometer + 3-axis gyroscope), infer four player attributes:

| Target | Description |
| --- | --- |
| Gender | Binary classification |
| Racket-holding hand | Binary classification |
| Playing experience | 3-class classification |
| Player level | 4-class classification |

## Approach

```mermaid
flowchart LR
    A[Six-axis IMU] --> B[Segment features]
    B --> C[Player-disjoint split]
    C --> D1[CatBoost]
    C --> D2[FT-Transformer]
    D1 --> E[Multi-task probability evaluation]
    D2 --> E
```

**Technical highlights**

- **Signal preprocessing** (`src/preprocess.py`): Parse segmentation metadata and extract mean, standard deviation, min, max, and median for each of six sensor channels.
- **Leakage-aware validation** (`src/split_by_player.py`): Split by `player_id`, enforcing no overlap and retaining target classes on both sides.
- **Two model families:** Gradient boosting (`src/train_catboost.py`) and shared-representation Transformer with four classification heads (`src/ft_transformer.py`).
- **Training loop** (`src/train_ft_transformer.py`): Summed multi-task loss, class weights for the binary tasks, and early stopping on mean validation AUC.
- **Evaluation** (`src/metrics.py`): Per-task probability-based ROC AUC; binary and multi-class support.

## What I would flag about the original experiments

The competition-time validation split was drawn at the sample level (at one stage from synthetically augmented feature rows), so recordings from the same player could appear in both training and validation. Local scores from that setup overstate how well the models generalise to new players, so they are not reported here. The player-disjoint split in this repository was introduced in a later cleanup, after the competition.

## My contribution

Participated in the full modeling workflow: dataset exploration and preprocessing, feature engineering, model experimentation, validation, and submission preparation. This repository focuses on the code and engineering decisions relevant to an AI/ML engineering interview.

## Reproducible smoke tests (synthetic data only)

```bash
python -m pip install -r requirements.txt
python -m pytest -q
```

This runs small synthetic tests without any original competition data; GitHub Actions runs the same tests on every push. The training scripts are **not directly runnable without your own data** prepared in the same schema:

```bash
python -m src.train_catboost --train path/to/train.csv --val path/to/val.csv
python -m src.train_ft_transformer --train path/to/train.csv --val path/to/val.csv
```

## Repository layout

```text
src/
  preprocess.py         Six-axis IMU statistical feature extraction
  split_by_player.py    Player-level data splitting
  ft_transformer.py     Multi-task Transformer model excerpt
  train_catboost.py     Example CatBoost training / validation
  train_ft_transformer.py  FT-Transformer training with early stopping
  metrics.py            Probability-based ROC AUC
tests/
  test_showcase.py      Synthetic unit tests
  test_training.py      Synthetic end-to-end training test
```

## Important limits

- This portfolio **does not claim any particular official leaderboard score**. The award information should be supported with an official certificate or public organizer announcement if requested.
- Only a **representative** set of algorithms and implementation ideas is included. Model training configs are not guaranteed to reproduce the exact original competition results.
- The original data source's redistribution terms have not been verified. **No competition data or model artifacts are included.**
- Code was adapted from a **team repository**; confirm that the team members agree to a public code excerpt before publishing.
- There is no explicit license in this showcase. Do not add an open-source license without determining ownership and receiving the needed permissions.

## Tech stack

Python · NumPy · pandas · scikit-learn · CatBoost · PyTorch · pytest
