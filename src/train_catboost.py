"""Representative CatBoost multitask baseline. Requires the competition feature CSVs.

Adapted from train_CatBoost.py in the private competition repository.
Data files are intentionally not distributed in this showcase.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.metrics import roc_auc_score

TASK_CLASSES = {"gender": 2, "hold racket handed": 2, "play years": 3, "level": 4}


def prepare(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    y = frame[list(TASK_CLASSES)].copy()
    y["gender"] = 2 - y["gender"]
    y["hold racket handed"] = 2 - y["hold racket handed"]
    y["level"] -= 2
    X = frame.drop(columns=["unique_id", "player_id", *TASK_CLASSES])
    return X, y


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--val", type=Path, required=True)
    args = parser.parse_args()
    train, val = pd.read_csv(args.train), pd.read_csv(args.val)
    x_train, y_train = prepare(train)
    x_val, y_val = prepare(val)
    categorical = ["mode"] if "mode" in x_train else []

    for task, n_classes in TASK_CLASSES.items():
        model = CatBoostClassifier(
            iterations=200, learning_rate=0.001, depth=5,
            cat_features=categorical, verbose=False, random_seed=42,
        )
        model.fit(x_train, y_train[task], eval_set=(x_val, y_val[task]))
        proba = model.predict_proba(x_val)
        if n_classes == 2:
            auc = roc_auc_score(y_val[task], proba[:, 1])
        else:
            auc = roc_auc_score(y_val[task], proba, multi_class="ovr", average="macro")
        print(f"{task}: ROC AUC {auc:.4f}")


if __name__ == "__main__":
    main()
