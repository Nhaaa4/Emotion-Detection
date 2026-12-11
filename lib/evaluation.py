"""Scoring and saved predictions, shared by notebooks 03 to 06."""
from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

LABELS = ["anger", "joy", "optimism", "sadness"]  # label 0, 1, 2, 3
RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"


def scores(y_true, y_pred):
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro"),
    }


def save_predictions(model, family, y_val, y_test, runs):
    """Save the predictions of one model as one CSV file in results/, for notebook 06.

    runs: {seed: (validation predictions, test predictions)}
    """
    parts = []
    for seed, (pred_val, pred_test) in runs.items():
        for split, y_true, y_pred in (("val", y_val, pred_val), ("test", y_test, pred_test)):
            parts.append(pd.DataFrame({
                "model": model, "family": family, "seed": seed, "split": split,
                "row": range(len(y_true)), "label": y_true, "pred": y_pred,
            }))
    RESULTS_DIR.mkdir(exist_ok=True)
    name = model.lower().replace(" + ", "_").replace(" ", "_")
    pd.concat(parts).to_csv(RESULTS_DIR / f"{name}.csv", index=False)


def load_predictions():
    files = sorted(RESULTS_DIR.glob("*.csv"))
    if not files:
        raise FileNotFoundError("No saved predictions: run notebooks 03, 04 and 05 first.")
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
