"""Choose the agent's confidence threshold on the VALIDATION split.

For each candidate threshold t, a prediction is "accepted" if its softmax
confidence >= t and flagged "uncertain" otherwise. We report

* coverage            share of images accepted
* accepted_accuracy   accuracy among accepted predictions
* errors_caught       share of all wrong predictions that get flagged
* correct_flagged     share of correct predictions flagged (false alarms)

The test split is NOT used here, so the threshold choice stays unbiased.

Usage:
    python src/evaluate.py --split val      # creates results/val_predictions.csv
    python src/select_threshold.py
"""

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import RESULTS_DIR

TARGET_ACCEPTED_ACCURACY = 0.99


def sweep(df: pd.DataFrame, thresholds) -> pd.DataFrame:
    rows = []
    n_wrong = (~df["correct"]).sum()
    n_right = df["correct"].sum()
    for t in thresholds:
        acc = df["confidence"] >= t
        rows.append({
            "threshold": round(float(t), 2),
            "coverage": acc.mean(),
            "accepted_accuracy": df.loc[acc, "correct"].mean() if acc.any() else np.nan,
            "errors_caught": (~acc & ~df["correct"]).sum() / max(n_wrong, 1),
            "correct_flagged": (~acc & df["correct"]).sum() / max(n_right, 1),
        })
    return pd.DataFrame(rows)


def main():
    df = pd.read_csv(RESULTS_DIR / "val_predictions.csv")
    table = sweep(df, np.arange(0.30, 1.00, 0.05))
    table.round(4).to_csv(RESULTS_DIR / "threshold_sweep_val.csv", index=False)

    # Smallest threshold whose accepted predictions reach the target accuracy:
    # it keeps as many confident predictions as possible.
    ok = table[table["accepted_accuracy"] >= TARGET_ACCEPTED_ACCURACY]
    chosen = float(ok["threshold"].min()) if len(ok) else 0.9
    row = table[table["threshold"] == chosen].iloc[0].to_dict()
    (RESULTS_DIR / "confidence_threshold.json").write_text(json.dumps(
        {"threshold": chosen, "selected_on": "validation split",
         "rule": f"smallest t with accepted accuracy >= {TARGET_ACCEPTED_ACCURACY}",
         **{k: round(float(v), 4) for k, v in row.items() if k != "threshold"}}, indent=2))

    fig, ax = plt.subplots(figsize=(7, 4))
    for col in ["coverage", "accepted_accuracy", "errors_caught", "correct_flagged"]:
        ax.plot(table["threshold"], table[col], "o-", ms=3, label=col)
    ax.axvline(chosen, color="grey", ls="--", label=f"chosen t={chosen}")
    ax.set(xlabel="confidence threshold", title="Threshold sweep (validation split)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "threshold_sweep_val.png", dpi=150)

    print(table.round(4).to_string(index=False))
    print(f"\nChosen threshold: {chosen}  ->  {row}")


if __name__ == "__main__":
    main()
