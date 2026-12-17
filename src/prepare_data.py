"""Task 1 - Dataset preparation.

Downloads Rapidata/Animals-10 from Hugging Face, creates a stratified
70/15/15 train/validation/test split with random_state=42, checks that the
three subsets are mutually exclusive, and saves the split so every later
script (training, evaluation, agent tests) uses exactly the same images.

Usage:
    python src/prepare_data.py
"""

import argparse
import json
from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from config import (
    CLASS_NAMES, DATASET_NAME, HF_CACHE_DIR, RESULTS_DIR, SEED, SPLIT_CSV,
    SPLIT_FILE, SPLITS_DIR, TEST_RATIO, TRAIN_RATIO, VAL_RATIO,
)
from utils import save_environment_info, set_seed


def load_labels():
    """Return the dataset (images are decoded lazily) and its label array."""
    from datasets import load_dataset

    ds = load_dataset(DATASET_NAME, split="train", cache_dir=str(HF_CACHE_DIR))
    names = ds.features["label"].names
    assert names == CLASS_NAMES, f"Unexpected class order: {names}"
    # Reading only the label column avoids decoding 23k images.
    labels = np.asarray(ds["label"])
    return ds, labels


def stratified_split(labels: np.ndarray, seed: int = SEED):
    """70% train, then the remaining 30% is split equally into val and test.

    Both steps are stratified on the class label, so each subset keeps
    (approximately) the original class proportions.
    """
    indices = np.arange(len(labels))
    holdout_ratio = VAL_RATIO + TEST_RATIO  # 0.30

    train_idx, temp_idx = train_test_split(
        indices,
        test_size=holdout_ratio,
        stratify=labels,
        random_state=seed,
        shuffle=True,
    )
    val_idx, test_idx = train_test_split(
        temp_idx,
        test_size=TEST_RATIO / holdout_ratio,  # 0.5
        stratify=labels[temp_idx],
        random_state=seed,
        shuffle=True,
    )
    return np.sort(train_idx), np.sort(val_idx), np.sort(test_idx)


def check_split(train_idx, val_idx, test_idx, n_total):
    s_train, s_val, s_test = set(train_idx), set(val_idx), set(test_idx)
    assert not (s_train & s_val), "train and val overlap"
    assert not (s_train & s_test), "train and test overlap"
    assert not (s_val & s_test), "val and test overlap"
    assert len(s_train) + len(s_val) + len(s_test) == n_total, "images lost"


def distribution_table(labels, splits: dict) -> pd.DataFrame:
    rows = []
    for cls_id, cls_name in enumerate(CLASS_NAMES):
        row = {"class_id": cls_id, "class": cls_name,
               "total": int((labels == cls_id).sum())}
        for name, idx in splits.items():
            count = int((labels[idx] == cls_id).sum())
            row[f"{name}_count"] = count
            row[f"{name}_pct"] = round(100 * count / len(idx), 2)
        rows.append(row)
    df = pd.DataFrame(rows)
    total = {"class_id": -1, "class": "TOTAL", "total": int(len(labels))}
    for name, idx in splits.items():
        total[f"{name}_count"] = len(idx)
        total[f"{name}_pct"] = round(100 * len(idx) / len(labels), 2)
    return pd.concat([df, pd.DataFrame([total])], ignore_index=True)


def plot_distribution(df: pd.DataFrame, path):
    df = df[df["class_id"] >= 0]
    x = np.arange(len(df))
    w = 0.27
    fig, ax = plt.subplots(figsize=(11, 4.5))
    for i, name in enumerate(["train", "val", "test"]):
        ax.bar(x + (i - 1) * w, df[f"{name}_pct"], w, label=name)
    ax.set_xticks(x, df["class"], rotation=30, ha="right")
    ax.set_ylabel("% of subset")
    ax.set_title("Class distribution per split (stratified, seed 42)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    set_seed(args.seed)
    SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Loading {DATASET_NAME} ...")
    ds, labels = load_labels()
    print(f"  {len(labels)} images, class counts: "
          f"{ {CLASS_NAMES[k]: v for k, v in sorted(Counter(labels).items())} }")

    train_idx, val_idx, test_idx = stratified_split(labels, args.seed)
    check_split(train_idx, val_idx, test_idx, len(labels))
    splits = {"train": train_idx, "val": val_idx, "test": test_idx}

    # 1) JSON with the index lists (used by the training / eval code).
    payload = {
        "dataset": DATASET_NAME,
        "dataset_fingerprint": getattr(ds, "_fingerprint", None),
        "num_images": int(len(labels)),
        "seed": args.seed,
        "ratios": {"train": TRAIN_RATIO, "val": VAL_RATIO, "test": TEST_RATIO},
        "method": "sklearn.model_selection.train_test_split, stratified, "
                  "70% train first, then remaining 30% split 50/50 into val/test",
        "class_names": CLASS_NAMES,
        "sizes": {k: int(len(v)) for k, v in splits.items()},
        "indices": {k: v.tolist() for k, v in splits.items()},
    }
    SPLIT_FILE.write_text(json.dumps(payload))

    # 2) Human-readable CSV: one row per image.
    split_col = np.empty(len(labels), dtype=object)
    for name, idx in splits.items():
        split_col[idx] = name
    pd.DataFrame({
        "dataset_index": np.arange(len(labels)),
        "label_id": labels,
        "label": [CLASS_NAMES[i] for i in labels],
        "split": split_col,
    }).to_csv(SPLIT_CSV, index=False)

    # 3) Class distribution table + plot for the report.
    table = distribution_table(labels, splits)
    table.to_csv(RESULTS_DIR / "split_distribution.csv", index=False)
    plot_distribution(table, RESULTS_DIR / "split_distribution.png")

    # 4) Hardware / software versions for the report.
    save_environment_info(RESULTS_DIR / "environment_prepare_data.json")

    print("\nSplit sizes:", payload["sizes"])
    print(table.to_string(index=False))
    print(f"\nSaved: {SPLIT_FILE}\n       {SPLIT_CSV}\n"
          f"       {RESULTS_DIR / 'split_distribution.csv'} (+ .png)")


if __name__ == "__main__":
    main()
