"""Task 2 - Final evaluation of the selected checkpoint.

Reports accuracy, macro precision / recall / F1, a per-class report and the
confusion matrix. Run it ONCE on the test split after model selection is
finished; `--split val` is available for sanity checks.

Usage:
    python src/evaluate.py --split test
"""

import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    ConfusionMatrixDisplay, accuracy_score, classification_report,
    confusion_matrix, precision_recall_fscore_support,
)
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from classify import AnimalClassifier
from config import MODELS_DIR, RESULTS_DIR
from data import get_datasets


@torch.no_grad()
def predict_loader(model, loader, device):
    idxs, y_true, y_pred, conf = [], [], [], []
    for images, labels, idx in tqdm(loader, desc="evaluating"):
        probs = torch.softmax(model(images.to(device)), dim=1).cpu()
        p, pred = probs.max(1)
        idxs += idx.tolist()
        y_true += labels.tolist()
        y_pred += pred.tolist()
        conf += p.tolist()
    return np.array(idxs), np.array(y_true), np.array(y_pred), np.array(conf)


def save_confusion(cm, names, path, normalize):
    data = cm.astype(float) / cm.sum(1, keepdims=True) if normalize else cm
    fig, ax = plt.subplots(figsize=(9, 8))
    ConfusionMatrixDisplay(data, display_labels=names).plot(
        ax=ax, cmap="Blues", xticks_rotation=45,
        values_format=".2f" if normalize else "d", colorbar=False)
    ax.set_title("Confusion matrix (row-normalised)" if normalize
                 else "Confusion matrix (counts)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--split", default="test", choices=["val", "test"])
    p.add_argument("--checkpoint", default=str(MODELS_DIR / "best_model.pt"))
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--num-workers", type=int, default=2)
    args = p.parse_args()

    clf = AnimalClassifier(args.checkpoint)
    names = clf.class_names
    loader = DataLoader(get_datasets()[args.split], batch_size=args.batch_size,
                        shuffle=False, num_workers=args.num_workers)
    idxs, y_true, y_pred, conf = predict_loader(clf.model, loader, clf.device)

    prec, rec, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0)
    metrics = {
        "split": args.split,
        "num_images": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(prec),
        "macro_recall": float(rec),
        "macro_f1": float(f1),
        "mean_confidence_correct": float(conf[y_true == y_pred].mean()),
        "mean_confidence_wrong": float(conf[y_true != y_pred].mean())
        if (y_true != y_pred).any() else None,
    }
    report = classification_report(y_true, y_pred, labels=range(len(names)),
                                   target_names=names, digits=4, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=range(len(names)))

    out = RESULTS_DIR
    (out / f"{args.split}_metrics.json").write_text(json.dumps(metrics, indent=2))
    (out / f"{args.split}_classification_report.txt").write_text(report)
    pd.DataFrame(cm, index=names, columns=names).to_csv(
        out / f"{args.split}_confusion_matrix.csv")
    suffix = "" if args.split == "test" else f"_{args.split}"
    save_confusion(cm, names, out / f"confusion_matrix{suffix}.png", normalize=False)
    save_confusion(cm, names, out / f"confusion_matrix_normalized{suffix}.png",
                   normalize=True)
    # Per-image predictions: reused later to pick images for the agent tests.
    pd.DataFrame({
        "dataset_index": idxs, "true": [names[i] for i in y_true],
        "pred": [names[i] for i in y_pred], "confidence": conf,
        "correct": y_true == y_pred,
    }).to_csv(out / f"{args.split}_predictions.csv", index=False)

    print(json.dumps(metrics, indent=2))
    print(report)


if __name__ == "__main__":
    main()
