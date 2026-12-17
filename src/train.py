"""Task 2 - Fine-tune a pretrained CNN on Animals-10.

* trains on the training split only (with augmentation),
* monitors training and validation loss / accuracy / macro-F1 every epoch,
* keeps the checkpoint with the best VALIDATION macro-F1 (model selection),
* never touches the test split (that is evaluate.py's job).

Usage (Colab GPU):
    python src/train.py --arch resnet18 --epochs 10
Quick smoke test on CPU:
    python src/train.py --epochs 1 --limit 200 --no-pretrained
"""

import argparse
import json
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from config import CLASS_NAMES, IMAGE_SIZE, MODELS_DIR, RESULTS_DIR, SEED
from data import get_datasets, load_split
from model import SUPPORTED_ARCHS, build_model
from utils import get_device, make_generator, save_environment_info, seed_worker, set_seed


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--arch", default="resnet18", choices=SUPPORTED_ARCHS)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--patience", type=int, default=3,
                   help="early stopping: epochs without val macro-F1 improvement")
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--limit", type=int, default=0,
                   help="debug: use only N random images per split (0 = all)")
    p.add_argument("--no-pretrained", action="store_true",
                   help="debug only: random init instead of ImageNet weights")
    return p.parse_args()


def subsample(dataset, n, seed=SEED):
    rng = np.random.default_rng(seed)
    keep = rng.choice(len(dataset.indices), size=min(n, len(dataset.indices)),
                      replace=False)
    dataset.indices = [dataset.indices[i] for i in sorted(keep)]
    return dataset


def run_epoch(model, loader, criterion, device, optimizer=None, scaler=None):
    """One pass over `loader`. Trains if an optimizer is given, else evaluates."""
    training = optimizer is not None
    model.train(training)
    total_loss, y_true, y_pred = 0.0, [], []
    use_amp = device.type == "cuda"

    for images, labels, _ in tqdm(loader, leave=False,
                                  desc="train" if training else "val"):
        images, labels = images.to(device, non_blocking=True), labels.to(device)
        with torch.set_grad_enabled(training), \
             torch.autocast(device_type=device.type, enabled=use_amp):
            logits = model(images)
            loss = criterion(logits, labels)
        if training:
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        total_loss += loss.item() * images.size(0)
        y_true.extend(labels.tolist())
        y_pred.extend(logits.argmax(1).tolist())

    y_true, y_pred = np.array(y_true), np.array(y_pred)
    return {
        "loss": total_loss / len(y_true),
        "acc": float((y_true == y_pred).mean()),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
    }


def plot_curves(history: pd.DataFrame, path):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    ep = history["epoch"]
    axes[0].plot(ep, history["train_loss"], "o-", label="train")
    axes[0].plot(ep, history["val_loss"], "o-", label="validation")
    axes[0].set(title="Loss", xlabel="epoch", ylabel="cross-entropy")
    axes[1].plot(ep, history["train_acc"], "o-", label="train acc")
    axes[1].plot(ep, history["val_acc"], "o-", label="val acc")
    axes[1].plot(ep, history["val_macro_f1"], "s--", label="val macro-F1")
    axes[1].set(title="Accuracy / macro-F1", xlabel="epoch")
    for ax in axes:
        ax.grid(alpha=0.3)
        ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    args = parse_args()
    set_seed(SEED)
    device = get_device()
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    env = save_environment_info(RESULTS_DIR / "environment_train.json")
    print(f"Device: {device} | torch {env['torch_version']} | "
          f"GPU: {env.get('gpu_name', 'none')}")

    ds = get_datasets()
    if args.limit:
        for name in ("train", "val"):
            subsample(ds[name], args.limit)
    loader_kw = dict(batch_size=args.batch_size, num_workers=args.num_workers,
                     worker_init_fn=seed_worker, pin_memory=device.type == "cuda")
    train_loader = DataLoader(ds["train"], shuffle=True,
                              generator=make_generator(), **loader_kw)
    val_loader = DataLoader(ds["val"], shuffle=False, **loader_kw)
    print(f"Train images: {len(ds['train'])} | Val images: {len(ds['val'])}")

    model = build_model(args.arch, pretrained=not args.no_pretrained).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr,
                                  weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.amp.GradScaler(device.type, enabled=device.type == "cuda")

    config = {
        "arch": args.arch,
        "pretrained_weights": None if args.no_pretrained else "IMAGENET1K_V1",
        "num_classes": len(CLASS_NAMES),
        "class_names": CLASS_NAMES,
        "image_size": IMAGE_SIZE,
        "batch_size": args.batch_size,
        "epochs_max": args.epochs,
        "optimizer": "AdamW",
        "learning_rate": args.lr,
        "weight_decay": args.weight_decay,
        "lr_scheduler": f"CosineAnnealingLR(T_max={args.epochs})",
        "loss": "CrossEntropyLoss",
        "early_stopping_patience": args.patience,
        "model_selection_metric": "val_macro_f1",
        "mixed_precision": device.type == "cuda",
        "train_augmentation": "RandomResizedCrop(224, scale=(0.7,1)), "
                              "HorizontalFlip, Rotation(15), ColorJitter(0.2)",
        "seed": SEED,
        "train_size": len(ds["train"]),
        "val_size": len(ds["val"]),
        "limit": args.limit,
        "device": str(device),
    }

    history, best_f1, best_epoch, bad_epochs = [], -1.0, 0, 0
    ckpt_path = MODELS_DIR / "best_model.pt"
    t0 = time.time()

    for epoch in range(1, args.epochs + 1):
        tr = run_epoch(model, train_loader, criterion, device, optimizer, scaler)
        va = run_epoch(model, val_loader, criterion, device)
        scheduler.step()
        row = {"epoch": epoch, "lr": optimizer.param_groups[0]["lr"],
               **{f"train_{k}": v for k, v in tr.items()},
               **{f"val_{k}": v for k, v in va.items()}}
        history.append(row)
        improved = va["macro_f1"] > best_f1
        print(f"Epoch {epoch:2d}/{args.epochs} | "
              f"train loss {tr['loss']:.4f} acc {tr['acc']:.4f} | "
              f"val loss {va['loss']:.4f} acc {va['acc']:.4f} "
              f"F1 {va['macro_f1']:.4f}" + ("  <- best" if improved else ""))

        if improved:
            best_f1, best_epoch, bad_epochs = va["macro_f1"], epoch, 0
            torch.save({"model_state": model.state_dict(), "config": config,
                        "epoch": epoch, "val_metrics": va}, ckpt_path)
        else:
            bad_epochs += 1
            if bad_epochs >= args.patience:
                print(f"Early stopping: no improvement for {args.patience} epochs.")
                break

    elapsed = time.time() - t0
    hist_df = pd.DataFrame(history)
    hist_df.to_csv(RESULTS_DIR / "training_history.csv", index=False)
    plot_curves(hist_df, RESULTS_DIR / "training_curves.png")
    config.update({"best_epoch": best_epoch, "best_val_macro_f1": best_f1,
                   "epochs_run": len(history),
                   "training_time_min": round(elapsed / 60, 2),
                   "split_sizes": load_split()["sizes"]})
    (RESULTS_DIR / "training_config.json").write_text(json.dumps(config, indent=2))

    print(f"\nBest val macro-F1 {best_f1:.4f} at epoch {best_epoch} "
          f"({elapsed / 60:.1f} min). Checkpoint: {ckpt_path}")


if __name__ == "__main__":
    main()
