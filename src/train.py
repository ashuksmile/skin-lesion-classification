"""
Training script (two-stage transfer learning, early stopping, LR scheduling).

Examples
--------
    python -m src.train --model efficientnet_b0
    python -m src.train --model resnet50 --epochs 25 --batch-size 32
    python -m src.train --model all
    python -m src.train --model efficientnet_b0 --smoke-test      # 2-minute pipeline check

Training protocol
-----------------
* Loss        : cross-entropy with inverse-frequency class weights (imbalance handling).
                With --sampler a weighted random sampler is used instead (never both).
* Optimiser   : AdamW (Loshchilov & Hutter, 2019).
* Stage 1     : backbone frozen, head trained for --freeze-epochs at lr=1e-3 (pretrained only).
* Stage 2     : all layers unfrozen, lr=1e-4.
* Scheduler   : ReduceLROnPlateau on validation macro-F1 (factor 0.5).
* Early stop  : stop when validation macro-F1 does not improve for --patience epochs (stage 2).
* Checkpoint  : the epoch with the best validation macro-F1 is saved to models/<model>_best.pth.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from itertools import islice
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402
from src.data_preprocessing import compute_class_weights  # noqa: E402
from src.dataset_loader import get_dataloaders  # noqa: E402
from src.model import build_model, count_parameters, freeze_backbone, save_checkpoint  # noqa: E402


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def make_scaler(enabled: bool):
    if not enabled:
        return None
    try:
        return torch.amp.GradScaler("cuda")
    except AttributeError:  # older torch
        return torch.cuda.amp.GradScaler()


def run_epoch(model, loader, criterion, device, optimizer=None, scaler=None, max_batches=None):
    """One pass over `loader`. Trains if an optimizer is given, otherwise evaluates."""
    train = optimizer is not None
    model.train(train)
    use_amp = device.type == "cuda"
    total_loss, n = 0.0, 0
    preds, labels = [], []
    batches = islice(loader, max_batches) if max_batches else loader
    with torch.set_grad_enabled(train):
        for x, y in batches:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            if train:
                optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=use_amp):
                out = model(x)
                loss = criterion(out, y)
            if train:
                if scaler is not None:
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()
            total_loss += loss.item() * x.size(0)
            n += x.size(0)
            preds.append(out.argmax(1).detach().cpu())
            labels.append(y.detach().cpu())
    preds, labels = torch.cat(preds).numpy(), torch.cat(labels).numpy()
    return {
        "loss": total_loss / max(n, 1),
        "acc": float((preds == labels).mean()),
        "macro_f1": float(f1_score(labels, preds, average="macro", zero_division=0)),
    }


def _make_optimizer(model, name, stage):
    if name == "custom_cnn":
        lr = config.LR_CUSTOM
        params = model.parameters()
    elif stage == 1:
        freeze_backbone(model, name, True)
        lr = config.LR_HEAD
        params = [p for p in model.parameters() if p.requires_grad]
    else:
        freeze_backbone(model, name, False)
        lr = config.LR_FINETUNE
        params = model.parameters()
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=config.WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, mode="max", factor=config.SCHED_FACTOR, patience=config.SCHED_PATIENCE)
    return opt, sched


def plot_history(history: dict, out_dir: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ep = range(1, len(history["train_loss"]) + 1)

    def _plot(series, title, ylabel, fname):
        plt.figure(figsize=(6, 4))
        for label, key in series:
            plt.plot(ep, history[key], marker="o", markersize=3, label=label)
        plt.xlabel("Epoch")
        plt.ylabel(ylabel)
        plt.title(title)
        plt.grid(alpha=0.3)
        plt.legend()
        plt.tight_layout()
        plt.savefig(out_dir / fname, dpi=200)
        plt.close()

    _plot([("Train", "train_acc"), ("Validation", "val_acc")],
          "Training vs validation accuracy", "Accuracy", "training_accuracy.png")
    _plot([("Train", "train_loss"), ("Validation", "val_loss")],
          "Training vs validation loss", "Loss", "training_loss.png")
    _plot([("Validation", "val_acc")], "Validation accuracy", "Accuracy", "validation_accuracy.png")
    _plot([("Validation macro-F1", "val_f1")], "Validation macro-F1", "Macro-F1", "validation_macro_f1.png")


def train_model(name: str, args) -> dict:
    set_seed(args.seed)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    tag = f"{name}_smoke" if args.smoke_test else name
    out_dir = config.RESULTS_DIR / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n=== Training {name} on {device} ===")

    train_loader, val_loader, _, train_df = get_dataloaders(
        args.batch_size, args.img_size, args.num_workers, use_sampler=args.sampler)
    max_batches = 5 if args.smoke_test else None
    epochs = 2 if args.smoke_test else args.epochs
    freeze_epochs = 1 if args.smoke_test else args.freeze_epochs

    class_w = compute_class_weights(train_df)
    weight_tensor = None if args.sampler else torch.tensor(class_w, device=device)
    criterion = nn.CrossEntropyLoss(weight=weight_tensor)

    pretrained = name != "custom_cnn"
    model = build_model(name, pretrained=pretrained).to(device)
    stage = 1 if (pretrained and freeze_epochs > 0) else 2
    optimizer, scheduler = _make_optimizer(model, name, stage)
    scaler = make_scaler(device.type == "cuda")

    history = {k: [] for k in ("train_loss", "train_acc", "val_loss", "val_acc", "val_f1", "lr", "stage")}
    best_f1, best_epoch, bad_epochs = -1.0, 0, 0
    ckpt_path = config.MODELS_DIR / f"{tag}_best.pth"
    t0 = time.time()

    for epoch in range(1, epochs + 1):
        if stage == 1 and epoch > freeze_epochs:
            stage = 2
            optimizer, scheduler = _make_optimizer(model, name, stage)
            bad_epochs = 0
            print("--- unfroze backbone: fine-tuning all layers ---")

        tr = run_epoch(model, train_loader, criterion, device, optimizer, scaler, max_batches)
        va = run_epoch(model, val_loader, criterion, device, max_batches=max_batches)
        scheduler.step(va["macro_f1"])
        lr_now = optimizer.param_groups[0]["lr"]

        for k, v in (("train_loss", tr["loss"]), ("train_acc", tr["acc"]), ("val_loss", va["loss"]),
                     ("val_acc", va["acc"]), ("val_f1", va["macro_f1"]), ("lr", lr_now), ("stage", stage)):
            history[k].append(v)
        print(f"epoch {epoch:02d}/{epochs} [stage {stage}] "
              f"train loss {tr['loss']:.4f} acc {tr['acc']:.4f} | "
              f"val loss {va['loss']:.4f} acc {va['acc']:.4f} macroF1 {va['macro_f1']:.4f} | lr {lr_now:.2e}")

        if va["macro_f1"] > best_f1 + 1e-4:
            best_f1, best_epoch, bad_epochs = va["macro_f1"], epoch, 0
            save_checkpoint(ckpt_path, model, name, epoch=epoch, val_macro_f1=best_f1,
                            img_size=args.img_size)
        elif stage == 2:
            bad_epochs += 1
            if bad_epochs >= args.patience:
                print(f"Early stopping: no val macro-F1 improvement for {args.patience} epochs.")
                break

    elapsed = time.time() - t0
    summary = {
        "model": name, "best_epoch": best_epoch, "best_val_macro_f1": best_f1,
        "epochs_run": len(history["train_loss"]), "train_time_sec": round(elapsed, 1),
        "device": str(device), "params": count_parameters(build_model(name, pretrained=False)),
        "args": vars(args), "class_weights": None if args.sampler else class_w.tolist(),
        "smoke_test": bool(args.smoke_test), "history": history,
    }
    with open(out_dir / "history.json", "w") as f:
        json.dump(summary, f, indent=2)
    plot_history(history, out_dir)
    print(f"Best epoch {best_epoch} (val macro-F1 {best_f1:.4f}). Checkpoint: {ckpt_path}")
    return summary


def parse_args():
    p = argparse.ArgumentParser(description="Train skin lesion classifiers on HAM10000")
    p.add_argument("--model", default="efficientnet_b0", choices=config.MODEL_NAMES + ["all"])
    p.add_argument("--epochs", type=int, default=config.EPOCHS)
    p.add_argument("--batch-size", type=int, default=config.BATCH_SIZE)
    p.add_argument("--img-size", type=int, default=config.IMG_SIZE)
    p.add_argument("--freeze-epochs", type=int, default=config.FREEZE_EPOCHS)
    p.add_argument("--patience", type=int, default=config.EARLY_STOP_PATIENCE)
    p.add_argument("--seed", type=int, default=config.SEED)
    p.add_argument("--num-workers", type=int, default=None)
    p.add_argument("--sampler", action="store_true",
                   help="use WeightedRandomSampler instead of class-weighted loss")
    p.add_argument("--device", default=None, help="cpu or cuda (default: auto)")
    p.add_argument("--smoke-test", action="store_true",
                   help="tiny run (2 epochs x 5 batches) just to verify the pipeline")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    names = config.MODEL_NAMES if args.model == "all" else [args.model]
    for n in names:
        train_model(n, args)
