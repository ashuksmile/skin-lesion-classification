"""
Evaluation on the held-out TEST split.

    python -m src.evaluate --model efficientnet_b0
    python -m src.evaluate --model all          # evaluate every trained model, then compare
    python -m src.evaluate --compare-only       # rebuild the comparison table from saved metrics

Metrics (multi-class, computed one-vs-rest from the confusion matrix):
  accuracy, balanced accuracy, per-class precision / recall(=sensitivity) / specificity / F1,
  macro & weighted F1, one-vs-rest ROC-AUC (per class and macro), and a bootstrap 95% CI for
  accuracy and macro-F1. Melanoma sensitivity/specificity are reported explicitly.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (balanced_accuracy_score, classification_report, confusion_matrix,
                             f1_score, roc_auc_score, roc_curve)

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402
from src.dataset_loader import get_dataloaders  # noqa: E402
from src.model import load_checkpoint  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import seaborn as sns  # noqa: E402


@torch.no_grad()
def predict_loader(model, loader, device):
    model.eval()
    probs, labels = [], []
    for x, y in loader:
        out = model(x.to(device))
        probs.append(torch.softmax(out.float(), dim=1).cpu())
        labels.append(y)
    return torch.cat(probs).numpy(), torch.cat(labels).numpy()


def compute_metrics(y_true: np.ndarray, probs: np.ndarray, n_boot: int = 1000, seed: int = 0) -> dict:
    k = len(config.CLASSES)
    y_pred = probs.argmax(1)
    cm = confusion_matrix(y_true, y_pred, labels=list(range(k)))
    per_class = {}
    for i, c in enumerate(config.CLASSES):
        tp = cm[i, i]
        fn = cm[i].sum() - tp
        fp = cm[:, i].sum() - tp
        tn = cm.sum() - tp - fn - fp
        prec = tp / (tp + fp) if tp + fp else 0.0
        sens = tp / (tp + fn) if tp + fn else 0.0
        spec = tn / (tn + fp) if tn + fp else 0.0
        f1 = 2 * prec * sens / (prec + sens) if prec + sens else 0.0
        present = (y_true == i).any() and (y_true != i).any()
        auc = float(roc_auc_score((y_true == i).astype(int), probs[:, i])) if present else float("nan")
        per_class[c] = {"precision": prec, "sensitivity_recall": sens, "specificity": spec,
                        "f1": f1, "auc": auc, "support": int(cm[i].sum())}

    acc = float((y_pred == y_true).mean())
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))
    aucs = [v["auc"] for v in per_class.values() if not np.isnan(v["auc"])]

    rng = np.random.default_rng(seed)
    accs, f1s = [], []
    n = len(y_true)
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        accs.append((y_pred[idx] == y_true[idx]).mean())
        f1s.append(f1_score(y_true[idx], y_pred[idx], average="macro", zero_division=0))

    return {
        "n_test": int(n),
        "accuracy": acc,
        "accuracy_ci95": [float(np.percentile(accs, 2.5)), float(np.percentile(accs, 97.5))],
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_precision": float(np.mean([v["precision"] for v in per_class.values()])),
        "macro_recall": float(np.mean([v["sensitivity_recall"] for v in per_class.values()])),
        "macro_f1": macro_f1,
        "macro_f1_ci95": [float(np.percentile(f1s, 2.5)), float(np.percentile(f1s, 97.5))],
        "weighted_f1": weighted_f1,
        "macro_auc": float(np.mean(aucs)) if aucs else float("nan"),
        "melanoma": per_class["mel"],
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
    }


def save_confusion_matrix(cm, out_path: Path, title: str) -> None:
    cm = np.array(cm)
    norm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=config.CLASSES,
                yticklabels=config.CLASSES, ax=axes[0], cbar=False)
    axes[0].set_title("Counts")
    sns.heatmap(norm, annot=True, fmt=".2f", cmap="Blues", vmin=0, vmax=1,
                xticklabels=config.CLASSES, yticklabels=config.CLASSES, ax=axes[1], cbar=False)
    axes[1].set_title("Row-normalised (per-class recall)")
    for ax in axes:
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def save_roc_curves(y_true, probs, out_path: Path, title: str) -> None:
    plt.figure(figsize=(6.5, 5.5))
    for i, c in enumerate(config.CLASSES):
        if not ((y_true == i).any() and (y_true != i).any()):
            continue
        fpr, tpr, _ = roc_curve((y_true == i).astype(int), probs[:, i])
        auc = roc_auc_score((y_true == i).astype(int), probs[:, i])
        lw = 2.8 if c == "mel" else 1.3
        plt.plot(fpr, tpr, lw=lw, label=f"{c} (AUC={auc:.3f})")
    plt.plot([0, 1], [0, 1], "k--", lw=0.8)
    plt.xlabel("False positive rate (1 - specificity)")
    plt.ylabel("True positive rate (sensitivity)")
    plt.title(title)
    plt.legend(loc="lower right", fontsize=8)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def write_report(metrics: dict, y_true, probs, out_path: Path, model_name: str) -> None:
    y_pred = probs.argmax(1)
    base = classification_report(y_true, y_pred, labels=list(range(len(config.CLASSES))),
                                 target_names=config.CLASSES, digits=4, zero_division=0)
    lines = [f"Model: {model_name}   |   Test images: {metrics['n_test']}", "", base,
             "Per-class sensitivity / specificity / AUC (one-vs-rest)",
             f"{'class':8s}{'sens':>9s}{'spec':>9s}{'AUC':>9s}{'support':>9s}"]
    for c, v in metrics["per_class"].items():
        lines.append(f"{c:8s}{v['sensitivity_recall']:9.4f}{v['specificity']:9.4f}"
                     f"{v['auc']:9.4f}{v['support']:9d}")
    lines += ["",
              f"Accuracy          : {metrics['accuracy']:.4f}  (95% CI {metrics['accuracy_ci95'][0]:.4f}-{metrics['accuracy_ci95'][1]:.4f})",
              f"Balanced accuracy : {metrics['balanced_accuracy']:.4f}",
              f"Macro F1          : {metrics['macro_f1']:.4f}  (95% CI {metrics['macro_f1_ci95'][0]:.4f}-{metrics['macro_f1_ci95'][1]:.4f})",
              f"Weighted F1       : {metrics['weighted_f1']:.4f}",
              f"Macro ROC-AUC     : {metrics['macro_auc']:.4f}",
              f"Melanoma          : sensitivity {metrics['melanoma']['sensitivity_recall']:.4f}, "
              f"specificity {metrics['melanoma']['specificity']:.4f}, AUC {metrics['melanoma']['auc']:.4f}"]
    out_path.write_text("\n".join(lines), encoding="utf-8")


def evaluate_model(name: str, device: torch.device, batch_size: int = config.BATCH_SIZE,
                   tag: str | None = None) -> dict | None:
    tag = tag or name
    ckpt = config.MODELS_DIR / f"{tag}_best.pth"
    if not ckpt.exists():
        print(f"[skip] {ckpt} not found. Train it first: python -m src.train --model {name}")
        return None
    model, meta = load_checkpoint(ckpt, device)
    _, _, test_loader, _ = get_dataloaders(batch_size, meta.get("img_size", config.IMG_SIZE))
    probs, y_true = predict_loader(model, test_loader, device)
    metrics = compute_metrics(y_true, probs)
    metrics.update({"model": name, "best_epoch": meta.get("epoch"),
                    "best_val_macro_f1": meta.get("val_macro_f1")})

    out = config.RESULTS_DIR / tag
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    save_confusion_matrix(metrics["confusion_matrix"], out / "confusion_matrix.png",
                          f"{name}: confusion matrix (test set)")
    save_roc_curves(y_true, probs, out / "roc_curves.png", f"{name}: one-vs-rest ROC (test set)")
    write_report(metrics, y_true, probs, out / "classification_report.txt", name)
    pd.DataFrame(probs, columns=config.CLASSES).assign(true=[config.CLASSES[i] for i in y_true]) \
        .to_csv(out / "test_probabilities.csv", index=False)
    print(f"{name}: acc {metrics['accuracy']:.4f} | macro-F1 {metrics['macro_f1']:.4f} | "
          f"macro-AUC {metrics['macro_auc']:.4f} | mel sens {metrics['melanoma']['sensitivity_recall']:.4f}")
    return metrics


def compare_models() -> pd.DataFrame | None:
    rows = []
    for name in config.MODEL_NAMES:
        p = config.RESULTS_DIR / name / "metrics.json"
        if not p.exists():
            continue
        m = json.loads(p.read_text())
        hist_p = config.RESULTS_DIR / name / "history.json"
        h = json.loads(hist_p.read_text()) if hist_p.exists() else {}
        rows.append({
            "Model": name, "Params (M)": round(h.get("params", {}).get("total", 0) / 1e6, 2),
            "Accuracy": round(m["accuracy"], 4), "Balanced Acc": round(m["balanced_accuracy"], 4),
            "Macro F1": round(m["macro_f1"], 4), "Weighted F1": round(m["weighted_f1"], 4),
            "Macro AUC": round(m["macro_auc"], 4),
            "Mel Sensitivity": round(m["melanoma"]["sensitivity_recall"], 4),
            "Mel Specificity": round(m["melanoma"]["specificity"], 4),
            "Mel AUC": round(m["melanoma"]["auc"], 4),
            "Train time (min)": round(h.get("train_time_sec", 0) / 60, 1),
        })
    if not rows:
        print("No evaluated models found to compare.")
        return None
    df = pd.DataFrame(rows)
    df.to_csv(config.RESULTS_DIR / "model_comparison.csv", index=False)
    (config.RESULTS_DIR / "model_comparison.md").write_text(df.to_markdown(index=False)
                                                            if _has_tabulate() else df.to_string(index=False))
    ax = df.set_index("Model")[["Accuracy", "Macro F1", "Macro AUC", "Mel Sensitivity"]].plot(
        kind="bar", figsize=(8, 4.5), rot=0)
    ax.set_ylim(0, 1)
    ax.set_title("Model comparison (held-out test set)")
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(config.RESULTS_DIR / "model_comparison.png", dpi=200)
    plt.close()

    # copy the best model's key figures to results/ root (matches the project structure)
    best = df.sort_values("Macro F1", ascending=False).iloc[0]["Model"]
    for f in ("confusion_matrix.png", "roc_curves.png", "classification_report.txt"):
        shutil.copy(config.RESULTS_DIR / best / f, config.RESULTS_DIR / f)
    for f in ("training_accuracy.png", "training_loss.png", "validation_accuracy.png"):
        src = config.RESULTS_DIR / best / f
        if src.exists():
            shutil.copy(src, config.RESULTS_DIR / f)
    print(f"\nBest model by macro-F1: {best}\n{df.to_string(index=False)}")
    return df


def _has_tabulate() -> bool:
    try:
        import tabulate  # noqa: F401
        return True
    except ImportError:
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="all", choices=config.MODEL_NAMES + ["all"])
    ap.add_argument("--batch-size", type=int, default=config.BATCH_SIZE)
    ap.add_argument("--device", default=None)
    ap.add_argument("--compare-only", action="store_true")
    ap.add_argument("--smoke-test", action="store_true", help="evaluate the *_smoke checkpoint")
    args = ap.parse_args()
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    if not args.compare_only:
        names = config.MODEL_NAMES if args.model == "all" else [args.model]
        for n in names:
            evaluate_model(n, device, args.batch_size, tag=f"{n}_smoke" if args.smoke_test else None)
    if not args.smoke_test:
        compare_models()


if __name__ == "__main__":
    main()
