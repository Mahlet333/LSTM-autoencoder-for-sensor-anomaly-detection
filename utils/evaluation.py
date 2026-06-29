"""
Evaluation and visualisation utilities.
Covers:
  - Threshold analysis and ROC/PR curves
  - Score distribution plots
  - Per-engine anomaly timeline
  - Training loss curves
  - Reconstruction vs. original overlay
"""

import os
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from typing import Optional, Dict, List, Tuple


# ── Colour palette ─────────────────────────────────────────────────────────────
NORMAL_COLOR  = "#2196F3"
ANOMALY_COLOR = "#F44336"
THRESHOLD_COLOR = "#FF9800"
RECON_COLOR   = "#4CAF50"


# ── Metrics ────────────────────────────────────────────────────────────────────

def compute_metrics(scores: np.ndarray, labels: np.ndarray,
                    threshold: float) -> Dict[str, float]:
    """Precision, Recall, F1, Accuracy at a given threshold."""
    preds = (scores > threshold).astype(int)
    tp = int(((preds == 1) & (labels == 1)).sum())
    fp = int(((preds == 1) & (labels == 0)).sum())
    fn = int(((preds == 0) & (labels == 1)).sum())
    tn = int(((preds == 0) & (labels == 0)).sum())

    precision = tp / (tp + fp + 1e-8)
    recall    = tp / (tp + fn + 1e-8)
    f1        = 2 * precision * recall / (precision + recall + 1e-8)
    accuracy  = (tp + tn) / (tp + fp + fn + tn + 1e-8)
    return {"precision": precision, "recall": recall,
            "f1": f1, "accuracy": accuracy,
            "tp": tp, "fp": fp, "fn": fn, "tn": tn}


def roc_curve_manual(scores: np.ndarray,
                     labels: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Simple ROC curve without sklearn dependency."""
    thresholds = np.linspace(scores.min(), scores.max(), 300)
    tprs, fprs = [], []
    for t in thresholds:
        preds = (scores > t).astype(int)
        tp = ((preds == 1) & (labels == 1)).sum()
        fp = ((preds == 1) & (labels == 0)).sum()
        fn = ((preds == 0) & (labels == 1)).sum()
        tn = ((preds == 0) & (labels == 0)).sum()
        tprs.append(tp / (tp + fn + 1e-8))
        fprs.append(fp / (fp + tn + 1e-8))
    return np.array(fprs), np.array(tprs), thresholds


def auc_trapz(fpr: np.ndarray, tpr: np.ndarray) -> float:
    order = np.argsort(fpr)
    trapz_fn = getattr(np, "trapezoid", getattr(np, "trapz", None)); return float(trapz_fn(tpr[order], fpr[order]))


# ── Plotting ───────────────────────────────────────────────────────────────────

def plot_loss_curves(history: Dict[str, List[float]], save_path: str) -> None:
    fig, ax = plt.subplots(figsize=(9, 4))
    epochs = range(1, len(history["train_loss"]) + 1)
    ax.plot(epochs, history["train_loss"], label="Train loss",
            color=NORMAL_COLOR, linewidth=2)
    ax.plot(epochs, history["val_loss"],   label="Val loss",
            color=ANOMALY_COLOR, linewidth=2, linestyle="--")
    ax.set_xlabel("Epoch", fontsize=12)
    ax.set_ylabel("MSE Loss", fontsize=12)
    ax.set_title("LSTM Autoencoder — Training Curves", fontsize=13, fontweight="bold")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  [plot] saved → {save_path}")


def plot_score_distribution(train_errors: np.ndarray,
                            test_scores: Optional[np.ndarray],
                            threshold: float,
                            save_path: str) -> None:
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.hist(train_errors, bins=80, color=NORMAL_COLOR, alpha=0.65,
            label="Train (normal)", density=True)
    if test_scores is not None:
        ax.hist(test_scores, bins=80, color=ANOMALY_COLOR, alpha=0.55,
                label="Test", density=True)
    ax.axvline(threshold, color=THRESHOLD_COLOR, linewidth=2.5, linestyle="--",
               label=f"Threshold = {threshold:.4f}")
    ax.set_xlabel("Reconstruction Error (MSE)", fontsize=12)
    ax.set_ylabel("Density", fontsize=12)
    ax.set_title("Reconstruction Error Distributions", fontsize=13, fontweight="bold")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  [plot] saved → {save_path}")


def plot_engine_timeline(scores_per_engine: List[np.ndarray],
                         rul_per_engine: List[np.ndarray],
                         threshold: float,
                         engine_ids: List[int],
                         save_path: str,
                         max_engines: int = 6) -> None:
    """Anomaly score over cycles for a sample of engines."""
    n = min(max_engines, len(scores_per_engine))
    fig, axes = plt.subplots(n, 1, figsize=(12, 2.8 * n), sharex=False)
    if n == 1:
        axes = [axes]

    for i in range(n):
        ax   = axes[i]
        sc   = scores_per_engine[i]
        rul  = rul_per_engine[i]
        cycles = np.arange(len(sc))

        ax.plot(cycles, sc, color=NORMAL_COLOR, linewidth=1.2, label="Anomaly score")
        ax.fill_between(cycles, 0, sc,
                        where=(sc > threshold), color=ANOMALY_COLOR,
                        alpha=0.35, label="Anomaly region")
        ax.axhline(threshold, color=THRESHOLD_COLOR, linestyle="--",
                   linewidth=1.8, label="Threshold")
        ax.set_ylabel("Score", fontsize=9)
        ax.set_title(f"Engine {engine_ids[i]}", fontsize=10, fontweight="bold")
        ax.grid(alpha=0.25)
        if i == 0:
            ax.legend(loc="upper left", fontsize=8)

    axes[-1].set_xlabel("Time window index", fontsize=11)
    fig.suptitle("Per-Engine Anomaly Scoring", fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  [plot] saved → {save_path}")


def plot_reconstruction(original: np.ndarray, reconstructed: np.ndarray,
                        feature_names: List[str],
                        save_path: str, max_features: int = 6) -> None:
    """Overlay original vs. reconstructed signal for one sample window."""
    n_feat = min(max_features, original.shape[1])
    fig, axes = plt.subplots(n_feat, 1, figsize=(12, 2.5 * n_feat), sharex=True)
    if n_feat == 1:
        axes = [axes]

    T = original.shape[0]
    t = np.arange(T)
    for j in range(n_feat):
        ax = axes[j]
        ax.plot(t, original[:, j],       color=NORMAL_COLOR,  lw=1.5, label="Original")
        ax.plot(t, reconstructed[:, j],  color=RECON_COLOR,   lw=1.5,
                linestyle="--", label="Reconstruction")
        ax.set_ylabel(feature_names[j], fontsize=9)
        ax.grid(alpha=0.25)
        if j == 0:
            ax.legend(fontsize=9)

    axes[-1].set_xlabel("Timestep", fontsize=11)
    fig.suptitle("Original vs. Reconstructed Signals", fontsize=13,
                 fontweight="bold")
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  [plot] saved → {save_path}")


def plot_roc(fpr: np.ndarray, tpr: np.ndarray,
             auc_score: float, save_path: str) -> None:
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot(fpr, tpr, color=NORMAL_COLOR, lw=2,
            label=f"AUC = {auc_score:.3f}")
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set_xlabel("False Positive Rate", fontsize=12)
    ax.set_ylabel("True Positive Rate", fontsize=12)
    ax.set_title("ROC Curve — Anomaly Detector", fontsize=13, fontweight="bold")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  [plot] saved → {save_path}")


def save_metrics(metrics: Dict, path: str) -> None:
    with open(path, "w") as f:
        json.dump({k: round(v, 6) if isinstance(v, float) else v
                   for k, v in metrics.items()}, f, indent=2)
    print(f"  [eval] metrics saved → {path}")
