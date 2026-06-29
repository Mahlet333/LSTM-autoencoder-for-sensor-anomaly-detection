"""
Main pipeline: data loading → preprocessing → training → evaluation → plots.

Run:
    python train.py
    python train.py --epochs 80 --hidden_size 128 --window_size 30
"""

import os
import sys
import json
import pickle
import argparse
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from utils.data_utils import (
    load_cmapss, add_rul, fit_scaler, preprocess,
    make_windows, make_windows_with_rul,
    get_test_last_windows, FEATURE_COLS
)
from utils.trainer import train, compute_train_errors, DEFAULT_CONFIG
from utils.evaluation import (
    compute_metrics, roc_curve_manual, auc_trapz,
    plot_loss_curves, plot_score_distribution,
    plot_engine_timeline, plot_reconstruction,
    plot_roc, save_metrics
)
from models.lstm_autoencoder import LSTMAutoencoder, AnomalyDetector


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir",    default="data")
    p.add_argument("--output_dir",  default="outputs")
    p.add_argument("--window_size", type=int,   default=30)
    p.add_argument("--step",        type=int,   default=1)
    p.add_argument("--hidden_size", type=int,   default=64)
    p.add_argument("--num_layers",  type=int,   default=2)
    p.add_argument("--dropout",     type=float, default=0.2)
    p.add_argument("--lr",          type=float, default=1e-3)
    p.add_argument("--batch_size",  type=int,   default=128)
    p.add_argument("--epochs",      type=int,   default=60)
    p.add_argument("--patience",    type=int,   default=8)
    p.add_argument("--k_sigma",     type=float, default=3.0,
                   help="Threshold = mean + k * std of train errors")
    p.add_argument("--rul_anomaly_threshold", type=int, default=30,
                   help="RUL below this = anomalous label for evaluation")
    return p.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ── 1. Load & preprocess ─────────────────────────────────────────────────
    print("\n[1/6] Loading CMAPSS FD001...")
    train_df, test_df, rul_test = load_cmapss(args.data_dir)
    train_df = add_rul(train_df)

    scaler = fit_scaler(train_df, FEATURE_COLS)
    train_df_norm = preprocess(train_df, scaler, FEATURE_COLS)
    test_df_norm  = preprocess(test_df,  scaler, FEATURE_COLS)

    # Save scaler for inference
    with open(os.path.join(args.output_dir, "scaler.pkl"), "wb") as f:
        pickle.dump(scaler, f)

    print(f"  Train engines : {train_df['unit_id'].nunique()}")
    print(f"  Test  engines : {test_df['unit_id'].nunique()}")
    print(f"  Features      : {len(FEATURE_COLS)}  →  {FEATURE_COLS[:4]} ...")

    # ── 2. Sliding windows ───────────────────────────────────────────────────
    print(f"\n[2/6] Building sliding windows (size={args.window_size}, step={args.step})...")
    train_wins, train_ruls = make_windows_with_rul(
        train_df_norm, FEATURE_COLS, args.window_size, args.step
    )
    # Only keep windows from healthy operating region for autoencoder training
    # (RUL > rul_anomaly_threshold) to train on normal data only
    normal_mask  = train_ruls > args.rul_anomaly_threshold
    normal_wins  = train_wins[normal_mask]
    print(f"  Total train windows : {len(train_wins)}")
    print(f"  Normal windows used : {len(normal_wins)} "
          f"({100*len(normal_wins)/len(train_wins):.1f}%)")

    # ── 3. Train ─────────────────────────────────────────────────────────────
    print(f"\n[3/6] Training LSTM Autoencoder...")
    config = {
        "hidden_size" : args.hidden_size,
        "num_layers"  : args.num_layers,
        "dropout"     : args.dropout,
        "lr"          : args.lr,
        "batch_size"  : args.batch_size,
        "epochs"      : args.epochs,
        "patience"    : args.patience,
        "save_dir"    : args.output_dir,
    }
    model, history = train(normal_wins, config=config, verbose=True)
    model.to(device)

    plot_loss_curves(
        history,
        os.path.join(args.output_dir, "loss_curves.png")
    )

    # ── 4. Compute threshold ─────────────────────────────────────────────────
    print(f"\n[4/6] Computing anomaly threshold (k={args.k_sigma}σ)...")
    train_errors = compute_train_errors(model, normal_wins, device)
    detector = AnomalyDetector(model, device, k=args.k_sigma)
    threshold = detector.fit_threshold(torch.from_numpy(train_errors))
    print(f"  Train error  mean : {train_errors.mean():.6f}")
    print(f"  Train error  std  : {train_errors.std():.6f}")
    print(f"  Threshold         : {threshold:.6f}")

    with open(os.path.join(args.output_dir, "threshold.json"), "w") as f:
        json.dump({"threshold": threshold,
                   "mean": float(train_errors.mean()),
                   "std":  float(train_errors.std()),
                   "k":    args.k_sigma}, f, indent=2)

    # ── 5. Evaluate on test set ──────────────────────────────────────────────
    print(f"\n[5/6] Evaluating on test set...")
    # Standard CMAPSS eval: last window per engine
    test_last_wins = get_test_last_windows(test_df_norm, FEATURE_COLS, args.window_size)
    test_tensor    = torch.from_numpy(test_last_wins)
    test_scores    = detector.score(test_tensor).numpy()

    # Ground-truth labels: anomalous if true RUL <= threshold
    test_labels = (rul_test <= args.rul_anomaly_threshold).astype(int)

    metrics = compute_metrics(test_scores, test_labels, threshold)
    fpr, tpr, _ = roc_curve_manual(test_scores, test_labels)
    auc = auc_trapz(fpr, tpr)
    metrics["auc"] = auc

    print(f"  Precision : {metrics['precision']:.3f}")
    print(f"  Recall    : {metrics['recall']:.3f}")
    print(f"  F1        : {metrics['f1']:.3f}")
    print(f"  AUC       : {auc:.3f}")
    print(f"  TP/FP/FN/TN: {metrics['tp']}/{metrics['fp']}/{metrics['fn']}/{metrics['tn']}")

    save_metrics(metrics, os.path.join(args.output_dir, "metrics.json"))

    # ── 6. Plots ─────────────────────────────────────────────────────────────
    print(f"\n[6/6] Generating plots...")

    plot_score_distribution(
        train_errors, test_scores, threshold,
        os.path.join(args.output_dir, "score_distribution.png")
    )

    plot_roc(fpr, tpr, auc, os.path.join(args.output_dir, "roc_curve.png"))

    # Per-engine timeline: score every window for first 6 engines
    engine_scores, engine_ruls, engine_ids = [], [], []
    for eid, grp in test_df_norm.groupby("unit_id"):
        if len(engine_ids) >= 6:
            break
        vals = grp[FEATURE_COLS].values.astype(np.float32)
        T = len(vals)
        if T < args.window_size:
            pad  = np.zeros((args.window_size - T, len(FEATURE_COLS)), np.float32)
            vals = np.vstack([pad, vals])
            wins = vals[np.newaxis]
        else:
            wins = np.stack([vals[i:i+args.window_size]
                             for i in range(T - args.window_size + 1)])
        sc = detector.score(torch.from_numpy(wins)).numpy()
        engine_scores.append(sc)
        engine_ruls.append(np.arange(len(sc))[::-1])
        engine_ids.append(eid)

    plot_engine_timeline(
        engine_scores, engine_ruls, threshold, engine_ids,
        os.path.join(args.output_dir, "engine_timelines.png")
    )

    # Reconstruction overlay for one sample
    sample_x    = torch.from_numpy(normal_wins[:1]).to(device)
    with torch.no_grad():
        model.eval()
        recon, _ = model(sample_x)
    plot_reconstruction(
        original      = sample_x[0].cpu().numpy(),
        reconstructed = recon[0].cpu().numpy(),
        feature_names = FEATURE_COLS[:6],
        save_path     = os.path.join(args.output_dir, "reconstruction_sample.png")
    )

    print(f"\n{'='*55}")
    print(f"  All outputs saved to: {os.path.abspath(args.output_dir)}/")
    print(f"  Model checkpoint    : {args.output_dir}/best_model.pt")
    print(f"  Run inference with  : python realtime_inference.py")
    print(f"{'='*55}\n")


if __name__ == "__main__":
    main()
