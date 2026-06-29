"""
Real-time inference loop — simulates streaming sensor data from test engines
and fires alerts when reconstruction error exceeds the anomaly threshold.

Usage (standalone):
    python realtime_inference.py --model_path outputs/best_model.pt \
                                  --threshold 0.042 \
                                  --speed 0.05

The loop processes one sliding window at a time, mimicking an on-line system.
"""

import os
import sys
import time
import argparse
import json
import numpy as np
import torch
from typing import List, Callable, Optional

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from models.lstm_autoencoder import LSTMAutoencoder, AnomalyDetector
from utils.data_utils import (load_cmapss, preprocess, fit_scaler,
                               get_test_last_windows, FEATURE_COLS)


# ANSI colours for terminal output
RED    = "\033[91m"
YELLOW = "\033[93m"
GREEN  = "\033[92m"
CYAN   = "\033[96m"
RESET  = "\033[0m"
BOLD   = "\033[1m"


class AlertSystem:
    """
    Stateful alerting with hysteresis:
      - fires ALERT   when score > threshold for `consec_to_alert` windows
      - clears ALERT  when score < threshold for `consec_to_clear` windows
    """
    def __init__(self, threshold: float,
                 consec_to_alert: int = 3,
                 consec_to_clear: int = 5,
                 on_alert: Optional[Callable] = None,
                 on_clear: Optional[Callable] = None):
        self.threshold      = threshold
        self.consec_alert   = consec_to_alert
        self.consec_clear   = consec_to_clear
        self.on_alert       = on_alert or (lambda eid, sc: None)
        self.on_clear       = on_clear or (lambda eid: None)

        self._above_count   = 0
        self._below_count   = 0
        self._in_alert      = False
        self._alert_history: List[dict] = []

    def update(self, engine_id: int, score: float, window_idx: int) -> str:
        """
        Process one score. Returns status string: 'NORMAL' | 'WARNING' | 'ALERT'.
        """
        if score > self.threshold:
            self._above_count += 1
            self._below_count  = 0
        else:
            self._below_count += 1
            self._above_count  = 0

        if not self._in_alert and self._above_count >= self.consec_alert:
            self._in_alert = True
            self._alert_history.append(
                {"engine": engine_id, "window": window_idx,
                 "score": float(score), "event": "ALERT_ON"}
            )
            self.on_alert(engine_id, score)
            return "ALERT"

        if self._in_alert and self._below_count >= self.consec_clear:
            self._in_alert = False
            self._alert_history.append(
                {"engine": engine_id, "window": window_idx,
                 "score": float(score), "event": "ALERT_OFF"}
            )
            self.on_clear(engine_id)
            return "NORMAL"

        if self._in_alert:
            return "ALERT"
        if self._above_count > 0:
            return "WARNING"
        return "NORMAL"

    @property
    def history(self):
        return self._alert_history


def _status_fmt(status: str) -> str:
    if status == "ALERT":
        return f"{RED}{BOLD}[  ALERT  ]{RESET}"
    if status == "WARNING":
        return f"{YELLOW}[ WARNING ]{RESET}"
    return f"{GREEN}[  NORMAL ]{RESET}"


def stream_engine(windows: np.ndarray,
                  detector: AnomalyDetector,
                  alert: AlertSystem,
                  engine_id: int,
                  speed: float = 0.05,
                  silent: bool = False) -> List[float]:
    """
    Simulate streaming inference for one engine.
    Returns list of anomaly scores (one per window).
    """
    scores = []
    for idx, w in enumerate(windows):
        x     = torch.from_numpy(w[np.newaxis])   # (1, T, F)
        score = detector.score(x).item()
        scores.append(score)
        status = alert.update(engine_id, score, idx)

        if not silent:
            bar_len  = 30
            filled   = int(bar_len * min(score / (detector.threshold * 2), 1.0))
            bar_char = "█" * filled + "░" * (bar_len - filled)
            color    = RED if status == "ALERT" else (YELLOW if status == "WARNING" else GREEN)
            print(f"  Engine {engine_id:3d} | win {idx:4d} | "
                  f"score={score:.5f} | {color}[{bar_char}]{RESET} {_status_fmt(status)}")
            time.sleep(speed)

    return scores


def run_realtime(model_path: str, data_dir: str,
                 threshold: float, n_engines: int = 5,
                 window_size: int = 30, speed: float = 0.02,
                 output_dir: str = "outputs") -> None:
    """Full real-time simulation pipeline."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load data
    _, test_df, _ = load_cmapss(data_dir)
    scaler_path = os.path.join(output_dir, "scaler_params.json")
    if os.path.exists(scaler_path):
        import pickle
        with open(os.path.join(output_dir, "scaler.pkl"), "rb") as f:
            scaler = pickle.load(f)
    else:
        print("[warn] scaler not found, fitting on test data (not ideal)")
        from sklearn.preprocessing import MinMaxScaler
        scaler = MinMaxScaler().fit(test_df[FEATURE_COLS])

    test_df_norm = preprocess(test_df, scaler, FEATURE_COLS)

    # Load model
    n_feat = len(FEATURE_COLS)
    model  = LSTMAutoencoder(input_size=n_feat, hidden_size=64, num_layers=2)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device).eval()

    detector = AnomalyDetector(model, device, threshold=threshold)
    alert    = AlertSystem(
        threshold=threshold,
        on_alert=lambda eid, sc: print(
            f"\n  {RED}{BOLD}*** ANOMALY ALERT — Engine {eid} "
            f"(score={sc:.5f}) ***{RESET}\n"),
        on_clear=lambda eid: print(
            f"\n  {GREEN}--- Engine {eid}: returned to NORMAL ---{RESET}\n"),
    )

    print(f"\n{CYAN}{BOLD}{'='*60}")
    print("  LSTM Autoencoder — Real-Time Anomaly Detection")
    print(f"  Threshold: {threshold:.5f}  |  Device: {device}")
    print(f"{'='*60}{RESET}\n")

    # Pick engines
    engine_ids = sorted(test_df["unit_id"].unique())[:n_engines]
    all_scores = {}

    for eid in engine_ids:
        eng_df = test_df_norm[test_df_norm["unit_id"] == eid]
        vals   = eng_df[FEATURE_COLS].values.astype(np.float32)
        T = len(vals)
        if T < window_size:
            pad    = np.zeros((window_size - T, len(FEATURE_COLS)), dtype=np.float32)
            vals   = np.vstack([pad, vals])
            wins   = vals[np.newaxis]
        else:
            wins = np.stack([vals[i:i+window_size]
                             for i in range(T - window_size + 1)])

        print(f"\n{CYAN}── Engine {eid} ({len(wins)} windows) ──{RESET}")
        scores = stream_engine(wins, detector, alert, eid,
                               speed=speed, silent=(speed == 0))
        all_scores[int(eid)] = [round(float(s), 6) for s in scores]

    # Save alert log
    log_path = os.path.join(output_dir, "alert_log.json")
    with open(log_path, "w") as f:
        json.dump({"threshold": threshold, "alerts": alert.history,
                   "scores": all_scores}, f, indent=2)
    print(f"\n[realtime] alert log saved → {log_path}")


# ── CLI ────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Real-time LSTM anomaly detector")
    parser.add_argument("--model_path", default="outputs/best_model.pt")
    parser.add_argument("--data_dir",   default="data")
    parser.add_argument("--threshold",  type=float, default=None)
    parser.add_argument("--n_engines",  type=int,   default=5)
    parser.add_argument("--window_size",type=int,   default=30)
    parser.add_argument("--speed",      type=float, default=0.02,
                        help="Sleep seconds between windows (0=no delay)")
    parser.add_argument("--output_dir", default="outputs")
    args = parser.parse_args()

    if args.threshold is None:
        meta_path = os.path.join(args.output_dir, "threshold.json")
        if os.path.exists(meta_path):
            with open(meta_path) as f:
                args.threshold = json.load(f)["threshold"]
        else:
            raise ValueError("--threshold required (or run train.py first)")

    run_realtime(
        model_path  = args.model_path,
        data_dir    = args.data_dir,
        threshold   = args.threshold,
        n_engines   = args.n_engines,
        window_size = args.window_size,
        speed       = args.speed,
        output_dir  = args.output_dir,
    )
