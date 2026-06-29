"""
CMAPSS Data Utilities
Handles loading, preprocessing, and sliding window generation
for the NASA turbofan engine degradation dataset (FD001).
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from typing import Tuple, List, Optional
import os


# Column definitions for CMAPSS dataset
CMAPSS_COLS = (
    ["unit_id", "cycle"]
    + [f"op_setting_{i}" for i in range(1, 4)]
    + [f"sensor_{i}" for i in range(1, 22)]
)

# Sensors with near-zero variance in FD001 — commonly dropped
DROPPED_SENSORS = ["sensor_1", "sensor_5", "sensor_6", "sensor_10",
                   "sensor_16", "sensor_18", "sensor_19"]

FEATURE_COLS = [c for c in CMAPSS_COLS[2:] if c not in DROPPED_SENSORS]


def load_cmapss(data_dir: str, subset: str = "FD001") -> Tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    """
    Load CMAPSS train/test splits and RUL labels.

    Returns:
        train_df, test_df, rul_array
    """
    train_path = os.path.join(data_dir, f"train_{subset}.txt")
    test_path  = os.path.join(data_dir, f"test_{subset}.txt")
    rul_path   = os.path.join(data_dir, f"RUL_{subset}.txt")

    train_df = pd.read_csv(train_path, sep=r"\s+", header=None, names=CMAPSS_COLS)
    test_df  = pd.read_csv(test_path,  sep=r"\s+", header=None, names=CMAPSS_COLS)
    rul      = pd.read_csv(rul_path, header=None).values.flatten()

    return train_df, test_df, rul


def add_rul(df: pd.DataFrame) -> pd.DataFrame:
    """Append a RUL (Remaining Useful Life) column to training data."""
    df = df.copy()
    max_cycle = df.groupby("unit_id")["cycle"].max().rename("max_cycle")
    df = df.merge(max_cycle, on="unit_id")
    df["RUL"] = df["max_cycle"] - df["cycle"]
    df.drop(columns=["max_cycle"], inplace=True)
    return df


def fit_scaler(train_df: pd.DataFrame, features: List[str]) -> MinMaxScaler:
    """Fit a MinMaxScaler on training features."""
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaler.fit(train_df[features])
    return scaler


def preprocess(df: pd.DataFrame, scaler: MinMaxScaler,
               features: List[str]) -> pd.DataFrame:
    """Normalise feature columns in place."""
    df = df.copy()
    df[features] = scaler.transform(df[features])
    return df


def make_windows(df: pd.DataFrame, features: List[str],
                 window_size: int = 30,
                 step: int = 1) -> np.ndarray:
    """
    Create sliding windows of shape (N, window_size, n_features)
    from a multi-unit dataframe.
    One window per valid (unit, cycle) position.
    """
    windows = []
    for uid, grp in df.groupby("unit_id"):
        vals = grp[features].values        # (T, F)
        T = len(vals)
        if T < window_size:
            # Pad shorter sequences
            pad = np.zeros((window_size - T, len(features)))
            vals = np.vstack([pad, vals])
            windows.append(vals[np.newaxis])   # (1, W, F)
        else:
            for start in range(0, T - window_size + 1, step):
                windows.append(vals[start : start + window_size][np.newaxis])
    return np.concatenate(windows, axis=0).astype(np.float32)


def make_windows_with_rul(df: pd.DataFrame, features: List[str],
                           window_size: int = 30,
                           step: int = 1) -> Tuple[np.ndarray, np.ndarray]:
    """
    Like make_windows but also returns the RUL of the last timestep
    in each window (used for evaluation, not training the autoencoder).
    """
    windows, ruls = [], []
    for uid, grp in df.groupby("unit_id"):
        vals = grp[features].values
        rul_vals = grp["RUL"].values
        T = len(vals)
        if T < window_size:
            pad_f = np.zeros((window_size - T, len(features)))
            pad_r = np.full(window_size - T, rul_vals[0])
            vals     = np.vstack([pad_f, vals])
            rul_vals = np.concatenate([pad_r, rul_vals])
            windows.append(vals[np.newaxis])
            ruls.append(rul_vals[-1])
        else:
            for start in range(0, T - window_size + 1, step):
                windows.append(vals[start : start + window_size][np.newaxis])
                ruls.append(rul_vals[start + window_size - 1])
    return (np.concatenate(windows, axis=0).astype(np.float32),
            np.array(ruls, dtype=np.float32))


def get_test_last_windows(test_df: pd.DataFrame, features: List[str],
                           window_size: int = 30) -> np.ndarray:
    """
    Extract the final window for each engine in the test set
    (standard CMAPSS evaluation protocol).
    """
    windows = []
    for uid, grp in test_df.groupby("unit_id"):
        vals = grp[features].values
        T = len(vals)
        if T >= window_size:
            windows.append(vals[-window_size:][np.newaxis])
        else:
            pad = np.zeros((window_size - T, len(features)))
            windows.append(np.vstack([pad, vals])[np.newaxis])
    return np.concatenate(windows, axis=0).astype(np.float32)
