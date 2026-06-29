"""
Training script for the LSTM Autoencoder.
Includes:
  - DataLoader construction from sliding window arrays
  - Training loop with validation
  - Early stopping
  - Checkpoint saving
  - Loss curve export
"""

import os
import json
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset, random_split
from typing import Dict, List, Tuple

from models.lstm_autoencoder import LSTMAutoencoder


# ── Training configuration ────────────────────────────────────────────────────

DEFAULT_CONFIG = {
    "hidden_size"  : 64,
    "num_layers"   : 2,
    "dropout"      : 0.2,
    "lr"           : 1e-3,
    "weight_decay" : 1e-5,
    "batch_size"   : 128,
    "epochs"       : 60,
    "val_split"    : 0.1,
    "patience"     : 8,        # early stopping patience
    "min_delta"    : 1e-5,
    "clip_grad"    : 1.0,
    "save_dir"     : "outputs",
}


# ── Dataset helpers ───────────────────────────────────────────────────────────

def build_loaders(windows: np.ndarray, val_split: float,
                  batch_size: int) -> Tuple[DataLoader, DataLoader]:
    """Split windows array into train/val DataLoaders."""
    tensor   = torch.from_numpy(windows)          # (N, T, F)
    dataset  = TensorDataset(tensor)
    n_val    = max(1, int(len(dataset) * val_split))
    n_train  = len(dataset) - n_val
    train_ds, val_ds = random_split(
        dataset, [n_train, n_val],
        generator=torch.Generator().manual_seed(42)
    )
    train_loader = DataLoader(train_ds, batch_size=batch_size,
                              shuffle=True,  drop_last=False, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size,
                              shuffle=False, drop_last=False, pin_memory=True)
    return train_loader, val_loader


# ── Training loop ─────────────────────────────────────────────────────────────

def train_epoch(model: LSTMAutoencoder, loader: DataLoader,
                optimizer: torch.optim.Optimizer, criterion: nn.Module,
                device: torch.device, clip: float) -> float:
    model.train()
    total_loss = 0.0
    for (batch,) in loader:
        batch = batch.to(device)
        optimizer.zero_grad()
        recon, _ = model(batch)
        loss = criterion(recon, batch)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), clip)
        optimizer.step()
        total_loss += loss.item() * len(batch)
    return total_loss / len(loader.dataset)


@torch.no_grad()
def eval_epoch(model: LSTMAutoencoder, loader: DataLoader,
               criterion: nn.Module, device: torch.device) -> float:
    model.eval()
    total_loss = 0.0
    for (batch,) in loader:
        batch = batch.to(device)
        recon, _ = model(batch)
        loss = criterion(recon, batch)
        total_loss += loss.item() * len(batch)
    return total_loss / len(loader.dataset)


def train(windows: np.ndarray, config: Dict = None,
          verbose: bool = True) -> Tuple[LSTMAutoencoder, Dict]:
    """
    Full training routine.

    Args:
        windows  : np.ndarray of shape (N, seq_len, n_features)
        config   : training hyperparameters (uses DEFAULT_CONFIG if None)
        verbose  : print epoch summaries

    Returns:
        model    : best-checkpoint LSTMAutoencoder (eval mode)
        history  : dict with 'train_loss' and 'val_loss' lists
    """
    cfg = {**DEFAULT_CONFIG, **(config or {})}
    os.makedirs(cfg["save_dir"], exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if verbose:
        print(f"[train] device={device}  windows={windows.shape}  "
              f"hidden={cfg['hidden_size']}  layers={cfg['num_layers']}")

    n_features = windows.shape[2]
    model = LSTMAutoencoder(
        input_size  = n_features,
        hidden_size = cfg["hidden_size"],
        num_layers  = cfg["num_layers"],
        dropout     = cfg["dropout"],
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(),
                                 lr=cfg["lr"],
                                 weight_decay=cfg["weight_decay"])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=4
    )
    criterion = nn.MSELoss()

    train_loader, val_loader = build_loaders(
        windows, cfg["val_split"], cfg["batch_size"]
    )

    history: Dict[str, List[float]] = {"train_loss": [], "val_loss": []}
    best_val   = float("inf")
    no_improve = 0
    ckpt_path  = os.path.join(cfg["save_dir"], "best_model.pt")

    for epoch in range(1, cfg["epochs"] + 1):
        tr_loss = train_epoch(model, train_loader, optimizer,
                              criterion, device, cfg["clip_grad"])
        va_loss = eval_epoch(model, val_loader, criterion, device)
        scheduler.step(va_loss)

        history["train_loss"].append(tr_loss)
        history["val_loss"].append(va_loss)

        if verbose and (epoch % 5 == 0 or epoch == 1):
            print(f"  Epoch {epoch:3d}/{cfg['epochs']} | "
                  f"train={tr_loss:.6f}  val={va_loss:.6f}")

        if va_loss < best_val - cfg["min_delta"]:
            best_val   = va_loss
            no_improve = 0
            torch.save(model.state_dict(), ckpt_path)
        else:
            no_improve += 1

        if no_improve >= cfg["patience"]:
            if verbose:
                print(f"  Early stop at epoch {epoch} (best val={best_val:.6f})")
            break

    # Load best weights
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    model.eval()

    # Save history
    with open(os.path.join(cfg["save_dir"], "history.json"), "w") as f:
        json.dump(history, f, indent=2)

    if verbose:
        print(f"[train] done. best_val_loss={best_val:.6f}  "
              f"checkpoint saved → {ckpt_path}")

    return model, history


@torch.no_grad()
def compute_train_errors(model: LSTMAutoencoder,
                          windows: np.ndarray,
                          device: torch.device,
                          batch_size: int = 256) -> np.ndarray:
    """Compute reconstruction errors for all training windows."""
    model.eval()
    tensor  = torch.from_numpy(windows)
    loader  = DataLoader(TensorDataset(tensor), batch_size=batch_size)
    errors  = []
    for (batch,) in loader:
        batch = batch.to(device)
        err   = model.reconstruction_error(batch).cpu().numpy()
        errors.append(err)
    return np.concatenate(errors)
