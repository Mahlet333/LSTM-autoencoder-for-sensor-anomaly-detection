"""
Bidirectional LSTM Autoencoder for multivariate time-series anomaly detection.

Architecture:
  Encoder: 2-layer BiLSTM  →  bottleneck latent vector
  Decoder: 2-layer LSTM    →  reconstructed sequence (same shape as input)

The model is trained to minimise reconstruction error on *normal* operation.
At inference time, anomaly score = mean squared reconstruction error per window.
"""

import torch
import torch.nn as nn
from typing import Tuple


class LSTMEncoder(nn.Module):
    def __init__(self, input_size: int, hidden_size: int,
                 num_layers: int = 2, dropout: float = 0.2):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers  = num_layers
        self.lstm = nn.LSTM(
            input_size  = input_size,
            hidden_size = hidden_size,
            num_layers  = num_layers,
            batch_first = True,
            dropout     = dropout if num_layers > 1 else 0.0,
            bidirectional = True,
        )
        # Project bidirectional output back to hidden_size
        self.proj = nn.Linear(hidden_size * 2, hidden_size)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        x : (batch, seq_len, input_size)
        returns:
          encoded   : (batch, seq_len, hidden_size)   — all timestep representations
          last_hidden: (batch, hidden_size)            — bottleneck
        """
        out, (h_n, _) = self.lstm(x)          # out: (B, T, 2*H)
        encoded = self.proj(out)               # (B, T, H)

        # Concatenate final forward + backward hidden states → bottleneck
        h_fwd = h_n[-2]   # last forward  layer hidden
        h_bwd = h_n[-1]   # last backward layer hidden
        last_hidden = torch.cat([h_fwd, h_bwd], dim=-1)  # (B, 2H)
        last_hidden = self.proj(last_hidden)              # (B, H)
        return encoded, last_hidden


class LSTMDecoder(nn.Module):
    def __init__(self, hidden_size: int, output_size: int,
                 num_layers: int = 2, dropout: float = 0.2):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers  = num_layers
        self.lstm = nn.LSTM(
            input_size  = hidden_size,
            hidden_size = hidden_size,
            num_layers  = num_layers,
            batch_first = True,
            dropout     = dropout if num_layers > 1 else 0.0,
            bidirectional = False,
        )
        self.output_proj = nn.Linear(hidden_size, output_size)

    def forward(self, latent: torch.Tensor, seq_len: int) -> torch.Tensor:
        """
        latent : (batch, hidden_size)  — repeated across seq_len as decoder input
        returns: (batch, seq_len, output_size)
        """
        # Repeat latent vector to create decoder input sequence
        dec_input = latent.unsqueeze(1).repeat(1, seq_len, 1)  # (B, T, H)
        out, _ = self.lstm(dec_input)                           # (B, T, H)
        return self.output_proj(out)                            # (B, T, F)


class LSTMAutoencoder(nn.Module):
    """
    Full Bidirectional LSTM Autoencoder.

    Args:
        input_size   : number of sensor / feature channels
        hidden_size  : LSTM hidden dimension (encoder & decoder)
        num_layers   : number of stacked LSTM layers
        dropout      : recurrent dropout probability
    """
    def __init__(self, input_size: int, hidden_size: int = 64,
                 num_layers: int = 2, dropout: float = 0.2):
        super().__init__()
        self.encoder = LSTMEncoder(input_size, hidden_size, num_layers, dropout)
        self.decoder = LSTMDecoder(hidden_size, input_size, num_layers, dropout)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        x          : (batch, seq_len, input_size)
        returns:
          reconstruction : (batch, seq_len, input_size)
          latent         : (batch, hidden_size)
        """
        seq_len = x.size(1)
        encoded, latent = self.encoder(x)
        reconstruction  = self.decoder(latent, seq_len)
        return reconstruction, latent

    def reconstruction_error(self, x: torch.Tensor) -> torch.Tensor:
        """
        Compute per-sample mean squared reconstruction error.

        x      : (batch, seq_len, input_size)
        returns: (batch,)  — anomaly score per window
        """
        recon, _ = self.forward(x)
        # MSE across time and feature dims
        error = torch.mean((recon - x) ** 2, dim=(1, 2))
        return error


class AnomalyDetector:
    """
    Wraps LSTMAutoencoder with threshold-based anomaly classification.

    Threshold is computed from training reconstruction errors as:
        mean(train_errors) + k * std(train_errors)
    """
    def __init__(self, model: LSTMAutoencoder, device: torch.device,
                 threshold: float = None, k: float = 3.0):
        self.model     = model
        self.device    = device
        self.threshold = threshold
        self.k         = k

    def fit_threshold(self, train_errors: torch.Tensor) -> float:
        """Set threshold from training error distribution."""
        mu    = train_errors.mean().item()
        sigma = train_errors.std().item()
        self.threshold = mu + self.k * sigma
        return self.threshold

    @torch.no_grad()
    def score(self, x: torch.Tensor) -> torch.Tensor:
        """Return reconstruction error scores for a batch."""
        self.model.eval()
        x = x.to(self.device)
        return self.model.reconstruction_error(x).cpu()

    @torch.no_grad()
    def predict(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Returns (scores, is_anomaly) where is_anomaly is bool tensor.
        Requires threshold to be set first.
        """
        if self.threshold is None:
            raise RuntimeError("Call fit_threshold() before predict().")
        scores = self.score(x)
        return scores, scores > self.threshold
