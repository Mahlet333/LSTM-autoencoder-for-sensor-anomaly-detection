# Project 3 · LSTM Autoencoder for Sensor Anomaly Detection

Multivariate bidirectional LSTM autoencoder trained on NASA CMAPSS turbofan
engine sensor data. Detects degradation anomalies via reconstruction error
thresholding, with a real-time streaming inference loop and alert system.

---

## Results (FD001, k=3σ threshold)

| Metric    | Value |
|-----------|-------|
| AUC-ROC   | 0.903 |
| Precision | 0.929 |
| Recall    | 0.520 |
| F1        | 0.667 |
| Threshold | 0.0118 |

---

## Architecture

```
Input (B, T=30, F=17)
        │
   ┌────▼─────────────────────┐
   │  BiLSTM Encoder          │  2 layers, hidden=64, bidirectional
   │  + Linear projection     │  2H → H
   └────┬──────────────────────┘
        │  latent (B, 64)
   ┌────▼─────────────────────┐
   │  LSTM Decoder            │  2 layers, hidden=64, unidirectional
   │  + Output projection     │  H → F
   └────┬──────────────────────┘
        │
Output (B, T=30, F=17)   ← reconstructed signal

Anomaly score = MSE(input, reconstruction) per window
Threshold     = mean(train_errors) + k × std(train_errors)
```

---

## Dataset — NASA CMAPSS FD001

- **100 training engines**, **100 test engines**
- **21 sensors** (17 used after dropping near-zero-variance channels)
- 3 operational settings
- Single operating condition (FD001 subset)
- Labels: engine fails at end of training trajectory

**Preprocessing pipeline:**
1. Drop 7 low-variance sensors
2. MinMax normalise per feature (fit on train set only)
3. Sliding windows: size=30 cycles, step=1
4. Train autoencoder **only on healthy windows** (RUL > 30)

---

## Project Structure

```
lstm_anomaly/
├── data/
│   ├── train_FD001.txt         # NASA CMAPSS training data
│   ├── test_FD001.txt          # NASA CMAPSS test data
│   └── RUL_FD001.txt           # Ground-truth RUL labels
├── models/
│   └── lstm_autoencoder.py     # BiLSTM encoder, LSTM decoder, AnomalyDetector
├── utils/
│   ├── data_utils.py           # Loading, preprocessing, sliding windows
│   ├── trainer.py              # Training loop, early stopping, checkpointing
│   └── evaluation.py           # Metrics, ROC, distribution plots
├── outputs/
│   ├── best_model.pt           # Saved model weights
│   ├── scaler.pkl              # Fitted MinMaxScaler
│   ├── threshold.json          # Anomaly threshold + stats
│   ├── metrics.json            # Evaluation results
│   ├── loss_curves.png         # Train / val loss over epochs
│   ├── score_distribution.png  # Error histogram + threshold line
│   ├── roc_curve.png           # ROC curve with AUC
│   ├── engine_timelines.png    # Per-engine anomaly score over time
│   └── reconstruction_sample.png  # Original vs. reconstructed signals
├── train.py                    # Main pipeline entry point
├── realtime_inference.py       # Streaming simulation + alert system
└── requirements.txt
```

---

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Download CMAPSS data (already in data/ if cloned)
# Source: https://github.com/hankroark/Turbofan-Engine-Degradation

# Train the model
python train.py

# Optional flags
python train.py \
  --epochs 80 \
  --hidden_size 128 \
  --num_layers 2 \
  --window_size 30 \
  --batch_size 128 \
  --k_sigma 3.0 \
  --rul_anomaly_threshold 30

# Run real-time inference simulation
python realtime_inference.py \
  --model_path outputs/best_model.pt \
  --n_engines 5 \
  --speed 0.02
```

---

## Key Design Decisions

### Why train only on healthy data?
The autoencoder learns to reconstruct normal sensor patterns. When applied to
degraded engine data, reconstruction error rises because the model has never
seen those patterns — this is the anomaly signal. Training on degraded data
would teach the model to reconstruct anomalies too, collapsing the signal.

### Threshold selection (k-sigma)
`threshold = μ + k·σ` over training reconstruction errors.
- `k=3` → ~0.1% false positives under Gaussian assumption
- Lower `k` = higher recall, lower precision (tune to use-case)
- Alternative: fit a percentile (e.g. 99th) over validation errors

### Bidirectional encoder, unidirectional decoder
The encoder processes the full window in both directions for richer
representations. The decoder uses a standard LSTM because it generates
the reconstruction sequentially from the bottleneck latent.

### Alert hysteresis
The `AlertSystem` in `realtime_inference.py` requires N consecutive anomalous
windows before firing an alert, and M consecutive normal windows before clearing.
This reduces alert chatter from transient spikes.

---

## Extending This Project

| Extension | Where to change |
|-----------|----------------|
| Try FD002/003/004 (multi-condition) | `load_cmapss(subset="FD002")` in `train.py` |
| Swap to Transformer encoder | Replace `LSTMEncoder` in `models/lstm_autoencoder.py` |
| Add RUL regression head | Add a linear head on `latent` in `LSTMAutoencoder.forward` |
| ONNX export for deployment | `torch.onnx.export(model, dummy_input, "model.onnx")` |
| Tune threshold on val set | Add PR-curve sweep in `evaluation.py` |
