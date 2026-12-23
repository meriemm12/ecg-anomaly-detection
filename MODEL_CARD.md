# Model Card — ECG Anomaly Detection

## 1. Model Overview

**Model name:** Conv1D Autoencoder  
**Task:** ECG heartbeat anomaly detection  
**Framework:** PyTorch  
**Approach:** Unsupervised learning / Reconstruction-based anomaly detection

The objective of this model is to identify potentially abnormal ECG heartbeats by learning to reconstruct normal heartbeat patterns.

The model is trained exclusively on normal heartbeats. Reconstruction errors are then used to distinguish between normal and abnormal patterns.

## 2. Dataset

**Dataset:** MIT-BIH Arrhythmia Database

The dataset was prepared by Member 1.

| Property | Description |
|---|---|
| Heartbeat window size | 250 samples |
| ECG lead | MLII |
| Normalization | Per-heartbeat Z-score |
| Training heartbeats | 67,063 |
| Normal training heartbeats | 60,195 |
| Validation heartbeats | 17,696 |
| Test heartbeats | 15,918 |

The dataset was split by patient to prevent the same patients from appearing in multiple subsets.

Only normal training heartbeats were used to train the Autoencoder.

## 3. Model Architecture

A one-dimensional Convolutional Autoencoder (Conv1D Autoencoder) was implemented using PyTorch.

**Encoder:**
- Conv1D: 1 → 16 filters
- Conv1D: 16 → 32 filters
- Conv1D: 32 → 64 filters
- ReLU activation functions

**Decoder:**
- ConvTranspose1D: 64 → 32 filters
- ConvTranspose1D: 32 → 16 filters
- ConvTranspose1D: 16 → 1 filter

The encoder compresses the input heartbeat into a smaller representation, while the decoder reconstructs the original signal.

**Input shape:** (1, 250)  
**Output shape:** (1, 250)

## 4. Training Configuration

| Parameter | Value |
|---|---|
| Framework | PyTorch |
| Loss function | Mean Squared Error (MSE) |
| Optimizer | Adam |
| Learning rate | 0.001 |
| Batch size | 128 |
| Number of epochs | 20 |
| Training samples | 60,195 normal heartbeats |

The model was trained using normal heartbeats only.

## 5. Anomaly Scoring and Threshold Selection

Initially, reconstruction error was investigated as the anomaly score, based on the conventional assumption that abnormal heartbeats should produce higher reconstruction errors.

However, the validation ROC-AUC was:

- Original reconstruction error: 0.3613
- Negative reconstruction error: 0.6387

The reversed score was therefore investigated as an alternative.

**Final anomaly score:**

Anomaly Score = - Reconstruction Error

The threshold was selected using the 95th percentile of normal validation anomaly scores, targeting an approximately 5% false-positive rate on normal validation samples.

**Final threshold:** -0.00003837587

The threshold was selected using validation data only.
The direction of the anomaly score was selected based on validation performance. The test set was kept separate for final evaluation.

## 6. Final Test Performance

The final model was evaluated on 15,918 test heartbeats.

| Metric | Result |
|---|---:|
| Accuracy | 86.31% |
| Precision (abnormal) | 37.45% |
| Recall (abnormal) | 51.48% |
| F1-score (abnormal) | 43.36% |

### Confusion Matrix

| | Predicted Normal | Predicted Abnormal |
|---|---:|---:|
| Actual Normal | 12,905 | 1,393 |
| Actual Abnormal | 786 | 834 |

The model correctly identified 834 abnormal heartbeats out of 1,620.

## 7. Limitations and Considerations

- The reversed reconstruction-error direction is an unusual result for a conventional reconstruction-based anomaly detector.
- The model produces false positives and misses some abnormal heartbeats.
- Its performance is moderate and requires further investigation and improvement.
- Per-heartbeat normalization and 
  differences in heartbeat morphology may influence reconstruction errors.
- The model is an educational research prototype and is not intended for clinical diagnosis.

Further work could investigate alternative architectures, preprocessing choices and anomaly detection methods.

## 8. Saved Model Artifacts

| File | Description |
|---|---|
| `models/ecg_autoencoder.pth` | Trained model weights |
| `results/model_config.json` | Model configuration and threshold |
| `results/test_metrics.json` | Final test metrics |
| `results/test_predictions.npz` | Reconstruction errors, anomaly scores, true labels and predictions |
| `results/validation_predictions.npz` | Validation reconstruction errors, anomaly scores, true labels and predictions |

**Model implementation:** `notebooks/autoencoder_model.ipynb`
