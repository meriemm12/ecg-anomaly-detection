# Model Card — ECG Anomaly Detection

## Intended use
Educational demonstration of anomaly detection on single, segmented heartbeats
(250 samples, lead MLII, 360 Hz, main peak near sample 100).
**Not for** diagnosis, screening or any clinical decision.

## All models: test performance (7 unseen patients)
| Model | ROC-AUC | PR-AUC | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|
| Isolation Forest (200 trees) | 0.9478 | 0.5991 | 0.6364 | 0.2074 | 0.3128 |
| Z-score baseline | 0.9418 | 0.5838 | 0.5673 | 0.1198 | 0.1978 |
| Conv1D autoencoder | 0.9081 | 0.3840 | 0.2869 | 0.1488 | 0.1959 |
| Prediction MLP (200→50 samples) | 0.5441 | 0.1073 | 0.1420 | 0.0605 | 0.0848 |

Limits common to all: most abnormal beats are missed, performance varies strongly between
patients, one database only, and only 7 test patients.

The sections below describe the autoencoder, the main deep learning model.

## 1. Model Overview

**Model name:** Conv1D Autoencoder  
**Task:** ECG heartbeat anomaly detection  
**Framework:** PyTorch  
**Approach:** Unsupervised learning / Reconstruction-based anomaly detection

The objective of this model is to identify potentially abnormal ECG heartbeats by learning to reconstruct normal heartbeat patterns.

The model is trained exclusively on normal heartbeats. Reconstruction errors are then used as anomaly scores to distinguish between normal and potentially abnormal patterns.

Higher reconstruction errors indicate more anomalous heartbeats.

## 2. Dataset

**Dataset:** MIT-BIH Arrhythmia Database

The initial data exploration was done by a classmate; the preparation code was revised by the author (Meriem Hamzaoui).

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
- Flatten layer
- Fully connected layer compressing the representation to 16 dimensions.

**Decoder:**
- Fully connected layer expanding the 16-dimensional representation
- Unflatten layer
- ConvTranspose1D: 64 → 32 filters
- ConvTranspose1D: 32 → 16 filters
- ConvTranspose1D: 16 → 1 filter

The encoder compresses each input heartbeat into a 16-dimensional latent representation (bottleneck). The decoder uses this representation to reconstruct the original ECG signal.

**Input shape:** (1, 250)  
**Output shape:** (1, 250)  
**Latent dimension:** 16  
**Number of trainable parameters:** 83,217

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

The model was trained using normal heartbeats only. Validation loss was also calculated using normal validation heartbeats.

## 5. Anomaly Scoring and Threshold Selection

Reconstruction error was used as the anomaly score.

The error is calculated using Mean Squared Error (MSE) between the original heartbeat and its reconstructed version.

**Anomaly Score = Reconstruction Error**

Higher scores indicate greater reconstruction error and are treated as more anomalous.

The anomaly threshold was selected using the 95th percentile of reconstruction errors from normal validation heartbeats.

**Threshold:** Approximately 0.07224

This threshold was determined using normal validation data only, without using abnormal validation labels or test labels for threshold selection.

Validation performance was also assessed using ROC-AUC and PR-AUC.

| Metric | Result |
|---|---:|
| Validation ROC-AUC | 0.7723 |
| Validation PR-AUC | 0.2654 |
| Random PR-AUC baseline | 0.1188 |

## 6. Final Test Performance

The final model was evaluated on 15,918 test heartbeats.

| Metric | Result |
|---|---:|
| Accuracy | 87.57% |
| Precision (abnormal) | 28.69% |
| Recall (abnormal) | 14.88% |
| F1-score (abnormal) | 19.59% |

The model achieved a higher ROC-AUC on validation than random ranking, and abnormal heartbeats generally had higher reconstruction errors than normal heartbeats.

However, the test results show that the selected threshold detects only a relatively small proportion of abnormal heartbeats.

## 7. Limitations and Considerations

- The model has relatively low abnormal-heartbeat recall, meaning that many abnormal heartbeats are not detected.
- The model produces false positive predictions.
- Reconstruction errors can vary depending on heartbeat morphology and individual patient characteristics.
- The results indicate that reconstruction-based anomaly detection alone may not be sufficient for reliable ECG anomaly detection.
- The model is an educational research prototype and is not intended for clinical diagnosis.

Further work could investigate alternative architectures, threshold-selection strategies, preprocessing choices and complementary anomaly detection methods.

## 8. Saved Model Artifacts

| File | Description |
|---|---|
| `models/ecg_autoencoder.pth` | Trained model weights |
| `results/model_config.json` | Model configuration and threshold |
| `results/test_metrics.json` | Final test metrics |
| `results/test_predictions.npz` | Test reconstruction errors, anomaly scores, true labels and predictions |
| `results/validation_predictions.npz` | Validation reconstruction errors, anomaly scores, true labels and predictions |

**Model implementation:** `notebooks/autoencoder_model.ipynb`

**Original experiment backup:** `notebooks/autoencoder_v1_no_bottleneck.ipynb`