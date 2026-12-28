# ECG Demo Samples

This folder contains six example ECG heartbeats selected from the test set of the MIT-BIH Arrhythmia Database.

Each CSV file contains:
- 250 normalized ECG samples
- No column header
- One heartbeat per file
- MLII lead
- Sampling frequency: 360 Hz

## Ground-truth labels

| File | Actual label |
|---|---|
| normal_01.csv | Normal |
| normal_02.csv | Normal |
| normal_03.csv | Normal |
| abnormal_01.csv | Abnormal |
| abnormal_02.csv | Abnormal |
| abnormal_03.csv | Abnormal |

## Expected demonstration scenarios

The three abnormal examples illustrate different detection outcomes:

| File | Autoencoder | Isolation Forest | Prediction MLP |
|---|---|---|---|
| abnormal_01.csv | No anomaly | No anomaly | No anomaly |
| abnormal_02.csv | Anomaly | No anomaly | No anomaly |
| abnormal_03.csv | Anomaly | Anomaly | Anomaly |

These examples demonstrate that different anomaly detection models can produce different predictions for the same type of abnormal event.

The normal examples are provided to demonstrate the application's behaviour on normal heartbeats.

## How to test

1. Start the Streamlit application.
2. Open the ECG heartbeat upload section.
3. Upload one of the CSV files.
4. View the ECG waveform, anomaly scores, thresholds and predictions.
5. Compare the results across the three models.

Note: These are demonstration examples, not a comprehensive representation of model performance. The models may fail to detect abnormal heartbeats.

## Dataset attribution

MIT-BIH Arrhythmia Database, version 1.0.0.

Moody GB, Mark RG. The impact of the MIT-BIH Arrhythmia Database.
IEEE Engineering in Medicine and Biology Magazine, 2001.

PhysioNet: https://physionet.org/content/mitdb/1.0.0/

DOI: 10.13026/C2F305
