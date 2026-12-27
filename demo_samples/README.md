
# ECG Demo Samples

These files contain six example ECG heartbeats from the MIT-BIH Arrhythmia Database test set.

Each CSV contains:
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

## How to test

1. Start the Streamlit application.
2. Open the ECG heartbeat upload section.
3. Select one of the CSV files in this folder.
4. View the waveform and the three model predictions.

Note: The actual labels above are ground truth. The models may incorrectly classify some abnormal heartbeats.

## Dataset attribution

MIT-BIH Arrhythmia Database, version 1.0.0.

Moody GB, Mark RG. The impact of the MIT-BIH Arrhythmia Database.
IEEE Engineering in Medicine and Biology Magazine, 2001.

PhysioNet: https://physionet.org/content/mitdb/1.0.0/

DOI: 10.13026/C2F305
