
# Datasheet: Heartbeats from the MIT-BIH Arrhythmia Database

## 1. Source and licence

- **Dataset:** MIT-BIH Arrhythmia Database, version 1.0.0.
- **Source:** [PhysioNet](https://physionet.org/content/mitdb/1.0.0/)
- **Licence:** Open Data Commons Attribution License v1.0.
- **References:** Moody & Mark (2001); Goldberger et al. (2000).

## 2. Data collection

The original MIT-BIH Arrhythmia Database contains 48 half-hour, two-channel ECG recordings from 47 subjects (25 men aged 32–89 and 22 women aged 23–89). The recordings were collected at Boston's Beth Israel Hospital between 1975 and 1979 and sampled at 360 Hz.

Twenty-three recordings were selected randomly, while the remaining 25 were selected to include less common but clinically important arrhythmias. The heartbeats were annotated by cardiologists.

## 3. Preprocessing

The original recordings were processed to create individual heartbeat samples for anomaly detection.

- Four paced records (102, 104, 107 and 217) were excluded.
- Only the MLII channel was retained.
- Records 201 and 202 belong to the same patient and were assigned the same patient ID.
- The final processed dataset contains 44 records from 43 patients.
- Each heartbeat contains 250 samples: 100 samples before the annotated beat position and 150 samples from that position onwards.
- Each heartbeat was independently normalised using its own mean and standard deviation (Z-score normalisation).

### Label grouping

The original annotation symbols were grouped into two categories for this binary anomaly detection task:

| Label | Annotation symbols | Description |
|---|---|---|
| 0 | N, L, R, e, j | Normal |
| 1 | A, a, J, S, V, E, F | Abnormal |

Other annotation symbols, including Q, were excluded.

These groupings represent the project's chosen classification scheme and are not intended to provide clinical diagnoses.

## 4. Dataset size and patient-wise splits

The processed dataset contains 100,677 heartbeats. It was divided into training, validation and test sets at patient level to prevent heartbeats from the same patient appearing in different splits.

| Set | Patients | Heartbeats | Normal | Abnormal |
|---|---:|---:|---:|---:|
| Train | 29 | 67,063 | 60,195 | 6,868 |
| Validation | 7 | 17,696 | 15,593 | 2,103 |
| Test | 7 | 15,918 | 14,298 | 1,620 |
| **Total** | **43** | **100,677** | **90,086** | **10,591** |

The three main models are fitted using normal training heartbeats only. Both normal and abnormal heartbeats are retained in the validation and test sets for evaluation.

## 5. Known biases and limitations

- The original recordings were collected at a single hospital.
- The recordings date from the 1970s.
- Some recordings were deliberately selected to include rare arrhythmias, so the dataset is not a representative sample of the general population.
- Only seven patients are included in each of the validation and test sets.
- Abnormal heartbeats are unevenly distributed across patients.
- The processed dataset focuses on individual heartbeat windows and does not retain the timing information between consecutive beats.
- The normal/abnormal grouping simplifies the original annotation categories and does not cover every possible heartbeat type.

## 6. Intended use

This processed dataset is intended for educational and experimental research on ECG heartbeat anomaly detection. It is not intended for clinical use, medical diagnosis or treatment decisions.

## 7. How to obtain the data

The original MIT-BIH Arrhythmia Database is available
from [PhysioNet](https://physionet.org/content/mitdb/1.0.0/).

The processed dataset used in this project can be downloaded
from the following link:

[Download the processed ECG dataset](https://drive.google.com/drive/folders/1VfzaIPOLbSq0sfWadnC6UtBwnMoJNlJg?usp=drive_link)

Alternatively, the dataset can be recreated by downloading
the original recordings and running the data preparation
pipeline in `notebooks/data_preparation.ipynb`.

The processed dataset is not stored directly in this repository
due to its size.
