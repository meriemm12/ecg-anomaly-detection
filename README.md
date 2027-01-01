# ECG Heartbeat Anomaly Detection

Detecting abnormal ECG heartbeats with models that learn from normal heartbeats only, using the MIT-BIH Arrhythmia Database. We compare a convolutional autoencoder, an Isolation Forest and a prediction-based multilayer perceptron (MLP), plus a simple Z-score baseline.

**[Open the web application](https://ecg-anomaly-detection-dl-project.streamlit.app)** (educational demonstration, not a medical diagnostic tool)

## Run the application (3 commands)

```bash
git clone https://github.com/meriemm12/ecg-anomaly-detection.git && cd ecg-anomaly-detection
pip install -r requirements.txt
streamlit run app/app.py
```

Upload one of the files in `demo_samples/` to test it. A virtual environment is recommended.

## Results (test set, saved models)

| Model | ROC-AUC | PR-AUC | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|---:|
| Isolation Forest | **0.9478** | **0.5991** | **0.6364** | **0.2074** | **0.3128** |
| Z-score baseline | 0.9418 | 0.5838 | 0.5673 | 0.1198 | 0.1978 |
| Convolutional autoencoder | 0.9081 | 0.3840 | 0.2869 | 0.1488 | 0.1959 |
| Prediction-based MLP | 0.5441 | 0.1073 | 0.1420 | 0.0605 | 0.0848 |

Isolation Forest performed best, but it still missed about 79% of abnormal heartbeats at its threshold: ranking beats well is not the same as detecting them. Five-seed results, threshold, event-based, drift and error analyses are in `results/`, the notebooks and the report.

## Dataset

**Source:** [MIT-BIH Arrhythmia Database, PhysioNet](https://physionet.org/content/mitdb/1.0.0/) (48 half-hour, two-channel recordings from 47 subjects, 360 Hz; Open Data Commons Attribution License v1.0).

| Description | Value |
|---|---:|
| Total heartbeats | 100,677 |
| Normal / abnormal | 90,086 / 10,591 |
| Samples per heartbeat | 250 |
| Training / validation / test patients | 29 / 7 / 7 |

Preprocessing: paced records 102, 104, 107 and 217 excluded; MLII lead only; 100 samples before and 150 from each annotated beat; each beat normalised on its own; split by patient. See [DATASHEET.md](DATASHEET.md).

## Reproduce the experiments

The processed data is too large for the repository. Either:

- download the [prepared dataset (Google Drive)](https://drive.google.com/drive/folders/1VfzaIPOLbSq0sfWadnC6UtBwnMoJNlJg?usp=drive_link) and extract the files into `data/processed/`, or
- run `notebooks/data_preparation.ipynb`, which downloads the original recordings and builds them.

Then run the notebooks from the `notebooks/` folder:

1. `autoencoder_model.ipynb`
2. `isolation_forest.ipynb`
3. `prediction_detector.ipynb`
4. `model_comparison.ipynb`

`python src/multi_seed.py` repeats training with five seeds. `autoencoder_v1_no_bottleneck.ipynb` records the first autoencoder attempt. The MLP was trained without a fixed seed, so retraining it gives slightly different numbers.

## Repository structure

```text
app/          Streamlit application
data/         download script (processed data goes in data/processed/)
demo_samples/ six test heartbeats
experiments/  Experiment documentation and final performance summary
models/       saved trained weights (autoencoder, Isolation Forest, MLP)
notebooks/    data preparation, training and evaluation
report/       report sources and figures
results/      thresholds, predictions and metrics
src/          Reusable code and documentation for data, models, training and evaluation
```

Also: `DATASHEET.md`, `MODEL_CARD.md`, `requirements.txt`.

## Limitations

- One database, recorded at one hospital in the 1970s.
- Only 7 validation and 7 test patients, with abnormal beats unevenly spread.
- Performance varies strongly between patients; one global threshold does not suit all.
- The models are not reliable enough for clinical screening or diagnosis.

## References

- Moody, G. B., & Mark, R. G. (2001). The impact of the MIT-BIH Arrhythmia Database.
- Goldberger, A. L., et al. (2000). PhysioBank, PhysioToolkit, and PhysioNet.

See the report for the full bibliography.
