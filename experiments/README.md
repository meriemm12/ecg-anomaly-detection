# Experiments

This folder contains a summary of the experiments conducted
for ECG heartbeat anomaly detection.

## Experiments performed

1. **Convolutional Autoencoder:** Reconstruction-based anomaly
   detection, including architecture development and bottleneck
   evaluation.

2. **Isolation Forest:** Anomaly detection using features extracted
   from normal heartbeats.

3. **Prediction-based MLP:** Prediction-based anomaly detection.

4. **Z-score baseline:** A simple statistical baseline used for
   comparison.

5. **Model comparison and additional analyses:** Comparison of
   model performance, threshold sensitivity, multiple-seed
   evaluation, event-based evaluation, drift and error analysis.

## Experiment implementation

The experiments are implemented in the notebooks directory.
See the corresponding notebooks for the training and evaluation
procedures.

## Results

The file `experiment_summary.csv` contains the final test-set
performance metrics.

Additional metrics, predictions and analysis outputs are stored
in the `results/` directory.

## Configuration

Model configurations and hyperparameters are documented in the configs/ directory through separate JSON files for the Autoencoder, Isolation Forest, MLP, and Z-score baseline.

The corresponding notebooks contain the implementation details and experimental procedures.