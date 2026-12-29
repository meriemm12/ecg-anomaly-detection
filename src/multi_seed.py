"""Train each model with 5 seeds. Saves a results table only; saved models are not touched.
Put this file in src/ and run:  python src/multi_seed.py"""
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (average_precision_score, precision_recall_fscore_support,
                             roc_auc_score)

ROOT = Path(__file__).resolve().parent.parent
D = ROOT / "data" / "processed"
OUT = ROOT / "results" / "multi_seed_results.csv"

def load(name):
    return np.load(D / f"{name}.npy")

X_train, y_train = load("X_train").astype("float32"), load("y_train")
X_val, y_val = load("X_val").astype("float32"), load("y_val")
X_test, y_test = load("X_test").astype("float32"), load("y_test")
normal = X_train[y_train == 0]
val_normal = X_val[y_val == 0]
assert len(normal) == 60195 and len(y_test) == 15918, "Unexpected data"

class Autoencoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv1d(1, 16, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv1d(16, 32, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv1d(32, 64, 3, stride=2, padding=1), nn.ReLU(),
            nn.Flatten(), nn.Linear(64 * 32, 16))
        self.decoder = nn.Sequential(
            nn.Linear(16, 64 * 32), nn.ReLU(), nn.Unflatten(1, (64, 32)),
            nn.ConvTranspose1d(64, 32, 3, stride=2, padding=1), nn.ReLU(),
            nn.ConvTranspose1d(32, 16, 3, stride=2, padding=1), nn.ReLU(),
            nn.ConvTranspose1d(16, 1, 3, stride=2, padding=1, output_padding=1))

    def forward(self, x):
        return self.decoder(self.encoder(x))

def make_mlp():
    return nn.Sequential(nn.Linear(200, 128), nn.ReLU(),
                         nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 50))

def ae_errors(model, b):
    x = b.unsqueeze(1)
    return ((model(x) - x) ** 2).mean(dim=(1, 2))

def mlp_errors(model, b):
    return ((model(b[:, :200]) - b[:, 200:]) ** 2).mean(dim=1)

def train_and_score(build, errors, seed):
    torch.manual_seed(seed)
    model = build()
    opt = torch.optim.Adam(model.parameters(), lr=0.001)
    data = torch.from_numpy(normal)
    for epoch in range(20):
        for idx in torch.randperm(len(data)).split(128):
            loss = errors(model, data[idx]).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        print(f"  seed {seed} epoch {epoch + 1}/20", end="\r")
    model.eval()
    with torch.no_grad():
        score = lambda X: np.concatenate(
            [errors(model, b).numpy() for b in torch.from_numpy(X).split(512)])
        return score(val_normal), score(X_test)

def forest_score(seed):
    m = IsolationForest(n_estimators=200, contamination="auto",
                        random_state=seed, n_jobs=-1).fit(normal)
    return -m.decision_function(val_normal), -m.decision_function(X_test)

runs = {
    "Isolation Forest": forest_score,
    "Prediction MLP": lambda s: train_and_score(make_mlp, mlp_errors, s),
    "Autoencoder": lambda s: train_and_score(Autoencoder, ae_errors, s),
}
rows = []
for name, run in runs.items():
    for seed in range(5):
        val_scores, test_scores = run(seed)
        flags = test_scores > np.percentile(val_scores, 95)
        p, r, f1, _ = precision_recall_fscore_support(
            y_test, flags, average="binary", zero_division=0)
        rows.append(dict(model=name, seed=seed,
                         roc_auc=roc_auc_score(y_test, test_scores),
                         pr_auc=average_precision_score(y_test, test_scores),
                         precision=p, recall=r, f1=f1))
        pd.DataFrame(rows).to_csv(OUT, index=False)   # saved after every run
        print(f"{name} seed {seed}: ROC-AUC {rows[-1]['roc_auc']:.4f} F1 {f1:.4f}      ")

table = pd.DataFrame(rows).drop(columns="seed").groupby("model").agg(["mean", "std"])
print("\n" + table.T.to_string(float_format="%.4f"))
