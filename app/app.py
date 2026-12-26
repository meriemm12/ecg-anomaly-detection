import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
import torch
import torch.nn as nn


PROJECT_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = PROJECT_DIR / "models"
RESULTS_DIR = PROJECT_DIR / "results"
DATA_DIR = PROJECT_DIR / "data" / "processed"


st.set_page_config(
    page_title="ECG Anomaly Detection",
    page_icon="🫀",
    layout="wide",
    initial_sidebar_state="collapsed"
)

st.markdown("""
<style>

/* Import fonts */
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=IBM+Plex+Mono:wght@400;500;600&display=swap');

/* Main application background */
.stApp {
    background:
        radial-gradient(ellipse at 15% 0%, rgba(18, 92, 110, 0.22), transparent 40%),
        radial-gradient(ellipse at 90% 100%, rgba(12, 75, 95, 0.20), transparent 45%),
        #071722;
    color: #E6F1F5;
    font-family: 'DM Sans', sans-serif;
}

/* Main content width */
.block-container {
    max-width: 1250px;
    padding-top: 2.2rem;
    padding-bottom: 4rem;
}

/* Typography */
html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

h1, h2, h3 {
    color: #EAF4F7 !important;
    font-family: 'DM Sans', sans-serif !important;
    font-weight: 600 !important;
    letter-spacing: -0.5px;
}

h1 { font-size: 2.35rem !important; }
h2 { font-size: 1.65rem !important; }
h3 { font-size: 1.2rem !important; }

p, label, li {
    color: #B5C9D2;
}

small, .stCaption {
    color: #819DAA !important;
}

/* Header */
.hero {
    background: linear-gradient(115deg, #102D3D 0%, #104452 55%, #11666B 100%);
    border: 1px solid rgba(95, 205, 195, 0.22);
    border-radius: 18px;
    padding: 34px 38px;
    margin-bottom: 22px;
    box-shadow: 0 12px 35px rgba(0, 0, 0, 0.20);
}

.hero h1 {
    color: #F2FAFC !important;
    font-size: 2.35rem !important;
    margin: 8px 0 0 0;
    padding: 0;
}

.hero p {
    color: #B9D4DA;
    font-size: 1rem;
    margin: 9px 0 0 0;
}

.eyebrow {
    color: #62D9C7;
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 2px;
}

/* Section headings */
h2, h3 {
    border-bottom: none !important;
}

/* Result cards */
.card {
    background: linear-gradient(145deg, #122B39, #102531);
    border: 1px solid rgba(120, 170, 185, 0.19);
    border-radius: 15px;
    padding: 21px;
    border-top: 3px solid;
    box-shadow: 0 8px 22px rgba(0, 0, 0, 0.15);
    margin-bottom: 14px;
    min-height: 175px;
}

.card.ok {
    border-top-color: #39C9AD;
}

.card.alert {
    border-top-color: #F07878;
}

.name {
    color: #E9F4F7;
    font-size: 1.05rem;
    font-weight: 700;
}

.kind {
    color: #91AEBB;
    font-size: 0.82rem;
    margin-top: 5px;
}

.badge {
    display: inline-block;
    border-radius: 6px;
    padding: 6px 11px;
    margin: 15px 0;
    font-weight: 600;
    font-size: 0.82rem;
}

.ok .badge {
    background: rgba(57, 201, 173, 0.13);
    color: #64E1C8;
    border: 1px solid rgba(57, 201, 173, 0.25);
}

.alert .badge {
    background: rgba(240, 120, 120, 0.13);
    color: #FF9999;
    border: 1px solid rgba(240, 120, 120, 0.25);
}

.row {
    display: flex;
    justify-content: space-between;
    color: #9DB6C1;
    font-size: 0.85rem;
    padding: 5px 0;
    border-bottom: 1px solid rgba(140, 180, 190, 0.08);
}

.row b {
    color: #E5F1F4;
    font-family: 'IBM Plex Mono', monospace;
    font-weight: 500;
}

/* Upload area */
div[data-testid="stFileUploader"] {
    background: #102936;
    border: 1px dashed rgba(75, 190, 185, 0.55);
    border-radius: 14px;
    padding: 18px;
}

div[data-testid="stFileUploader"] section {
    background: transparent;
}

/* Input widgets */
div[data-baseweb="select"] > div,
div[data-baseweb="input"] > div {
    background: #102936;
    border-color: #315361;
    color: #E6F1F5;
}

div[data-testid="stCheckbox"] label,
div[data-testid="stRadio"] label {
    color: #C8DCE2 !important;
}

/* Buttons */
.stButton > button {
    background: linear-gradient(120deg, #128F91, #147C83);
    color: white !important;
    border: 1px solid rgba(92, 220, 205, 0.4);
    border-radius: 9px;
    font-weight: 600;
}

.stButton > button:hover {
    background: #159F9D;
    border-color: #69E4D3;
}

/* Alerts */
div[data-testid="stAlert"] {
    background: #112D3A;
    border: 1px solid rgba(100, 190, 190, 0.22);
    border-radius: 11px;
    color: #D9E9ED;
}

/* Dataframes */
div[data-testid="stDataFrame"] {
    border: 1px solid #294957;
    border-radius: 12px;
    overflow: hidden;
}

/* Metrics */
div[data-testid="stMetric"] {
    background: #122D3A;
    border: 1px solid rgba(100, 190, 190, 0.18);
    border-radius: 12px;
    padding: 16px;
}

div[data-testid="stMetricLabel"] {
    color: #9BB9C4 !important;
}

div[data-testid="stMetricValue"] {
    color: #61D9C7 !important;
    font-family: 'IBM Plex Mono', monospace;
}

/* Dividers */
hr {
    border-color: rgba(120, 180, 190, 0.17);
}

/* Links */
a {
    color: #61D9C7 !important;
}

/* Hide Streamlit branding */
#MainMenu, footer {
    visibility: hidden;
}

</style>

<div class="hero">
    <div class="eyebrow">CARDIOVASCULAR SIGNAL ANALYSIS / RESEARCH</div>
    <h1>ECG Anomaly Detection</h1>
    <p>
        Deep learning-based heartbeat analysis using three
        complementary anomaly detection approaches.
    </p>
</div>
""", unsafe_allow_html=True)

st.markdown("""
<div style="
    background:rgba(220,165,90,0.08);
    border:1px solid rgba(220,165,90,0.22);
    border-left:3px solid #D9A45F;
    border-radius:8px;
    padding:12px 16px;
    color:#D8C5A8;
    font-size:0.85rem;
    margin-bottom:24px;
">
    RESEARCH DEMONSTRATION &nbsp; | &nbsp;
    Not intended for clinical diagnosis or medical decision-making.
</div>
""", unsafe_allow_html=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class ECGAutoencoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv1d(1, 16, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv1d(16, 32, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv1d(32, 64, 3, stride=2, padding=1), nn.ReLU(),
            nn.Flatten(),
            nn.Linear(64 * 32, 16))
        self.decoder = nn.Sequential(
            nn.Linear(16, 64 * 32), nn.ReLU(),
            nn.Unflatten(1, (64, 32)),
            nn.ConvTranspose1d(64, 32, 3, stride=2, padding=1), nn.ReLU(),
            nn.ConvTranspose1d(32, 16, 3, stride=2, padding=1), nn.ReLU(),
            nn.ConvTranspose1d(16, 1, 3, stride=2, padding=1, output_padding=1))

    def forward(self, x):
        return self.decoder(self.encoder(x))


class ECGPredictor(nn.Module):
    # Change to 80 inputs and 170 outputs after retraining the forecaster
    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(200, 128), nn.ReLU(),
            nn.Linear(128, 64), nn.ReLU(),
            nn.Linear(64, 50))

    def forward(self, x):
        return self.network(x)


def load_state(model, filename):
    model.load_state_dict(torch.load(
        MODEL_DIR / filename, map_location=device, weights_only=True))
    return model.to(device).eval()


@st.cache_resource
def load_models():
    autoencoder = load_state(ECGAutoencoder(), "ecg_autoencoder.pth")
    prediction_model = load_state(ECGPredictor(), "prediction_mlp.pth")
    isolation_forest = joblib.load(MODEL_DIR / "isolation_forest.joblib")
    return autoencoder, isolation_forest, prediction_model


def load_thresholds():
    files = {
        "Autoencoder": "model_config.json",
        "Isolation Forest": "isolation_forest_config.json",
        "Prediction MLP": "prediction_mlp_config.json",
    }
    thresholds = {}
    for name, filename in files.items():
        with open(RESULTS_DIR / filename) as f:
            thresholds[name] = json.load(f)["threshold"]
    return thresholds


try:
    autoencoder, isolation_forest, prediction_model = load_models()
    thresholds = load_thresholds()
except Exception as e:
    st.error(f"Error loading models: {e}")
    st.stop()


st.header("Upload an ECG heartbeat")
st.write("Upload a CSV file containing exactly 250 ECG samples, "
         "or try a heartbeat from the test dataset.")

uploaded_file = st.file_uploader("Upload ECG heartbeat", type=["csv"])
use_sample = st.checkbox("Use a sample heartbeat from the test dataset")

heartbeat = None

if uploaded_file is not None:
    try:
        heartbeat = np.loadtxt(uploaded_file, delimiter=",")
        if heartbeat.size != 250 or not np.isfinite(heartbeat).all():
            st.error("The CSV file must contain exactly 250 numbers.")
            heartbeat = None
        else:
            heartbeat = heartbeat.reshape(250)
    except Exception as e:
        st.error(f"Could not read the CSV file: {e}")

elif use_sample:
    try:
        X_test = np.load(DATA_DIR / "X_test.npy")
        y_test = np.load(DATA_DIR / "y_test.npy")
    except FileNotFoundError:
        st.error("Test data not found. See the README to create it.")
        st.stop()
    kind = st.radio("Beat type", ["Normal", "Abnormal"], horizontal=True)
    ids = np.where(y_test == (kind == "Abnormal"))[0]
    n = st.number_input("Sample number", 0, len(ids) - 1, 0)
    heartbeat = X_test[ids[n]]
    st.write("Actual label:", kind)


if heartbeat is not None:
    heartbeat = (heartbeat - heartbeat.mean()) / (heartbeat.std() + 1e-8)

    st.subheader("ECG waveform (normalized)")
    st.line_chart(heartbeat, color="#0E7C86")

    x = torch.tensor(heartbeat, dtype=torch.float32).to(device)

    with torch.no_grad():
        rebuilt_tensor = autoencoder(x.view(1, 1, 250))
        ae_score = torch.mean((x - rebuilt_tensor.view(250)) ** 2).item()

        predicted = prediction_model(x[:200].view(1, -1)).view(-1)
        mlp_score = torch.mean((predicted - x[200:]) ** 2).item()

    if_score = float(-isolation_forest.decision_function(
        heartbeat.reshape(1, -1))[0])

    scores = {
        "Autoencoder": ae_score,
        "Isolation Forest": if_score,
        "Prediction MLP": mlp_score,
    }

    st.header("Results")

    kinds = {
        "Autoencoder": "Rebuilds the beat",
        "Isolation Forest": "Looks for rare patterns",
        "Prediction MLP": "Predicts the end of the beat",
    }

    for column, (model_name, score) in zip(st.columns(3), scores.items()):
        limit = thresholds[model_name]
        alarm = score > limit
        status = "alert" if alarm else "ok"
        label = "⚠ Unusual beat" if alarm else "✓ No anomaly detected"
        column.markdown(
            f'<div class="card {status}">'
            f'<div class="name">{model_name}</div>'
            f'<div class="kind">{kinds[model_name]}</div>'
            f'<div class="badge">{label}</div>'
            f'<div class="row"><span>Anomaly score</span><b>{score:.4f}</b></div>'
            f'<div class="row"><span>Alarm above</span><b>{limit:.4f}</b></div>'
            '</div>', unsafe_allow_html=True)

    alarms = sum(score > thresholds[name] for name, score in scores.items())
    st.caption(f"{alarms} of 3 models raised an alarm. Scores are not probabilities, "
               "and each model uses its own scale.")

    st.subheader("Where the autoencoder struggled")
    rebuilt = rebuilt_tensor.view(250).cpu().numpy()
    err = (heartbeat - rebuilt) ** 2
    worst = np.where(err > np.percentile(err, 90))[0]

    fig, ax = plt.subplots(figsize=(10, 3.5))
    ax.plot(heartbeat, color="#0B3C5D", label="Input")
    ax.plot(rebuilt, color="#0E9F8E", linestyle="--", label="Rebuilt")
    ax.scatter(worst, heartbeat[worst], color="#D64550", s=18,
               label="Largest 10% of errors")
    ax.set_xlabel("Sample (360 per second)")
    ax.set_ylabel("Normalized amplitude")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(alpha=0.2)
    ax.legend(frameon=False)
    st.pyplot(fig)
    plt.close(fig)
    st.caption("Red points are shown for every beat, normal ones included.")


st.header("Limitations")
st.markdown("""
- Expects 250 samples at 360 Hz, lead MLII, with the main peak at sample 100.
- Tested on only 7 patients.
- All models miss many abnormal beats.
- The prediction model is the weakest; do not rely on it.
""")