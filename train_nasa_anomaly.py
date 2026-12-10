import os
import joblib
import pandas as pd

from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler


# =========================================================
# PATHS
# =========================================================

BASE_DIR = os.path.dirname(
    os.path.abspath(__file__)
)

DATA_PATH = os.path.join(
    BASE_DIR,
    "data",
    "final_dataset_for_SIH.csv"
)

MODEL_DIR = os.path.join(
    BASE_DIR,
    "models"
)

os.makedirs(
    MODEL_DIR,
    exist_ok=True
)


# =========================================================
# FEATURES
# =========================================================

FEATURES = [
    "voltage",
    "current",
    "power",
    "temperature",
    "capacity",
    "health",
    "temp_rate_of_change",
    "voltage_rate_of_change",
    "cycle_percentage",
]


# =========================================================
# LOAD DATASET
# =========================================================

print("=" * 70)
print("NASA_REAL ANOMALY MODEL TRAINING")
print("=" * 70)

df = pd.read_csv(DATA_PATH)

print(
    "\nFull dataset:",
    df.shape
)


# =========================================================
# SELECT NASA_REAL NORMAL DATA ONLY
# =========================================================

normal_df = df[
    (df["source"] == "NASA_REAL") &
    (df["anomaly"] == 0)
].copy()

print(
    "NASA_REAL normal records:",
    len(normal_df)
)


if len(normal_df) < 100:

    raise ValueError(
        "Not enough NASA_REAL normal records."
    )


# =========================================================
# FEATURES
# =========================================================

X = normal_df[FEATURES].copy()


# =========================================================
# SCALE
# =========================================================

scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)


# =========================================================
# TRAIN ISOLATION FOREST
# =========================================================

print(
    "\nTraining NASA_REAL Isolation Forest..."
)

model = IsolationForest(
    n_estimators=300,
    contamination=0.01,
    random_state=42,
    n_jobs=-1
)

model.fit(X_scaled)


# =========================================================
# TRAINING CHECK
# =========================================================

predictions = model.predict(
    X_scaled
)

normal_count = (
    predictions == 1
).sum()

anomaly_count = (
    predictions == -1
).sum()


print(
    "\nTraining-set check:"
)

print(
    "Normal:",
    normal_count
)

print(
    "Anomaly:",
    anomaly_count
)

print(
    "Anomaly percentage:",
    round(
        anomaly_count /
        len(predictions) * 100,
        2
    ),
    "%"
)


# =========================================================
# SAVE AS CANDIDATE MODEL
# =========================================================

model_path = os.path.join(
    MODEL_DIR,
    "anomaly_model_nasa.pkl"
)

scaler_path = os.path.join(
    MODEL_DIR,
    "anomaly_scaler_nasa.pkl"
)

joblib.dump(
    model,
    model_path
)

joblib.dump(
    scaler,
    scaler_path
)


print("\n" + "=" * 70)

print(
    "✅ NASA_REAL ANOMALY MODEL CREATED"
)

print(
    "\nModel:"
)

print(model_path)

print(
    "\nScaler:"
)

print(scaler_path)

print("=" * 70)