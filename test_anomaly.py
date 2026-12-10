import os
import joblib
import pandas as pd


BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATA_PATH = os.path.join(
    BASE_DIR,
    "data",
    "final_dataset_for_SIH.csv"
)

MODEL_DIR = os.path.join(
    BASE_DIR,
    "models"
)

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


# Load dataset
df = pd.read_csv(DATA_PATH)

# Load model
model = joblib.load(
    os.path.join(MODEL_DIR, "anomaly_model.pkl")
)

scaler = joblib.load(
    os.path.join(MODEL_DIR, "anomaly_scaler.pkl")
)


# =========================================================
# TEST NORMAL DATA
# =========================================================

normal_df = df[df["anomaly"] == 0].copy()

X_normal = normal_df[FEATURES]

X_normal_scaled = scaler.transform(X_normal)

normal_pred = model.predict(X_normal_scaled)

normal_anomalies = (normal_pred == -1).sum()
normal_correct = (normal_pred == 1).sum()

print("=" * 60)
print("NORMAL DATA TEST")
print("=" * 60)

print("Total normal records :", len(normal_pred))
print("Correctly normal     :", normal_correct)
print("False anomalies      :", normal_anomalies)

print(
    "False positive rate   :",
    round(
        normal_anomalies / len(normal_pred) * 100,
        2
    ),
    "%"
)


# =========================================================
# TEST KNOWN ANOMALIES
# =========================================================

anomaly_df = df[df["anomaly"] == 1].copy()

X_anomaly = anomaly_df[FEATURES]

X_anomaly_scaled = scaler.transform(X_anomaly)

anomaly_pred = model.predict(X_anomaly_scaled)

detected_anomalies = (anomaly_pred == -1).sum()
missed_anomalies = (anomaly_pred == 1).sum()

print("\n" + "=" * 60)
print("KNOWN ANOMALY TEST")
print("=" * 60)

print("Total anomaly records :", len(anomaly_pred))
print("Detected anomalies    :", detected_anomalies)
print("Missed anomalies      :", missed_anomalies)

print(
    "Detection rate         :",
    round(
        detected_anomalies / len(anomaly_pred) * 100,
        2
    ),
    "%"
)

print("=" * 60)