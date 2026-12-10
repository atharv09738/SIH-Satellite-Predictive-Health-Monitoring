import os
import joblib
import pandas as pd

from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler


# ---------------------------------------------------------
# PATHS
# ---------------------------------------------------------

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

os.makedirs(MODEL_DIR, exist_ok=True)


# ---------------------------------------------------------
# FEATURES
# ---------------------------------------------------------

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


# ---------------------------------------------------------
# LOAD DATASET
# ---------------------------------------------------------

print("=" * 60)
print("Loading dataset...")
print("=" * 60)

df = pd.read_csv(DATA_PATH)

print(f"Dataset shape: {df.shape}")
print("\nAnomaly distribution:")
print(df["anomaly"].value_counts())


# ---------------------------------------------------------
# KEEP ONLY NORMAL DATA FOR TRAINING
# ---------------------------------------------------------

normal_df = df[df["anomaly"] == 0].copy()

print("\nNormal training records:", len(normal_df))


X_normal = normal_df[FEATURES].copy()


# ---------------------------------------------------------
# SCALE FEATURES
# ---------------------------------------------------------

scaler = StandardScaler()

X_scaled = scaler.fit_transform(X_normal)


# ---------------------------------------------------------
# TRAIN ISOLATION FOREST
# ---------------------------------------------------------

print("\nTraining Isolation Forest...")

model = IsolationForest(
    n_estimators=300,
    contamination=0.01,
    random_state=42,
    n_jobs=-1
)

model.fit(X_scaled)


# ---------------------------------------------------------
# SAVE MODEL + SCALER
# ---------------------------------------------------------

model_path = os.path.join(
    MODEL_DIR,
    "anomaly_model.pkl"
)

scaler_path = os.path.join(
    MODEL_DIR,
    "anomaly_scaler.pkl"
)

joblib.dump(model, model_path)
joblib.dump(scaler, scaler_path)


print("\n✅ Model saved:")
print(model_path)

print("\n✅ Scaler saved:")
print(scaler_path)


# ---------------------------------------------------------
# QUICK TRAINING CHECK
# ---------------------------------------------------------

predictions = model.predict(X_scaled)

normal_predictions = (predictions == 1).sum()
anomaly_predictions = (predictions == -1).sum()

print("\nTraining-set prediction:")
print("Normal:", normal_predictions)
print("Anomaly:", anomaly_predictions)

print("\nAnomaly percentage detected in training data:",
      round(anomaly_predictions / len(predictions) * 100, 2),
      "%")

print("=" * 60)
print("TRAINING COMPLETE")
print("=" * 60)