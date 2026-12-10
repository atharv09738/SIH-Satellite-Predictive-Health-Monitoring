import os
import joblib
import numpy as np
import pandas as pd
import xgboost as xgb

from services.telemetry_generator import TelemetryGenerator
from services.rul import predict_rul


# =========================================================
# PATHS
# =========================================================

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
# LOAD RUL MODEL
# =========================================================

print("=" * 70)
print("RUL MODEL DIAGNOSTIC TEST")
print("=" * 70)

rul_model = xgb.XGBRegressor()

rul_model.load_model(
    os.path.join(
        MODEL_DIR,
        "rul_model.json"
    )
)

rul_scaler = joblib.load(
    os.path.join(
        MODEL_DIR,
        "rul_scaler.pkl"
    )
)


# =========================================================
# TEST 1 — HISTORICAL NORMAL DATA
# =========================================================

df = pd.read_csv(DATA_PATH)

normal_df = (
    df[df["anomaly"] == 0]
    .sort_values("cycle_percentage")
    .reset_index(drop=True)
)

historical_rul = []

for _, row in normal_df.iterrows():

    telemetry = {
        feature: float(row[feature])
        for feature in FEATURES
    }

    result = predict_rul(
        telemetry,
        rul_model,
        rul_scaler,
        FEATURES
    )

    historical_rul.append(
        result["rul"]
    )


historical_rul = np.array(
    historical_rul,
    dtype=float
)


print("\n" + "=" * 70)
print("HISTORICAL NORMAL DATA")
print("=" * 70)

print(
    "Records:",
    len(historical_rul)
)

print(
    "Minimum RUL:",
    round(historical_rul.min(), 2)
)

print(
    "Maximum RUL:",
    round(historical_rul.max(), 2)
)

print(
    "Average RUL:",
    round(historical_rul.mean(), 2)
)


# =========================================================
# TEST 2 — LIVE GENERATED DATA
# =========================================================

generator = TelemetryGenerator(
    seed=42
)

live_rul = []
live_cycles = []
live_health = []

print("\n" + "=" * 70)
print("LIVE GENERATED DATA")
print("=" * 70)


for i in range(100):

    telemetry = generator.next()

    result = predict_rul(
        telemetry,
        rul_model,
        rul_scaler,
        FEATURES
    )

    rul = float(result["rul"])

    live_rul.append(rul)
    live_cycles.append(
        telemetry["cycle_percentage"]
    )
    live_health.append(
        telemetry["health"]
    )

    print(
        f"{i + 1:03d} | "
        f"Cycle={telemetry['cycle_percentage']:.2f}% | "
        f"Health={telemetry['health']:.2f} | "
        f"RUL={rul:.2f}"
    )


live_rul = np.array(
    live_rul,
    dtype=float
)


# =========================================================
# RUL JUMP ANALYSIS
# =========================================================

rul_changes = np.abs(
    np.diff(live_rul)
)

large_jumps = (
    rul_changes > 300
).sum()


print("\n" + "=" * 70)
print("LIVE RUL STATISTICS")
print("=" * 70)

print(
    "Minimum RUL:",
    round(live_rul.min(), 2)
)

print(
    "Maximum RUL:",
    round(live_rul.max(), 2)
)

print(
    "Average RUL:",
    round(live_rul.mean(), 2)
)

print(
    "Largest consecutive jump:",
    round(rul_changes.max(), 2)
)

print(
    "Jumps greater than 300 cycles:",
    int(large_jumps)
)


# =========================================================
# FINAL DIAGNOSIS
# =========================================================

print("\n" + "=" * 70)
print("DIAGNOSTIC SUMMARY")
print("=" * 70)

if large_jumps > 0:

    print(
        "⚠️ Large RUL jumps detected in generated telemetry."
    )

    print(
        "The next step is to inspect the RUL training distribution"
    )

    print(
        "and feature compatibility between training data and"
    )

    print(
        "the new live telemetry generator."
    )

else:

    print(
        "✅ No large RUL jumps detected in this test."
    )

print("=" * 70)