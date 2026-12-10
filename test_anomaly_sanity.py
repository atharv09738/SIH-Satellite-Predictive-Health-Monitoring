import os
import joblib
import pandas as pd

from services.anomaly import predict_anomaly


# =========================================================
# PATHS
# =========================================================

BASE_DIR = os.path.dirname(
    os.path.abspath(__file__)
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
# LOAD NASA MODEL
# =========================================================

model = joblib.load(
    os.path.join(
        MODEL_DIR,
        "anomaly_model_nasa.pkl"
    )
)

scaler = joblib.load(
    os.path.join(
        MODEL_DIR,
        "anomaly_scaler_nasa.pkl"
    )
)


# =========================================================
# BASE NORMAL RECORD
# =========================================================

normal = {
    "voltage": 3.5,
    "current": -1.86,
    "temperature": 33.0,
    "capacity": 1.85,
    "health": 93.0,
    "temp_rate_of_change": 0.0,
    "voltage_rate_of_change": 0.0,
    "cycle_percentage": 0.5,
}

normal["power"] = (
    normal["voltage"]
    * normal["current"]
)


# =========================================================
# TEST CASES
# =========================================================

tests = {

    "NORMAL": normal,

    "EXTREME TEMPERATURE": {
        **normal,
        "temperature": 70.0,
        "temp_rate_of_change": 15.0,
        "power": (
            normal["voltage"]
            * normal["current"]
        )
    },

    "EXTREME LOW VOLTAGE": {
        **normal,
        "voltage": 1.5,
        "voltage_rate_of_change": -1.0,
        "power": (
            1.5
            * normal["current"]
        )
    },

    "EXTREME HIGH VOLTAGE": {
        **normal,
        "voltage": 10.0,
        "voltage_rate_of_change": 1.0,
        "power": (
            10.0
            * normal["current"]
        )
    },

    "EXTREME CURRENT": {
        **normal,
        "current": -8.0,
        "power": (
            normal["voltage"]
            * -8.0
        )
    },

    "EXTREME POSITIVE CURRENT": {
        **normal,
        "current": 8.0,
        "power": (
            normal["voltage"]
            * 8.0
        )
    },

    "EXTREME SENSOR DRIFT": {
        **normal,
        "voltage": 0.5,
        "temperature": 5.0,
        "voltage_rate_of_change": -2.0,
        "temp_rate_of_change": -10.0,
        "power": (
            0.5
            * normal["current"]
        )
    }
}


# =========================================================
# RUN
# =========================================================

print("=" * 75)
print("ANOMALY MODEL SANITY CHECK")
print("=" * 75)


for name, telemetry in tests.items():

    result = predict_anomaly(
        telemetry,
        model,
        scaler,
        FEATURES
    )

    print(
        f"{name:28} | "
        f"Anomaly={str(result['anomaly']):5} | "
        f"Severity={result['severity']:8} | "
        f"Score={result['score']}"
    )


print("=" * 75)
print("TEST COMPLETE")
print("=" * 75)