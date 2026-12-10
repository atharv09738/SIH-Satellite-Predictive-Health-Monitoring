import os
import numpy as np

import joblib
import pandas as pd
import xgboost as xgb
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from services.telemetry_generator import TelemetryGenerator

from services.anomaly import predict_anomaly
from services.rul import predict_rul
from services.xai import explain_anomaly

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models")
DATA_PATH = os.path.join(BASE_DIR, "data", "final_dataset_for_SIH.csv")
STATIC_DIR = os.path.join(BASE_DIR, "static")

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

print("=" * 60)
print("Loading ML Models...")
print("=" * 60)

# Use the NASA-profile anomaly model used by the validated fault test.
# Fall back to the legacy filenames only if the NASA model artifacts are
# not present.
NASA_ANOMALY_MODEL_PATH = os.path.join(
    MODEL_DIR, "anomaly_model_nasa.pkl"
)
NASA_ANOMALY_SCALER_PATH = os.path.join(
    MODEL_DIR, "anomaly_scaler_nasa.pkl"
)

LEGACY_ANOMALY_MODEL_PATH = os.path.join(
    MODEL_DIR, "anomaly_model.pkl"
)
LEGACY_ANOMALY_SCALER_PATH = os.path.join(
    MODEL_DIR, "anomaly_scaler.pkl"
)

if os.path.exists(NASA_ANOMALY_MODEL_PATH) and os.path.exists(
    NASA_ANOMALY_SCALER_PATH
):
    ANOMALY_MODEL_PATH = NASA_ANOMALY_MODEL_PATH
    ANOMALY_SCALER_PATH = NASA_ANOMALY_SCALER_PATH
    ANOMALY_MODEL_NAME = "anomaly_model_nasa.pkl"
else:
    ANOMALY_MODEL_PATH = LEGACY_ANOMALY_MODEL_PATH
    ANOMALY_SCALER_PATH = LEGACY_ANOMALY_SCALER_PATH
    ANOMALY_MODEL_NAME = "anomaly_model.pkl"

anomaly_model = joblib.load(ANOMALY_MODEL_PATH)
anomaly_scaler = joblib.load(ANOMALY_SCALER_PATH)

# The RUL model is loaded via XGBoost's own portable model format (JSON),
# not Python's pickle/joblib. XGBoost does not guarantee that a model
# pickled on one machine/version will unpickle on another (this bit us on
# Windows with a newer XGBoost release) — its own save_model/load_model
# format is the officially supported, version-stable way to persist models.
rul_model = xgb.XGBRegressor()
rul_model.load_model(os.path.join(MODEL_DIR, "rul_model.json"))

rul_scaler = joblib.load(os.path.join(MODEL_DIR, "rul_scaler.pkl"))
dataset = pd.read_csv(DATA_PATH)

# Order the simulated "live feed" by how far each satellite/source is through
# its own lifecycle, so the dashboard tells a coherent story per source
# instead of jumping randomly between an early-life record and a near-failure
# one on every tick.
dataset = dataset.sort_values(["source", "cycle_percentage"]).reset_index(drop=True)

print(f"✅ Anomaly Detection Model Loaded: {ANOMALY_MODEL_NAME} (Isolation Forest)")
print("✅ RUL Model Loaded (XGBoost Regressor)")
print(f"✅ Reference dataset loaded: {len(dataset)} records")
print("=" * 60)

app = FastAPI(title="Orbital Sentinel — Satellite PHM")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class TelemetryInput(BaseModel):
    voltage: float
    current: float
    power: float
    temperature: float
    capacity: float
    health: float
    temp_rate_of_change: float
    voltage_rate_of_change: float
    cycle_percentage: float


@app.get("/health")
def health_check():
    return {"status": "ok", "models_loaded": True, "records": len(dataset)}


@app.get("/api/telemetry/count")
def telemetry_count():
    return {"count": len(dataset)}


@app.get("/api/telemetry")
def get_telemetry(index: int = 0):
    if index < 0 or index >= len(dataset):
        raise HTTPException(status_code=404, detail="Record index out of range")
    return dataset.iloc[index].to_dict()


@app.get("/api/telemetry/random")
def get_random_telemetry():
    return dataset.sample(1).iloc[0].to_dict()


@app.post("/api/anomaly/predict")
def anomaly_predict(data: TelemetryInput):
    return predict_anomaly(data.dict(), anomaly_model, anomaly_scaler, FEATURES)


@app.post("/api/rul/predict")
def rul_predict(data: TelemetryInput):
    return predict_rul(data.dict(), rul_model, rul_scaler, FEATURES)


@app.post("/api/xai/explain")
def xai_explain(data: TelemetryInput):
    return explain_anomaly(data.dict(), anomaly_model, anomaly_scaler, FEATURES)


# ---------------------------------------------------------------------------
# Live simulation feed: steps through the (sorted) dataset one record at a
# time so the dashboard can poll a single endpoint and render something that
# behaves like a live telemetry stream, driven entirely by real records.
# ---------------------------------------------------------------------------
def generate_recommendation(risk, xai_result, rul_value):
    """
    Turns risk level + SHAP explanation into a plain-language, actionable
    recommendation for ground control — the final step the problem
    statement asks for, on top of detection/diagnosis/RUL.
    """
    rul_text = f"{rul_value:.0f}" if rul_value is not None else "unknown"

    if risk == "critical":
        top_feature = xai_result["top_features"][0]["feature"] if xai_result else "overall health"
        return (
            f"CRITICAL: Immediate ground-control review recommended. "
            f"{top_feature.replace('_', ' ').title()} is the dominant driver of degradation. "
            f"Estimated {rul_text} cycles remain."
        )
    elif risk == "watch":
        return (
            f"WATCH: Estimated {rul_text} cycles remaining. "
            f"Recommend scheduling preventive maintenance and reducing non-critical load "
            f"within the next operational window."
        )
    else:
        return "SAFE: No immediate action required. Continue standard monitoring cadence."

_live_state = {"i": 0}

# -----------------------------------------------------------
# JUDGE DEMO MODE
# -----------------------------------------------------------
# A dedicated simulator instance lets judges trigger a controlled
# fault from the dashboard while the same live API continues to
# run anomaly detection, RUL prediction and XAI.
# Fault injection uses live_generator; no automatic fault stream.
demo_state = {
    "active": False,
    "fault_type": None,
    "duration": 12,
}

# The dashboard's normal live stream is generated by the same validated
# TelemetryGenerator used by the fault-validation test. It does NOT walk the
# mixed anomaly dataset, so normal operation stays nominal until a judge
# explicitly injects a fault.
live_generator = TelemetryGenerator(seed=42)
LIVE_HISTORY = []
LIVE_HISTORY_LEN = 30

class DemoFaultRequest(BaseModel):
    fault_type: str
    duration: int = 12

ALLOWED_DEMO_FAULTS = {
    "thermal_event",
    "over_current",
    "voltage_degradation",
    "sensor_drift",
}

@app.get("/api/demo/status")
def demo_status():
    status = live_generator.status()
    return {
        "active": demo_state["active"],
        "fault_type": demo_state["fault_type"],
        "duration": demo_state["duration"],
        "generator": status,
    }

@app.post("/api/demo/fault")
def start_demo_fault(data: DemoFaultRequest):
    fault_type = str(data.fault_type).strip().lower()
    if fault_type not in ALLOWED_DEMO_FAULTS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported demo fault: {fault_type}"
        )

    duration = max(4, min(int(data.duration), 30))

    live_generator.reset()
    LIVE_HISTORY.clear()
    live_generator.force_fault(fault_type, duration=duration)

    demo_state["active"] = True
    demo_state["fault_type"] = fault_type
    demo_state["duration"] = duration

    _live_state["i"] = 0

    return {
        "status": "started",
        "mode": "JUDGE_DEMO",
        "fault_type": fault_type,
        "duration": duration,
    }

@app.post("/api/demo/reset")
def reset_demo_fault():
    live_generator.reset()
    LIVE_HISTORY.clear()
    demo_state["active"] = False
    demo_state["fault_type"] = None
    demo_state["duration"] = 12
    _live_state["i"] = 0
    return {"status": "reset", "mode": "NORMAL_SIMULATION"}


@app.get("/api/live/next")
def live_next():
    """
    Advance the controlled live telemetry simulator by one record.

    Normal mode:
        TelemetryGenerator produces nominal telemetry.

    Judge-demo mode:
        The same generator carries a manually injected fault, so judges can
        watch the exact anomaly -> severity -> recovery pipeline live.
    """
    telemetry = live_generator.next()
    status = live_generator.status()

    anomaly_result = predict_anomaly(
        telemetry, anomaly_model, anomaly_scaler, FEATURES
    )
    rul_result = predict_rul(
        telemetry, rul_model, rul_scaler, FEATURES
    )

    xai_result = None
    if anomaly_result["anomaly"]:
        xai_result = explain_anomaly(
            telemetry, anomaly_model, anomaly_scaler, FEATURES
        )

    live_risk = (
        "critical"
        if rul_result["rul"] < 50
        else "watch"
        if rul_result["rul"] < 150
        else "safe"
    )

    recommendation = generate_recommendation(
        live_risk, xai_result, rul_result["rul"]
    )

    LIVE_HISTORY.append({
        "telemetry": dict(telemetry),
        "cycle_percentage": float(telemetry["cycle_percentage"]),
        "health": float(telemetry["health"]),
    })
    if len(LIVE_HISTORY) > LIVE_HISTORY_LEN:
        LIVE_HISTORY.pop(0)

    active_now = bool(status.get("fault_active", False))
    demo_fault_type = demo_state["fault_type"] if demo_state["active"] else None

    response = {
        "index": int(status.get("step", 0)),
        "source": "DEMO-SAT-001" if demo_state["active"] else "SIM-SAT-001",
        "cycle": int(status.get("step", 0)),
        "cycle_percentage": float(telemetry["cycle_percentage"]),
        "true_fault_type": str(demo_fault_type or ""),
        "true_severity": "CONTROLLED_DEMO" if demo_state["active"] else "",
        "telemetry": telemetry,
        "anomaly": anomaly_result,
        "rul": rul_result,
        "xai": xai_result,
        "recommendation": recommendation,
        "demo_mode": bool(demo_state["active"]),
        "demo_fault_type": demo_fault_type,
        "demo_progress": float(status.get("fault_progress", 0.0)),
        "demo_fault_active": active_now,
    }

    # When the generator clears the injected fault, automatically return to
    # nominal simulator mode. We intentionally keep the same generator so the
    # next samples are a real recovery/normal stream rather than a dataset jump.
    if demo_state["active"] and not active_now:
        demo_state["active"] = False
        demo_state["fault_type"] = None
        demo_state["duration"] = 12

    return response


@app.post("/api/live/reset")
def live_reset():
    live_generator.reset()
    LIVE_HISTORY.clear()
    demo_state["active"] = False
    demo_state["fault_type"] = None
    demo_state["duration"] = 12
    _live_state["i"] = 0
    return {"status": "reset", "mode": "NORMAL_SIMULATION"}
 
@app.get("/api/forecast")
def forecast():
    """Forecast from the same live simulator stream shown on the dashboard."""
    history = [
        {
            "cycle": item["cycle_percentage"],
            "health": item["health"],
        }
        for item in LIVE_HISTORY[-LIVE_HISTORY_LEN:]
    ]

    latest_rul = None

    if LIVE_HISTORY:
        telemetry = LIVE_HISTORY[-1]["telemetry"]
        rul_result = predict_rul(
            telemetry, rul_model, rul_scaler, FEATURES
        )
        latest_rul = rul_result["rul"]

    projected = []
    if history and latest_rul is not None:
        last_cycle = history[-1]["cycle"]
        last_health = history[-1]["health"]
        span = max(float(latest_rul), 1.0)

        for step in range(1, 21):
            frac = step / 20
            projected.append({
                "cycle": float(last_cycle + frac * span),
                "health": float(max(0.0, last_health * (1 - frac))),
            })

    if latest_rul is None:
        risk = "safe"
    elif latest_rul < 50:
        risk = "critical"
    elif latest_rul < 150:
        risk = "watch"
    else:
        risk = "safe"

    recommendation = generate_recommendation(
        risk, None, latest_rul
    )

    return {
        "history": history,
        "projected": projected,
        "latest_rul": latest_rul,
        "risk": risk,
        "recommendation": recommendation,
    }


# Serve the dashboard itself. Mounted last so it never shadows the /api/*
# routes above. Visiting the app's root URL loads the full dashboard.
app.mount("/", StaticFiles(directory=STATIC_DIR, html=True), name="static")


if __name__ == "__main__":
    import uvicorn

    port = int(os.environ.get("PORT", 8889))
    uvicorn.run(app, host="0.0.0.0", port=port, log_level="info")
