import pandas as pd


def predict_rul(data: dict, model, scaler, features: list):
    """
    Runs the XGBoost Remaining-Useful-Life regressor on a single telemetry record.
    """
    df = pd.DataFrame([data])[features]
    scaled = scaler.transform(df)

    rul = float(model.predict(scaled)[0])
    rul = max(0.0, rul)

    if rul < 50:
        status = "CRITICAL"
    elif rul < 150:
        status = "ATTENTION"
    else:
        status = "HEALTHY"

    return {
        "rul": round(rul, 1),
        "unit": "cycles",
        "status": status,
    }
