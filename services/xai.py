import pandas as pd
import shap

_explainer_cache = {}


def _get_explainer(model):
    key = id(model)
    if key not in _explainer_cache:
        _explainer_cache[key] = shap.TreeExplainer(model)
    return _explainer_cache[key]


def explain_anomaly(data: dict, model, scaler, features: list):
    """
    Produces a SHAP-based explanation for why a record was (or wasn't)
    flagged as anomalous, in a human-readable form the dashboard can render
    without needing pre-baked PNGs.
    """
    df = pd.DataFrame([data])[features]
    scaled = scaler.transform(df)
    scaled_df = pd.DataFrame(scaled, columns=features)

    explainer = _get_explainer(model)
    shap_values = explainer.shap_values(scaled_df)
    if isinstance(shap_values, list):
        shap_values = shap_values[0]
    values = shap_values[0]

    contributions = sorted(zip(features, values), key=lambda x: abs(x[1]), reverse=True)

    top_features = [
        {"feature": f, "contribution": round(float(v), 4)} for f, v in contributions[:5]
    ]

    pred = model.predict(scaled)[0]
    prediction_label = "ANOMALY" if pred == -1 else "NORMAL"

    explanation = []
    for i, tf in enumerate(top_features[:3], start=1):
        direction = "pushed this record toward anomaly" if tf["contribution"] < 0 else "pushed this record toward normal"
        label = tf["feature"].replace("_", " ").title()
        explanation.append(f"{i}. {label} ({direction}, contribution {tf['contribution']})")

    return {
        "prediction": prediction_label,
        "top_features": top_features,
        "explanation": explanation,
    }
