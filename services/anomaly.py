import os
import json

import numpy as np
import pandas as pd


# =========================================================
# GLOBAL PROFILE CACHE
# =========================================================

_PROFILE = None


def _load_nasa_profile():
    """
    Loads the NASA_REAL normal telemetry profile once.
    """

    global _PROFILE

    if _PROFILE is not None:
        return _PROFILE

    base_dir = os.path.dirname(
        os.path.dirname(
            os.path.abspath(__file__)
        )
    )

    profile_path = os.path.join(
        base_dir,
        "config",
        "nasa_real_profile.json"
    )

    if not os.path.exists(profile_path):

        raise FileNotFoundError(
            "NASA_REAL profile not found:\n"
            f"{profile_path}"
        )

    with open(
        profile_path,
        "r",
        encoding="utf-8"
    ) as file:

        _PROFILE = json.load(file)

    return _PROFILE


# =========================================================
# RULE-BASED TELEMETRY CHECK
# =========================================================

def _check_telemetry_bounds(
    data: dict
):
    """
    Checks live telemetry against the learned NASA_REAL
    normal operating envelope.

    Returns:
        triggered: bool
        violations: list
        maximum_excursion: float
    """

    profile = _load_nasa_profile()

    feature_profile = profile["features"]

    violations = []

    max_excursion = 0.0

    # -----------------------------------------------------
    # Features where both low and high excursions matter.
    # -----------------------------------------------------

    bounded_features = [

        "voltage",

        "current",

        "temperature",

        "capacity",

        "health",

        "temp_rate_of_change",

        "voltage_rate_of_change",

        "cycle_percentage"
    ]

    for feature in bounded_features:

        if feature not in data:
            continue

        if feature not in feature_profile:
            continue

        value = float(
            data[feature]
        )

        p = feature_profile[
            feature
        ]

        q01 = float(
            p["q01"]
        )

        q99 = float(
            p["q99"]
        )

        normal_range = max(
            q99 - q01,
            1e-9
        )

        # -------------------------------------------------
        # Lower excursion
        # -------------------------------------------------

        if value < q01:

            excursion = (
                q01 - value
            ) / normal_range

            violations.append({

                "feature": feature,

                "direction": "LOW",

                "value": value,

                "limit": q01,

                "excursion": float(
                    excursion
                )
            })

            max_excursion = max(
                max_excursion,
                excursion
            )

        # -------------------------------------------------
        # Upper excursion
        # -------------------------------------------------

        elif value > q99:

            excursion = (
                value - q99
            ) / normal_range

            violations.append({

                "feature": feature,

                "direction": "HIGH",

                "value": value,

                "limit": q99,

                "excursion": float(
                    excursion
                )
            })

            max_excursion = max(
                max_excursion,
                excursion
            )

    return (
        len(violations) > 0,
        violations,
        float(max_excursion)
    )


# =========================================================
# PHYSICAL CONSISTENCY CHECK
# =========================================================

def _check_physical_consistency(
    data: dict
):
    """
    Checks relationships between telemetry values.

    Current project relationship:
        power = voltage * current
    """

    violations = []

    voltage = float(
        data.get(
            "voltage",
            0.0
        )
    )

    current = float(
        data.get(
            "current",
            0.0
        )
    )

    power = float(
        data.get(
            "power",
            0.0
        )
    )

    expected_power = (
        voltage
        *
        current
    )

    power_error = abs(
        power
        -
        expected_power
    )

    # -----------------------------------------------------
    # Numerical consistency threshold.
    # -----------------------------------------------------

    if power_error > 0.10:

        violations.append({

            "type": "power_consistency",

            "measured_power": power,

            "expected_power": expected_power,

            "error": power_error
        })

    return violations


# =========================================================
# SEVERITY
# =========================================================

def _calculate_rule_severity(
    max_excursion: float
):
    """
    Severity based on how far telemetry is outside
    the learned NASA_REAL normal envelope.

    These thresholds are simulator/application
    thresholds, not claims about real spacecraft
    safety limits.
    """

    if max_excursion >= 0.50:

        return "CRITICAL"

    if max_excursion >= 0.25:

        return "HIGH"

    return "WARNING"


# =========================================================
# MAIN ANOMALY PREDICTION
# =========================================================

def predict_anomaly(
    data: dict,
    model,
    scaler,
    features: list
):
    """
    Hybrid anomaly detector.

    Layer 1:
        Isolation Forest ML detector.

    Layer 2:
        NASA_REAL normal-envelope detector.

    Layer 3:
        Physical consistency checks.

    A record is considered anomalous when either:
        - Isolation Forest detects it
        OR
        - telemetry violates the learned normal envelope
        OR
        - physical consistency fails
    """

    # =====================================================
    # PREPARE INPUT
    # =====================================================

    df = pd.DataFrame(
        [data]
    )[features]

    scaled = scaler.transform(
        df
    )

    # =====================================================
    # ISOLATION FOREST
    # =====================================================

    prediction = model.predict(
        scaled
    )[0]

    ml_score = float(
        model.decision_function(
            scaled
        )[0]
    )

    ml_anomaly = bool(
        prediction == -1
    )

    # =====================================================
    # NASA NORMAL ENVELOPE
    # =====================================================

    rule_anomaly, violations, max_excursion = (
        _check_telemetry_bounds(
            data
        )
    )

    # =====================================================
    # PHYSICAL CONSISTENCY
    # =====================================================

    physical_violations = (
        _check_physical_consistency(
            data
        )
    )

    physical_anomaly = bool(
        len(physical_violations) > 0
    )

    # =====================================================
    # HYBRID DECISION
    # =====================================================

    is_anomaly = bool(
        ml_anomaly
        or
        rule_anomaly
        or
        physical_anomaly
    )

    # =====================================================
    # SEVERITY
    # =====================================================

    if not is_anomaly:

        severity = "NORMAL"

    else:

        rule_severity = (
            _calculate_rule_severity(
                max_excursion
            )
        )

        # -------------------------------------------------
        # ML-based severity
        # -------------------------------------------------

        if ml_score < -0.15:

            ml_severity = "CRITICAL"

        elif ml_score < -0.05:

            ml_severity = "HIGH"

        elif ml_score < 0:

            ml_severity = "WARNING"

        else:

            ml_severity = "WARNING"

        # -------------------------------------------------
        # Severity priority
        # -------------------------------------------------

        priority = {
            "NORMAL": 0,
            "WARNING": 1,
            "HIGH": 2,
            "CRITICAL": 3
        }

        if (
            priority[rule_severity]
            >
            priority[ml_severity]
        ):

            severity = rule_severity

        else:

            severity = ml_severity

    # =====================================================
    # DETECTION METHOD
    # =====================================================

    methods = []

    if ml_anomaly:

        methods.append(
            "ISOLATION_FOREST"
        )

    if rule_anomaly:

        methods.append(
            "NASA_NORMAL_ENVELOPE"
        )

    if physical_anomaly:

        methods.append(
            "PHYSICAL_CONSISTENCY"
        )

    detection_method = (
        " + ".join(methods)
        if methods
        else "NONE"
    )

    # =====================================================
    # RETURN
    # =====================================================

    return {

        "anomaly": is_anomaly,

        "score": round(
            ml_score,
            4
        ),

        "severity": severity,

        "detection_method": (
            detection_method
        ),

        "ml_anomaly": ml_anomaly,

        "rule_anomaly": rule_anomaly,

        "physical_anomaly": physical_anomaly,

        "violations": violations,

        "physical_violations": (
            physical_violations
        ),

        "max_excursion": round(
            max_excursion,
            4
        )
    }