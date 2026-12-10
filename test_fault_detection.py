import os
import joblib

from services.telemetry_generator import TelemetryGenerator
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
# LOAD MODEL
# =========================================================

MODEL_PATH = os.path.join(
    MODEL_DIR,
    "anomaly_model_nasa.pkl"
)

SCALER_PATH = os.path.join(
    MODEL_DIR,
    "anomaly_scaler_nasa.pkl"
)

model = joblib.load(MODEL_PATH)

scaler = joblib.load(SCALER_PATH)


# =========================================================
# FAULTS
# =========================================================

FAULT_TYPES = [
    "thermal_event",
    "over_current",
    "voltage_degradation",
    "sensor_drift",
]


# =========================================================
# CONFIGURATION
# =========================================================

FAULT_DURATION = 12

# Number of samples checked after fault clears
RECOVERY_RECORDS = 3


# =========================================================
# SEVERITY ORDER
# =========================================================

SEVERITY_LEVEL = {
    "NORMAL": 0,
    "WARNING": 1,
    "HIGH": 2,
    "CRITICAL": 3,
}


# =========================================================
# HEADER
# =========================================================

print("=" * 75)
print("PHM FAULT DETECTION VALIDATION")
print("=" * 75)

print("\nModel:")
print("anomaly_model_nasa.pkl")

print("\nFault duration:")
print(FAULT_DURATION, "records")

print("\nRecovery validation:")
print(RECOVERY_RECORDS, "records")


# =========================================================
# OVERALL RESULTS
# =========================================================

overall_results = []


# =========================================================
# TEST EACH FAULT
# =========================================================

for fault_type in FAULT_TYPES:

    print("\n" + "=" * 75)
    print(
        f"TESTING FAULT: {fault_type}"
    )
    print("=" * 75)

    # -----------------------------------------------------
    # NEW GENERATOR
    # -----------------------------------------------------

    generator = TelemetryGenerator(
        seed=42
    )

    # -----------------------------------------------------
    # NORMAL PRE-FAULT TELEMETRY
    # -----------------------------------------------------

    print("\nNORMAL PRE-FAULT TELEMETRY")

    normal_anomalies = 0

    for i in range(5):

        telemetry = generator.next()

        result = predict_anomaly(
            telemetry,
            model,
            scaler,
            FEATURES
        )

        if result["anomaly"]:
            normal_anomalies += 1

        print(
            f"{i + 1:02d} | "
            f"Temp={telemetry['temperature']:.2f} | "
            f"Voltage={telemetry['voltage']:.3f} | "
            f"Current={telemetry['current']:.3f} | "
            f"Anomaly={result['anomaly']} | "
            f"Severity={result['severity']} | "
            f"Score={result['score']:.4f}"
        )

    # -----------------------------------------------------
    # START FAULT
    # -----------------------------------------------------

    generator.force_fault(
        fault_type,
        duration=FAULT_DURATION
    )

    detected = 0

    first_detection = None

    peak_severity = "NORMAL"

    peak_severity_value = 0

    severity_counts = {
        "NORMAL": 0,
        "WARNING": 0,
        "HIGH": 0,
        "CRITICAL": 0
    }

    print("\nFAULT TELEMETRY")

    # -----------------------------------------------------
    # FAULT RECORDS
    # -----------------------------------------------------

    for i in range(FAULT_DURATION):

        # Check state BEFORE next() because the generator
        # clears the fault during the final fault record.

        fault_was_active = (
            generator.status()["fault_active"]
        )

        telemetry = generator.next()

        result = predict_anomaly(
            telemetry,
            model,
            scaler,
            FEATURES
        )

        # -------------------------------------------------
        # DETECTION
        # -------------------------------------------------

        if result["anomaly"]:

            detected += 1

            if first_detection is None:
                first_detection = i + 1

        # -------------------------------------------------
        # SEVERITY
        # -------------------------------------------------

        severity = result["severity"]

        if severity in severity_counts:

            severity_counts[
                severity
            ] += 1

        severity_value = SEVERITY_LEVEL.get(
            severity,
            0
        )

        if severity_value > peak_severity_value:

            peak_severity_value = severity_value
            peak_severity = severity

        # -------------------------------------------------
        # OUTPUT
        # -------------------------------------------------

        status = (
            "ACTIVE"
            if fault_was_active
            else "CLEARING"
        )

        print(
            f"{i + 1:02d} | "
            f"{status:<8} | "
            f"Temp={telemetry['temperature']:.2f} | "
            f"Voltage={telemetry['voltage']:.3f} | "
            f"Current={telemetry['current']:.3f} | "
            f"Anomaly={result['anomaly']} | "
            f"Severity={severity} | "
            f"Score={result['score']:.4f} | "
            f"Method={result['detection_method']}"
        )

    # =====================================================
    # RECOVERY TEST
    # =====================================================

    recovery_false_positives = 0

    recovery_severities = []

    print("\nRECOVERY TELEMETRY")

    for i in range(RECOVERY_RECORDS):

        telemetry = generator.next()

        result = predict_anomaly(
            telemetry,
            model,
            scaler,
            FEATURES
        )

        if result["anomaly"]:

            recovery_false_positives += 1

        recovery_severities.append(
            result["severity"]
        )

        print(
            f"{i + 1:02d} | "
            f"Temp={telemetry['temperature']:.2f} | "
            f"Voltage={telemetry['voltage']:.3f} | "
            f"Current={telemetry['current']:.3f} | "
            f"Anomaly={result['anomaly']} | "
            f"Severity={result['severity']} | "
            f"Score={result['score']:.4f} | "
            f"Method={result['detection_method']}"
        )

    # =====================================================
    # METRICS
    # =====================================================

    detection_rate = (
        detected
        /
        FAULT_DURATION
        *
        100
    )

    if first_detection is not None:

        detection_latency = (
            first_detection
        )

    else:

        detection_latency = "NOT DETECTED"

    recovery_rate = (
        (
            RECOVERY_RECORDS
            -
            recovery_false_positives
        )
        /
        RECOVERY_RECORDS
        *
        100
    )

    # =====================================================
    # SUMMARY
    # =====================================================

    print("\nSUMMARY")

    print(
        "Fault records:",
        FAULT_DURATION
    )

    print(
        "Detected anomalies:",
        detected
    )

    print(
        "Detection rate:",
        round(
            detection_rate,
            2
        ),
        "%"
    )

    print(
        "First detection:",
        (
            f"Record {detection_latency}"
            if isinstance(
                detection_latency,
                int
            )
            else detection_latency
        )
    )

    print(
        "Peak severity:",
        peak_severity
    )

    print(
        "NORMAL:",
        severity_counts["NORMAL"]
    )

    print(
        "WARNING:",
        severity_counts["WARNING"]
    )

    print(
        "HIGH:",
        severity_counts["HIGH"]
    )

    print(
        "CRITICAL:",
        severity_counts["CRITICAL"]
    )

    print(
        "Recovery false positives:",
        recovery_false_positives,
        "/",
        RECOVERY_RECORDS
    )

    print(
        "Recovery normal rate:",
        round(
            recovery_rate,
            2
        ),
        "%"
    )

    # -----------------------------------------------------
    # SAVE RESULT
    # -----------------------------------------------------

    overall_results.append({

        "fault": fault_type,

        "detection_rate": round(
            detection_rate,
            2
        ),

        "detected": detected,

        "records": FAULT_DURATION,

        "first_detection": first_detection,

        "peak_severity": peak_severity,

        "recovery_false_positives":
            recovery_false_positives,

        "recovery_normal_rate":
            round(
                recovery_rate,
                2
            )
    })


# =========================================================
# FINAL OVERALL SUMMARY
# =========================================================

print("\n" + "=" * 75)
print("OVERALL VALIDATION SUMMARY")
print("=" * 75)

print(
    f"{'FAULT':<25}"
    f"{'DETECTION':<15}"
    f"{'FIRST':<12}"
    f"{'PEAK':<12}"
    f"{'RECOVERY':<12}"
)

print("-" * 75)

total_detected = 0
total_records = 0

for result in overall_results:

    print(
        f"{result['fault']:<25}"
        f"{result['detection_rate']:>6.2f}%       "
        f"{str(result['first_detection']):<12}"
        f"{result['peak_severity']:<12}"
        f"{result['recovery_normal_rate']:>6.2f}%"
    )

    total_detected += result["detected"]

    total_records += result["records"]


# =========================================================
# OVERALL DETECTION
# =========================================================

overall_detection_rate = (
    total_detected
    /
    total_records
    *
    100
)

print("-" * 75)

print(
    "OVERALL DETECTION RATE:",
    round(
        overall_detection_rate,
        2
    ),
    "%"
)

print(
    "TOTAL DETECTED:",
    total_detected,
    "/",
    total_records
)


# =========================================================
# COMPLETION
# =========================================================

print("\n" + "=" * 75)
print("FAULT DETECTION VALIDATION COMPLETE")
print("=" * 75)