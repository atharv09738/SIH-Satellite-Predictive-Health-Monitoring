import json
import urllib.request


URL = "http://127.0.0.1:8889/api/live/next"

TOTAL = 100

normal_count = 0
anomaly_count = 0

critical_count = 0
high_count = 0
warning_count = 0


print("=" * 70)
print("LIVE STREAM + ML TEST")
print("=" * 70)


for i in range(TOTAL):

    with urllib.request.urlopen(URL) as response:

        data = json.loads(
            response.read().decode("utf-8")
        )


    anomaly = data["anomaly"]

    is_anomaly = anomaly["anomaly"]

    severity = anomaly["severity"]

    score = anomaly["score"]


    if is_anomaly:

        anomaly_count += 1

        if severity == "CRITICAL":
            critical_count += 1

        elif severity == "HIGH":
            high_count += 1

        elif severity == "WARNING":
            warning_count += 1

    else:

        normal_count += 1


    print(
        f"{i + 1:03d} | "
        f"Cycle={data['cycle_percentage']:.2f}% | "
        f"Health={data['telemetry']['health']:.2f} | "
        f"RUL={data['rul']['rul']:.2f} | "
        f"Anomaly={is_anomaly} | "
        f"Severity={severity} | "
        f"Score={score}"
    )


print("\n" + "=" * 70)
print("RESULT")
print("=" * 70)

print("Total records :", TOTAL)
print("Normal        :", normal_count)
print("Anomalies     :", anomaly_count)

print(
    "Anomaly rate  :",
    round(anomaly_count / TOTAL * 100, 2),
    "%"
)

print("\nSeverity:")
print("CRITICAL :", critical_count)
print("HIGH     :", high_count)
print("WARNING  :", warning_count)

print("=" * 70)