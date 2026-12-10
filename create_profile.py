import os
import json
import pandas as pd


# =========================================================
# PATHS
# =========================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATA_PATH = os.path.join(
    BASE_DIR,
    "data",
    "final_dataset_for_SIH.csv"
)

PROFILE_DIR = os.path.join(
    BASE_DIR,
    "config"
)

PROFILE_PATH = os.path.join(
    PROFILE_DIR,
    "normal_profile.json"
)

os.makedirs(PROFILE_DIR, exist_ok=True)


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
# LOAD DATA
# =========================================================

print("=" * 70)
print("CREATING NORMAL TELEMETRY PROFILE")
print("=" * 70)

df = pd.read_csv(DATA_PATH)

print(f"\nFull dataset shape: {df.shape}")


# =========================================================
# ONLY NORMAL RECORDS
# =========================================================

normal_df = df[df["anomaly"] == 0].copy()

print(f"Normal records used: {len(normal_df)}")


# =========================================================
# BUILD PROFILE
# =========================================================

profile = {
    "records_used": int(len(normal_df)),
    "features": {}
}


for feature in FEATURES:

    values = pd.to_numeric(
        normal_df[feature],
        errors="coerce"
    ).dropna()

    profile["features"][feature] = {
        "mean": float(values.mean()),
        "std": float(values.std()),
        "min": float(values.min()),
        "max": float(values.max()),
        "q01": float(values.quantile(0.01)),
        "q05": float(values.quantile(0.05)),
        "q50": float(values.quantile(0.50)),
        "q95": float(values.quantile(0.95)),
        "q99": float(values.quantile(0.99)),
    }


# =========================================================
# RELATIONSHIP CHECKS
# =========================================================

# Power relationship
power_error = (
    normal_df["power"]
    - (normal_df["voltage"] * normal_df["current"])
)

profile["relationships"] = {
    "power_minus_voltage_current": {
        "mean": float(power_error.mean()),
        "std": float(power_error.std()),
        "absolute_mean_error": float(power_error.abs().mean()),
        "absolute_max_error": float(power_error.abs().max()),
    }
}


# =========================================================
# CORRELATION MATRIX
# =========================================================

correlation = normal_df[FEATURES].corr()

profile["correlation"] = {
    column: {
        row: float(correlation.loc[column, row])
        for row in FEATURES
    }
    for column in FEATURES
}


# =========================================================
# SAVE PROFILE
# =========================================================

with open(PROFILE_PATH, "w") as file:
    json.dump(profile, file, indent=4)


# =========================================================
# DISPLAY IMPORTANT INFORMATION
# =========================================================

print("\n" + "=" * 70)
print("NORMAL TELEMETRY RANGES")
print("=" * 70)

for feature in FEATURES:

    f = profile["features"][feature]

    print(
        f"{feature:28} "
        f"mean={f['mean']:.4f}   "
        f"std={f['std']:.4f}   "
        f"min={f['min']:.4f}   "
        f"max={f['max']:.4f}"
    )


print("\n" + "=" * 70)
print("POWER CONSISTENCY CHECK")
print("=" * 70)

p = profile["relationships"]["power_minus_voltage_current"]

print(
    "Mean |Power - Voltage*Current| :",
    round(p["absolute_mean_error"], 6)
)

print(
    "Max  |Power - Voltage*Current| :",
    round(p["absolute_max_error"], 6)
)


print("\n" + "=" * 70)
print("PROFILE CREATED")
print("=" * 70)

print("Saved to:")
print(PROFILE_PATH)