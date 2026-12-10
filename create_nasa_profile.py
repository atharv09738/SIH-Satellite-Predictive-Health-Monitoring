import os
import json
import pandas as pd


# =========================================================
# PATHS
# =========================================================

BASE_DIR = os.path.dirname(
    os.path.abspath(__file__)
)

DATA_PATH = os.path.join(
    BASE_DIR,
    "data",
    "final_dataset_for_SIH.csv"
)

CONFIG_DIR = os.path.join(
    BASE_DIR,
    "config"
)

PROFILE_PATH = os.path.join(
    CONFIG_DIR,
    "nasa_real_profile.json"
)

os.makedirs(
    CONFIG_DIR,
    exist_ok=True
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
# LOAD DATA
# =========================================================

print("=" * 70)
print("CREATING NASA_REAL NORMAL PROFILE")
print("=" * 70)

df = pd.read_csv(DATA_PATH)

print(
    f"\nFull dataset: {df.shape}"
)


# =========================================================
# NASA_REAL + NORMAL ONLY
# =========================================================

normal_df = df[
    (df["source"] == "NASA_REAL") &
    (df["anomaly"] == 0)
].copy()

normal_df = normal_df.sort_values(
    "cycle_percentage"
)

print(
    "NASA_REAL normal records:",
    len(normal_df)
)


# =========================================================
# BUILD FEATURE PROFILE
# =========================================================

profile = {
    "source": "NASA_REAL",
    "records_used": int(
        len(normal_df)
    ),
    "features": {},
    "relationships": {}
}


for feature in FEATURES:

    values = pd.to_numeric(
        normal_df[feature],
        errors="coerce"
    ).dropna()

    profile["features"][feature] = {

        "mean": float(
            values.mean()
        ),

        "std": float(
            values.std()
        ),

        "min": float(
            values.min()
        ),

        "max": float(
            values.max()
        ),

        "q01": float(
            values.quantile(0.01)
        ),

        "q05": float(
            values.quantile(0.05)
        ),

        "q25": float(
            values.quantile(0.25)
        ),

        "q50": float(
            values.quantile(0.50)
        ),

        "q75": float(
            values.quantile(0.75)
        ),

        "q95": float(
            values.quantile(0.95)
        ),

        "q99": float(
            values.quantile(0.99)
        )
    }


# =========================================================
# POWER RELATIONSHIP
# =========================================================

power_error = (
    normal_df["power"]
    -
    (
        normal_df["voltage"]
        *
        normal_df["current"]
    )
)

profile["relationships"][
    "power_minus_voltage_current"
] = {

    "mean_error": float(
        power_error.mean()
    ),

    "std_error": float(
        power_error.std()
    ),

    "mean_absolute_error": float(
        power_error.abs().mean()
    ),

    "max_absolute_error": float(
        power_error.abs().max()
    )
}


# =========================================================
# CORRELATION MATRIX
# =========================================================

correlation = normal_df[
    FEATURES
].corr()

profile["correlation"] = {

    feature_1: {

        feature_2: float(
            correlation.loc[
                feature_1,
                feature_2
            ]
        )

        for feature_2 in FEATURES
    }

    for feature_1 in FEATURES
}


# =========================================================
# CYCLE → HEALTH/RUL PROFILE
# =========================================================

cycle_health = (
    normal_df
    .groupby(
        pd.cut(
            normal_df["cycle_percentage"],
            bins=[
                0,
                0.5,
                1,
                2,
                3,
                4,
                5,
                6
            ],
            include_lowest=True
        )
    )
    .agg(
        cycle_mean=(
            "cycle_percentage",
            "mean"
        ),

        health_mean=(
            "health",
            "mean"
        ),

        capacity_mean=(
            "capacity",
            "mean"
        ),

        rul_mean=(
            "RUL",
            "mean"
        )
    )
    .reset_index()
)

profile["lifecycle"] = []

for _, row in cycle_health.iterrows():

    profile["lifecycle"].append({

        "cycle_percentage": float(
            row["cycle_mean"]
        ),

        "health": float(
            row["health_mean"]
        ),

        "capacity": float(
            row["capacity_mean"]
        ),

        "rul": float(
            row["rul_mean"]
        )
    })


# =========================================================
# SAVE
# =========================================================

with open(
    PROFILE_PATH,
    "w"
) as file:

    json.dump(
        profile,
        file,
        indent=4
    )


# =========================================================
# DISPLAY
# =========================================================

print(
    "\nNASA_REAL NORMAL RANGES"
)

print("-" * 70)

for feature in FEATURES:

    f = profile[
        "features"
    ][feature]

    print(
        f"{feature:28} "
        f"mean={f['mean']:.4f}  "
        f"std={f['std']:.4f}  "
        f"min={f['min']:.4f}  "
        f"max={f['max']:.4f}"
    )


print(
    "\nPOWER CONSISTENCY"
)

p = profile[
    "relationships"
][
    "power_minus_voltage_current"
]

print(
    "Mean absolute error:",
    round(
        p["mean_absolute_error"],
        8
    )
)

print(
    "Maximum absolute error:",
    round(
        p["max_absolute_error"],
        8
    )
)


print(
    "\nLIFECYCLE PROFILE"
)

for row in profile[
    "lifecycle"
]:

    print(
        f"Cycle={row['cycle_percentage']:.2f}% | "
        f"Health={row['health']:.2f} | "
        f"Capacity={row['capacity']:.3f} | "
        f"RUL={row['rul']:.1f}"
    )


print("\n" + "=" * 70)

print(
    "✅ NASA_REAL PROFILE CREATED"
)

print(
    PROFILE_PATH
)

print("=" * 70)