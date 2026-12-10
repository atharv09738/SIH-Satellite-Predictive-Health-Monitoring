import os
import json
import random
import numpy as np


class TelemetryGenerator:
    """
    NASA_REAL-based live telemetry simulator.

    Features:
    - Generates brand-new telemetry on every call.
    - Uses NASA_REAL lifecycle profile.
    - Maintains temporal continuity.
    - Calculates power = voltage * current.
    - Calculates temperature and voltage rate-of-change.
    - Gradually follows the NASA_REAL health/capacity lifecycle.
    - Generates rare automatic faults.
    - Supports manual fault injection for testing.
    """

    def __init__(self, profile_path=None, seed=42):

        # =====================================================
        # RANDOM GENERATORS
        # =====================================================

        self.rng = np.random.default_rng(seed)
        random.seed(seed)

        # =====================================================
        # PROFILE PATH
        # =====================================================

        if profile_path is None:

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

        self.profile_path = profile_path

        # =====================================================
        # LOAD NASA PROFILE
        # =====================================================

        if not os.path.exists(self.profile_path):

            raise FileNotFoundError(
                f"NASA profile not found:\n"
                f"{self.profile_path}"
            )

        with open(
            self.profile_path,
            "r",
            encoding="utf-8"
        ) as file:

            self.profile = json.load(file)

        self.features = self.profile["features"]

        self.lifecycle = sorted(
            self.profile["lifecycle"],
            key=lambda x: x["cycle_percentage"]
        )

        if not self.lifecycle:

            raise ValueError(
                "Lifecycle profile is empty."
            )

        # =====================================================
        # CYCLE LIMITS
        # =====================================================

        self.cycle_min = float(
            self.features[
                "cycle_percentage"
            ]["min"]
        )

        self.cycle_max = float(
            self.features[
                "cycle_percentage"
            ]["max"]
        )

        # =====================================================
        # RESET
        # =====================================================

        self.reset()

    # =========================================================
    # LIFECYCLE INTERPOLATION
    # =========================================================

    def _lifecycle_value(
        self,
        cycle_percentage,
        key
    ):

        x = np.array(
            [
                item["cycle_percentage"]
                for item in self.lifecycle
            ],
            dtype=float
        )

        y = np.array(
            [
                item[key]
                for item in self.lifecycle
            ],
            dtype=float
        )

        return float(
            np.interp(
                cycle_percentage,
                x,
                y
            )
        )

    # =========================================================
    # RESET
    # =========================================================

    def reset(self):

        start_cycle = max(
            self.cycle_min,
            0.02
        )

        # -----------------------------------------------------
        # Initial telemetry
        # -----------------------------------------------------

        initial_voltage = (
            self.features["voltage"]["mean"]
            +
            self.rng.normal(
                0,
                self.features["voltage"]["std"] * 0.15
            )
        )

        initial_current = (
            self.features["current"]["mean"]
            +
            self.rng.normal(
                0,
                self.features["current"]["std"] * 0.10
            )
        )

        initial_temperature = (
            self.features["temperature"]["mean"]
            +
            self.rng.normal(
                0,
                self.features["temperature"]["std"] * 0.15
            )
        )

        # -----------------------------------------------------
        # State
        # -----------------------------------------------------

        self.state = {

            "cycle_percentage": float(
                start_cycle
            ),

            "voltage": float(
                initial_voltage
            ),

            "current": float(
                initial_current
            ),

            "temperature": float(
                initial_temperature
            ),

            "capacity": self._lifecycle_value(
                start_cycle,
                "capacity"
            ),

            "health": self._lifecycle_value(
                start_cycle,
                "health"
            ),

            "previous_voltage": float(
                initial_voltage
            ),

            "previous_temperature": float(
                initial_temperature
            ),

            # -------------------------------------------------
            # Fault state
            # -------------------------------------------------

            "fault_active": False,

            "fault_type": None,

            "fault_remaining": 0,

            "fault_total_duration": 0,

            "fault_progress": 0.0,

            # -------------------------------------------------
            # Counter
            # -------------------------------------------------

            "step": 0
        }

        # Keep initial point inside normal learned range.

        self._clip_normal_state()

    # =========================================================
    # MANUAL FAULT TRIGGER
    # =========================================================

    def force_fault(
        self,
        fault_type,
        duration=12
    ):
        """
        Manually starts a specific fault.

        Intended for:
        - testing
        - demonstrations
        - SIH presentation

        Available faults:
        - thermal_event
        - over_current
        - voltage_degradation
        - sensor_drift
        """

        allowed_faults = {
            "thermal_event",
            "over_current",
            "voltage_degradation",
            "sensor_drift"
        }

        if fault_type not in allowed_faults:

            raise ValueError(
                f"Unknown fault type: {fault_type}\n"
                f"Allowed: {sorted(allowed_faults)}"
            )

        duration = max(
            int(duration),
            1
        )

        self.state["fault_active"] = True

        self.state["fault_type"] = fault_type

        self.state["fault_remaining"] = duration

        self.state["fault_total_duration"] = duration

        self.state["fault_progress"] = 0.0

        print(
            "\n⚠️ SIMULATED FAULT STARTED:",
            fault_type
        )

    # =========================================================
    # NORMAL TELEMETRY UPDATE
    # =========================================================

    def _update_normal(self):

        # -----------------------------------------------------
        # CYCLE
        # -----------------------------------------------------

        cycle_increment = self.rng.uniform(
            0.02,
            0.05
        )

        self.state["cycle_percentage"] += (
            cycle_increment
        )

        # Restart at the beginning after lifecycle end.

        if (
            self.state["cycle_percentage"]
            > self.cycle_max
        ):

            self.state["cycle_percentage"] = (
                self.cycle_min
            )

        cycle = self.state[
            "cycle_percentage"
        ]

        # -----------------------------------------------------
        # VOLTAGE
        # -----------------------------------------------------

        voltage_rate_mean = self.features[
            "voltage_rate_of_change"
        ]["mean"]

        voltage_rate_std = self.features[
            "voltage_rate_of_change"
        ]["std"]

        voltage_rate = self.rng.normal(
            voltage_rate_mean,
            voltage_rate_std * 0.12
        )

        voltage_rate = float(
            np.clip(
                voltage_rate,
                -0.10,
                0.10
            )
        )

        self.state["voltage"] += (
            voltage_rate
        )

        # Mild lifecycle drift.

        self.state["voltage"] -= (
            0.005 * cycle
        )

        # -----------------------------------------------------
        # CURRENT
        # -----------------------------------------------------

        current_mean = self.features[
            "current"
        ]["mean"]

        current_std = self.features[
            "current"
        ]["std"]

        current_target = (
            current_mean
            +
            self.rng.normal(
                0,
                current_std * 0.12
            )
        )

        self.state["current"] = (
            0.95 * self.state["current"]
            +
            0.05 * current_target
        )

        # -----------------------------------------------------
        # TEMPERATURE
        # -----------------------------------------------------

        temperature_rate_mean = self.features[
            "temp_rate_of_change"
        ]["mean"]

        temperature_rate_std = self.features[
            "temp_rate_of_change"
        ]["std"]

        temp_rate = self.rng.normal(
            temperature_rate_mean,
            temperature_rate_std * 0.10
        )

        temp_rate = float(
            np.clip(
                temp_rate,
                -0.50,
                0.50
            )
        )

        self.state["temperature"] += (
            temp_rate
        )

        # -----------------------------------------------------
        # HEALTH
        # -----------------------------------------------------

        target_health = (
            self._lifecycle_value(
                cycle,
                "health"
            )
        )

        health_noise = self.rng.normal(
            0,
            0.05
        )

        self.state["health"] = (
            0.96 * self.state["health"]
            +
            0.04 * (
                target_health
                +
                health_noise
            )
        )

        # -----------------------------------------------------
        # CAPACITY
        # -----------------------------------------------------

        target_capacity = (
            self._lifecycle_value(
                cycle,
                "capacity"
            )
        )

        capacity_noise = self.rng.normal(
            0,
            0.002
        )

        self.state["capacity"] = (
            0.96 * self.state["capacity"]
            +
            0.04 * (
                target_capacity
                +
                capacity_noise
            )
        )

    # =========================================================
    # AUTOMATIC RARE FAULT GENERATION
    # =========================================================

    def _maybe_start_fault(self):

        # Do nothing if a fault is already active.

        if self.state["fault_active"]:

            return

        # -----------------------------------------------------
        # Very rare simulation event.
        #
        # This is ONLY a simulator setting.
        # It is NOT claimed to be a real satellite
        # anomaly frequency.
        # -----------------------------------------------------

        fault_probability = 0.002

        if (
            self.rng.random()
            >= fault_probability
        ):

            return

        fault_types = [

            "thermal_event",

            "over_current",

            "voltage_degradation",

            "sensor_drift"
        ]

        fault_type = random.choice(
            fault_types
        )

        duration = int(
            self.rng.integers(
                8,
                18
            )
        )

        self.force_fault(
            fault_type,
            duration
        )

    # =========================================================
    # APPLY ACTIVE FAULT
    # =========================================================

    def _apply_fault(self):

        if not self.state["fault_active"]:

            return

        # -----------------------------------------------------
        # Progress should be based on original duration,
        # not the decreasing remaining duration.
        # -----------------------------------------------------

        total_duration = max(
            self.state[
                "fault_total_duration"
            ],
            1
        )

        elapsed = (
            total_duration
            -
            self.state[
                "fault_remaining"
            ]
            +
            1
        )

        self.state["fault_progress"] = (
            min(
                elapsed / total_duration,
                1.0
            )
        )

        severity = self.state[
            "fault_progress"
        ]

        fault_type = self.state[
            "fault_type"
        ]

        # =====================================================
        # THERMAL EVENT
        # =====================================================

        if fault_type == "thermal_event":

            temperature_range = (
                self.features[
                    "temperature"
                ]["q99"]
                -
                self.features[
                    "temperature"
                ]["q01"]
            )

            # Large progressive thermal excursion.

            self.state["temperature"] += (
                temperature_range
                * 0.12
                * (0.5 + severity)
            )

        # =====================================================
        # OVER CURRENT
        # =====================================================

        elif fault_type == "over_current":

            current_range = (
                self.features[
                    "current"
                ]["q99"]
                -
                self.features[
                    "current"
                ]["q01"]
            )

            # IMPORTANT:
            # Normal current is negative.
            #
            # Increasing load means the current becomes
            # MORE NEGATIVE, not more positive.

            self.state["current"] -= (
                current_range
                * 0.10
                * (0.5 + severity)
            )

            # Increased electrical load also produces heat.

            temperature_range = (
                self.features[
                    "temperature"
                ]["q99"]
                -
                self.features[
                    "temperature"
                ]["q01"]
            )

            self.state["temperature"] += (
                temperature_range
                * 0.025
                * severity
            )

        # =====================================================
        # VOLTAGE DEGRADATION
        # =====================================================

        elif fault_type == "voltage_degradation":

            voltage_range = (
                self.features[
                    "voltage"
                ]["q99"]
                -
                self.features[
                    "voltage"
                ]["q01"]
            )

            # Progressive voltage drop.

            self.state["voltage"] -= (
                voltage_range
                * 0.10
                * (0.5 + severity)
            )

        # =====================================================
        # SENSOR DRIFT
        # =====================================================

        elif fault_type == "sensor_drift":

            voltage_range = (
                self.features[
                    "voltage"
                ]["q99"]
                -
                self.features[
                    "voltage"
                ]["q01"]
            )

            temperature_range = (
                self.features[
                    "temperature"
                ]["q99"]
                -
                self.features[
                    "temperature"
                ]["q01"]
            )

            # Simulated sensor bias.

            self.state["voltage"] += (
                voltage_range
                * 0.08
                * severity
            )

            self.state["temperature"] += (
                temperature_range
                * 0.04
                * severity
            )

        # =====================================================
        # DECREASE REMAINING FAULT DURATION
        # =====================================================

        self.state["fault_remaining"] -= 1

        # =====================================================
        # CLEAR FAULT
        # =====================================================

        if (
            self.state[
                "fault_remaining"
            ]
            <= 0
        ):

            completed_fault = (
                self.state[
                    "fault_type"
                ]
            )

            print(
                "✅ SIMULATED FAULT CLEARED:",
                completed_fault
            )

            self.state[
                "fault_active"
            ] = False

            self.state[
                "fault_type"
            ] = None

            self.state[
                "fault_remaining"
            ] = 0

            self.state[
                "fault_total_duration"
            ] = 0

            self.state[
                "fault_progress"
            ] = 0.0

    # =========================================================
    # NORMAL VALUE CLIPPING
    # =========================================================

    def _clip_normal_state(self):

        for feature in [

            "voltage",

            "current",

            "temperature",

            "health",

            "capacity"
        ]:

            profile = self.features[
                feature
            ]

            self.state[feature] = float(
                np.clip(
                    self.state[feature],
                    profile["q01"],
                    profile["q99"]
                )
            )

    # =========================================================
    # NEXT TELEMETRY RECORD
    # =========================================================

    def next(self):

        # -----------------------------------------------------
        # 1. Normal evolution
        # -----------------------------------------------------

        self._update_normal()

        # -----------------------------------------------------
        # 2. Rare automatic fault
        # -----------------------------------------------------

        self._maybe_start_fault()

        # -----------------------------------------------------
        # 3. Apply active fault
        # -----------------------------------------------------

        self._apply_fault()

        # -----------------------------------------------------
        # 4. NORMAL clipping
        #
        # During a fault we deliberately DO NOT clip.
        # Otherwise anomalies would be forced back into
        # the normal distribution.
        # -----------------------------------------------------

        if not self.state["fault_active"]:

            self._clip_normal_state()

        # -----------------------------------------------------
        # 5. Current state
        # -----------------------------------------------------

        voltage = float(
            self.state["voltage"]
        )

        current = float(
            self.state["current"]
        )

        temperature = float(
            self.state["temperature"]
        )

        # -----------------------------------------------------
        # 6. Derived power
        # -----------------------------------------------------

        power = (
            voltage
            *
            current
        )

        # -----------------------------------------------------
        # 7. Rate of change
        # -----------------------------------------------------

        temp_rate = (
            temperature
            -
            self.state[
                "previous_temperature"
            ]
        )

        voltage_rate = (
            voltage
            -
            self.state[
                "previous_voltage"
            ]
        )

        # -----------------------------------------------------
        # 8. Update previous values
        # -----------------------------------------------------

        self.state[
            "previous_voltage"
        ] = voltage

        self.state[
            "previous_temperature"
        ] = temperature

        # -----------------------------------------------------
        # 9. Step counter
        # -----------------------------------------------------

        self.state[
            "step"
        ] += 1

        # -----------------------------------------------------
        # 10. Return telemetry
        # -----------------------------------------------------

        telemetry = {

            "voltage": round(
                voltage,
                6
            ),

            "current": round(
                current,
                6
            ),

            "power": round(
                power,
                6
            ),

            "temperature": round(
                temperature,
                6
            ),

            "capacity": round(
                float(
                    self.state[
                        "capacity"
                    ]
                ),
                6
            ),

            "health": round(
                float(
                    self.state[
                        "health"
                    ]
                ),
                6
            ),

            "temp_rate_of_change": round(
                float(
                    temp_rate
                ),
                6
            ),

            "voltage_rate_of_change": round(
                float(
                    voltage_rate
                ),
                6
            ),

            "cycle_percentage": round(
                float(
                    self.state[
                        "cycle_percentage"
                    ]
                ),
                6
            )
        }

        return telemetry

    # =========================================================
    # STATUS
    # =========================================================

    def status(self):

        return {

            "step": self.state[
                "step"
            ],

            "fault_active": self.state[
                "fault_active"
            ],

            "fault_type": self.state[
                "fault_type"
            ],

            "fault_remaining": self.state[
                "fault_remaining"
            ],

            "cycle_percentage": self.state[
                "cycle_percentage"
            ],

            "fault_progress": self.state[
                "fault_progress"
            ]
        }