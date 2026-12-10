# 🚀 Orbital Sentinel — Satellite Predictive Health Management

**An AI-powered satellite health monitoring and predictive maintenance system** developed for the Smart India Hackathon (SIH).

Orbital Sentinel monitors simulated satellite telemetry, detects abnormal operating conditions, predicts Remaining Useful Life (RUL), and provides explainable insights to support timely maintenance decisions.

## 🌌 Project Overview

Satellites operate in demanding environments where even minor changes in voltage, current, temperature, or battery health can indicate potential system degradation.

Orbital Sentinel addresses this challenge through an integrated predictive health management platform that combines machine learning, continuous telemetry simulation, anomaly detection, and explainable AI.

The platform provides a real-time-style monitoring dashboard where users can observe incoming telemetry, identify anomalies, monitor satellite health, and demonstrate fault scenarios.

## ✨ Key Features

### 1. Live Telemetry Monitoring
- Continuously generates new telemetry records using a NASA-based operational profile.
- Maintains temporal continuity between successive readings.
- Updates the dashboard automatically through periodic API polling.
- Monitors voltage, current, power, temperature, capacity, health, and degradation indicators.

**Note:** The current implementation uses a simulated live telemetry generator. It is not yet connected to physical satellite sensors or an external satellite telemetry feed.

### 2. AI-Based Anomaly Detection
- Uses an Isolation Forest machine learning model.
- Combines ML predictions with NASA-based normal operating envelope checks.
- Includes physical consistency checks for telemetry relationships.
- Identifies abnormal readings and assigns severity levels:
  - NORMAL
  - WARNING
  - HIGH
  - CRITICAL

### 3. Remaining Useful Life (RUL) Prediction
- Uses an XGBoost regression model.
- Estimates the remaining operational cycles based on telemetry and degradation indicators.
- Displays predictive health information to support maintenance planning.

### 4. Explainable AI (XAI)
- Generates SHAP-based explanations for detected anomalies.
- Identifies telemetry features contributing to abnormal predictions.
- Helps users understand why the system flagged a particular record.

### 5. Controlled Anomaly Demonstration
Orbital Sentinel includes a dedicated fault-injection interface for demonstrations and testing.

Users can manually trigger four simulated fault scenarios:

- Thermal Event
- Over-Current
- Voltage Degradation
- Sensor Drift

The system injects the selected fault into the telemetry stream, allowing users to observe anomaly detection, severity assessment, and subsequent recovery.

A reset control restores normal simulated operation.

The telemetry generator also contains a rare automatic fault-generation mechanism.

## 🧠 Technology Stack

| Component | Technology |
|---|---|
| Backend | Python, FastAPI |
| Frontend | HTML, CSS, JavaScript |
| Anomaly Detection | Isolation Forest |
| RUL Prediction | XGBoost |
| Explainable AI | SHAP |
| Data Processing | Pandas, NumPy |
| Model Management | Joblib |
| API Server | Uvicorn |

## 🏗️ System Architecture

The application follows this processing pipeline:

1. **Telemetry Generation:** Generates continuous simulated satellite telemetry.
2. **Data Processing:** Extracts and prepares relevant sensor features.
3. **Anomaly Detection:** Evaluates incoming records using the hybrid anomaly detection system.
4. **RUL Prediction:** Estimates remaining useful operational cycles.
5. **Explainability:** Generates SHAP explanations when anomalies are detected.
6. **Dashboard Visualization:** Displays telemetry, anomaly alerts, health indicators, predictions, and detection evidence.

## 📂 Project Structure

```text
SIH_webapp/
│
├── app.py
│
├── config/
│   ├── nasa_real_profile.json
│   └── normal_profile.json
│
├── data/
│   └── final_dataset_for_SIH.csv
│
├── models/
│   ├── anomaly_model_nasa.pkl
│   ├── anomaly_scaler_nasa.pkl
│   ├── rul_model.json
│   └── rul_scaler.pkl
│
├── services/
│   ├── anomaly.py
│   ├── rul.py
│   ├── xai.py
│   └── telemetry_generator.py
│
├── static/
│   ├── index.html
│   ├── app.js
│   └── vendor/
│
├── requirements.txt
└── README.md
```

## ⚙️ Installation and Setup

### Prerequisites

- Python 3.10 or later recommended.
- pip package manager.
- Git.

### Step 1: Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd SIH_webapp
```

### Step 2: Install dependencies

```bash
pip install -r requirements.txt
```

### Step 3: Start the application

```bash
python app.py
```

### Step 4: Open the dashboard

Navigate to:

```text
http://localhost:8889
```

The dashboard and backend API are served by the same FastAPI application.

## 🔌 API Endpoints

| Endpoint | Method | Description |
|---|---|---|
| `/health` | GET | Checks server and model status |
| `/api/telemetry` | GET | Retrieves a telemetry record |
| `/api/telemetry/random` | GET | Retrieves a random dataset record |
| `/api/telemetry/count` | GET | Returns dataset record count |
| `/api/anomaly/predict` | POST | Performs anomaly detection |
| `/api/rul/predict` | POST | Predicts remaining useful life |
| `/api/xai/explain` | POST | Generates explainability results |
| `/api/live/next` | GET | Generates and evaluates the next live telemetry record |
| `/api/live/reset` | POST | Resets the live simulation |
| `/api/demo/fault` | POST | Injects a controlled fault |
| `/api/demo/reset` | POST | Resets the demonstration fault |
| `/api/demo/status` | GET | Returns current demonstration status |
| `/api/forecast` | GET | Returns health and RUL forecast information |

## 🎯 Demonstration Workflow

For a project demonstration:

1. Start the application.
2. Open the Orbital Sentinel dashboard.
3. Observe the continuously updating normal telemetry.
4. Select one of the available fault-injection controls.
5. Observe the injected fault entering the telemetry stream.
6. Monitor the anomaly detection result and severity.
7. Examine the explainable AI evidence.
8. Observe the fault progression and recovery.
9. Use the reset control to return to normal simulated operation.

This enables judges to observe the complete anomaly detection pipeline rather than relying on prerecorded screenshots.

## 📊 Scope and Limitations

- The current live feed is generated through a software-based telemetry simulator.
- Actual hardware-connected satellite telemetry integration is a future extension.
- Anomaly detection operates on the available telemetry features and trained models.
- RUL estimates operational cycles; it does not predict orbital collisions.
- Actual orbital collision prediction would require separate orbital tracking and conjunction data.

## 🔮 Future Enhancements

- Integration with actual satellite telemetry sources.
- Hardware and IoT sensor connectivity.
- Advanced streaming infrastructure.
- Improved anomaly classification and adaptive thresholds.
- Historical anomaly analytics and reporting.
- Deployment on cloud infrastructure.

## 🏆 Project Objective

To develop an intelligent, explainable, and continuously operating satellite health monitoring platform that can identify abnormal behaviour, estimate remaining useful life, and support predictive maintenance through data-driven insights.

**Orbital Sentinel — Detect Early. Predict Ahead. Protect Satellite Operations.**
