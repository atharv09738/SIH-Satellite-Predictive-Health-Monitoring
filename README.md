# 🛰️ Orbital Sentinel – Satellite Predictive Health Management

An AI-powered Satellite Predictive Health Monitoring System developed as part of the **Smart India Hackathon (SIH)**.

Orbital Sentinel is a machine learning-based web application designed to continuously monitor satellite health, process live telemetry streams, detect abnormal operating conditions, predict the Remaining Useful Life (RUL) of satellite components, and provide explainable AI insights.

The system combines Machine Learning, continuous telemetry monitoring, predictive analytics, and Explainable AI into a unified dashboard to support proactive spacecraft health monitoring and predictive maintenance.

---

## 🚀 Project Overview

Satellites continuously generate telemetry data through various onboard sensors. Monitoring these parameters is essential for identifying abnormal operating conditions, detecting potential system failures, and understanding component degradation.

Orbital Sentinel processes satellite telemetry using an integrated live simulation engine that continuously generates new telemetry records and feeds them into the machine learning pipeline.

The incoming data is automatically evaluated through anomaly detection and predictive health models. The dashboard continuously receives and visualizes the generated telemetry, allowing users to monitor satellite health, identify anomalies, observe system degradation, and understand the factors influencing model predictions.

Unlike a static monitoring system, Orbital Sentinel provides a continuous live-streaming environment with automated monitoring and controlled fault injection, enabling users to observe how the system behaves when abnormal satellite conditions occur.

---

## ✨ Key Features

### 1. Live Satellite Telemetry Streaming

- Implements a continuous live telemetry generation engine using the `TelemetryGenerator` service.
- Generates new satellite telemetry records dynamically.
- Uses NASA-based operational profiles and simulated telemetry parameters.
- Streams newly generated telemetry records to the backend API.
- Automatically feeds incoming telemetry into the machine learning pipeline.
- Provides continuous updates to the dashboard through periodic API polling.
- Maintains changing telemetry values to simulate ongoing satellite operations.

### 2. 24/7 Continuous Satellite Health Monitoring

- Provides continuous satellite health monitoring while the application is running.
- Automatically processes incoming telemetry records without requiring manual input.
- Continuously monitors important spacecraft parameters.
- Displays updated satellite health information through an interactive dashboard.
- Tracks incoming telemetry, anomaly alerts, and predictive health indicators.
- Helps identify abnormal operating conditions as they occur.
- Provides centralized monitoring of the satellite's simulated operational state.

### 3. AI-Based Anomaly Detection

- Implements the **Isolation Forest** machine learning algorithm.
- Uses a NASA-based normal operating envelope for additional anomaly validation.
- Combines machine learning predictions with physical consistency checks.
- Detects abnormal satellite operating conditions in incoming live telemetry.
- Identifies unusual patterns in voltage, current, temperature, power, and other parameters.
- Assigns anomaly severity levels:
  - NORMAL
  - WARNING
  - HIGH
  - CRITICAL
- Generates anomaly detection evidence to help understand abnormal operating conditions.

### 4. Remaining Useful Life (RUL) Prediction

- Uses an **XGBoost regression model**.
- Estimates the remaining operational cycles of satellite components.
- Evaluates degradation-related telemetry parameters.
- Continuously updates predictive health information as new telemetry is processed.
- Classifies predicted component health into different operational status levels.
- Supports predictive maintenance by identifying potential component degradation.

### 5. Explainable Artificial Intelligence (XAI)

- Integrates **SHAP (SHapley Additive exPlanations)**.
- Explains why a telemetry record has been classified as anomalous.
- Identifies the telemetry features contributing to abnormal model predictions.
- Provides feature-level detection evidence.
- Helps users understand the reasoning behind anomaly detection results.
- Improves transparency and interpretability of machine learning predictions.

### 6. Controlled Anomaly and Fault Injection

- Provides a dedicated fault-injection mechanism for controlled demonstrations.
- Allows users to manually introduce simulated satellite faults.
- Supports the following fault scenarios:
  - Thermal Event
  - Over-Current
  - Voltage Degradation
  - Sensor Drift
- Injects selected faults directly into the telemetry generation process.
- Allows users to observe how the anomaly detection system responds to injected faults.
- Displays the resulting anomaly severity and explainability evidence.
- Includes fault reset functionality to restore normal simulated operation.
- Also supports a low-probability automatic fault-generation mechanism.

### 7. Interactive Satellite Monitoring Dashboard

- Displays continuously updating satellite telemetry.
- Visualizes important spacecraft parameters and their trends.
- Presents satellite health information.
- Displays real-time anomaly detection results.
- Shows anomaly severity and detection evidence.
- Presents Remaining Useful Life predictions.
- Displays SHAP-based explanations.
- Provides controlled fault-injection and reset controls.
- Offers a centralized interface for continuous satellite health monitoring.

### 8. Backend API Integration

- Built using **FastAPI**.
- Integrates telemetry generation with trained machine learning models.
- Connects the backend monitoring pipeline with the frontend dashboard.
- Provides endpoints for telemetry retrieval, live streaming, anomaly detection, RUL prediction, and explainability.
- Supports controlled fault injection and simulation reset operations.
- Serves both the dashboard and backend API through a single Python application.

---

## 🛠️ Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Backend Framework | FastAPI |
| Machine Learning | Scikit-learn |
| Anomaly Detection | Isolation Forest |
| RUL Prediction | XGBoost |
| Explainable AI | SHAP |
| Data Processing | Pandas, NumPy |
| Frontend | HTML, CSS, JavaScript |
| Data Visualization | Chart.js |
| Telemetry Generation | Python-based Telemetry Generator |
| Dataset | NASA-based and simulated telemetry data |
| Model Storage | Pickle (.pkl), Joblib, XGBoost JSON |

---

## 📂 Project Structure

```text
SIH_webapp/
│
├── app.py
│
├── requirements.txt
│
├── config/
│   ├── nasa_real_profile.json
│   └── normal_profile.json
│
├── models/
│   ├── anomaly_model_nasa.pkl
│   ├── anomaly_scaler_nasa.pkl
│   ├── rul_model.json
│   └── rul_scaler.pkl
│
├── data/
│   └── final_dataset_for_SIH.csv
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
│   │
│   └── vendor/
│       └── chart.umd.js
│
├── README.md
│
└── .gitignore
```

---

## ⚙️ Installation and Setup

Follow these instructions to run Orbital Sentinel on your local machine.

### Prerequisites

Make sure you have installed:

- Python 3.10 or higher
- pip (Python package manager)
- Git

### Step 1: Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### Step 2: Navigate to the Project Directory

```bash
cd SIH_webapp
```

### Step 3: Create a Virtual Environment

```bash
python -m venv venv
```

### Step 4: Activate the Virtual Environment

**For Windows:**

```bash
venv\Scripts\activate
```

**For macOS/Linux:**

```bash
source venv/bin/activate
```

### Step 5: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 6: Run the Application

```bash
python app.py
```

### Step 7: Open the Dashboard

Open your browser and visit:

```text
http://localhost:8889
```

The complete dashboard and backend API are served through a single Python application.

Once the application starts, the telemetry generation engine begins providing data to the backend, and the dashboard continuously retrieves and displays new readings.

---

## 🔌 API Documentation

Orbital Sentinel provides REST API endpoints for accessing telemetry, live monitoring, machine learning predictions, and fault-injection functionality.

| Endpoint | Method | Description |
|---|---|---|
| `/health` | GET | Checks server and model status |
| `/api/telemetry` | GET | Retrieves telemetry information |
| `/api/telemetry/random` | GET | Retrieves a random telemetry record |
| `/api/telemetry/count` | GET | Returns dataset record count |
| `/api/anomaly/predict` | POST | Performs anomaly detection |
| `/api/rul/predict` | POST | Predicts Remaining Useful Life |
| `/api/xai/explain` | POST | Generates SHAP explanations |
| `/api/live/next` | GET | Generates and evaluates the next live telemetry record |
| `/api/live/reset` | POST | Resets the live telemetry simulation |
| `/api/demo/fault` | POST | Injects a controlled fault |
| `/api/demo/reset` | POST | Resets the demonstration fault |
| `/api/demo/status` | GET | Returns the current fault demonstration status |
| `/api/forecast` | GET | Returns health and RUL forecast information |

### API Documentation Interface

FastAPI provides interactive API documentation at:

```text
http://localhost:8889/docs
```

---

## 🧠 Machine Learning Methodology

### Isolation Forest – Anomaly Detection

Isolation Forest is used to identify unusual telemetry patterns by isolating observations that differ significantly from normal operating conditions.

The model evaluates incoming telemetry records and identifies potentially abnormal behaviour.

### NASA-Based Normal Operating Envelope

The system uses NASA-based operational profiles to provide additional validation of incoming telemetry.

This helps identify readings that fall outside expected operating conditions and supports the anomaly detection pipeline.

### XGBoost – Remaining Useful Life Prediction

XGBoost regression is used to estimate the remaining operational cycles of satellite components based on degradation-related telemetry features.

The prediction is used to assess component health and support predictive maintenance.

### SHAP – Explainable AI

SHAP values explain the contribution of individual telemetry features to model predictions.

This helps users understand why an observation was flagged as anomalous and which parameters contributed to the detection.

---

## 📡 Live Telemetry and Monitoring Architecture

Orbital Sentinel follows a continuous telemetry processing pipeline:

1. **Telemetry Generation:** The telemetry generator creates new satellite telemetry records.
2. **Live Data Streaming:** The FastAPI backend exposes incoming telemetry through the live monitoring endpoint.
3. **Dashboard Updates:** The frontend periodically requests new telemetry records and updates the dashboard.
4. **Anomaly Detection:** Incoming records are evaluated using Isolation Forest and additional validation checks.
5. **RUL Prediction:** The XGBoost model estimates remaining operational cycles.
6. **Explainable AI:** SHAP generates explanations for detected anomalies.
7. **Visualization:** The dashboard displays updated telemetry, health information, anomaly alerts, and predictive results.

This pipeline enables continuous automated monitoring while the application and its hosting environment remain operational.

---

## 📊 Dataset and Telemetry Parameters

The application uses a fused NASA-based and simulated telemetry dataset, along with configured operational profiles.

The monitored parameters include:

- Voltage
- Current
- Power
- Temperature
- Capacity
- Health
- Temperature Rate of Change
- Voltage Rate of Change
- Cycle Percentage

These parameters are used by the telemetry generation, anomaly detection, and predictive health monitoring components.

The live telemetry generator produces continuously changing readings to simulate ongoing satellite operations.

---

## 🎯 Project Objectives

1. Develop an intelligent satellite health monitoring system.
2. Implement continuous live telemetry generation and streaming.
3. Enable 24/7-style automated satellite health monitoring through an interactive dashboard.
4. Detect abnormal spacecraft telemetry using machine learning.
5. Predict the Remaining Useful Life of satellite components.
6. Provide explainable insights into machine learning predictions.
7. Enable controlled fault injection to demonstrate anomaly detection behaviour.
8. Visualize satellite health information through an integrated monitoring dashboard.
9. Demonstrate the application of AI in predictive spacecraft maintenance.

---

## ⚠️ Important Technical Scope

The current live monitoring functionality uses a software-based telemetry generator that simulates continuous satellite telemetry. It does not currently require a physical connection to an operational satellite or onboard hardware sensors.

The dashboard supports continuous monitoring while the backend application is running. Actual uninterrupted 24/7 availability requires deployment on an appropriately configured, continuously running hosting environment.

The RUL model estimates the remaining operational cycles of satellite components based on degradation-related telemetry parameters such as voltage, temperature, and power.

**Orbital Sentinel does not currently predict orbital collisions or space debris conjunctions.** Such capabilities require additional orbital tracking information, including TLE data and dedicated conjunction analysis systems.

---

## 🔮 Future Enhancements

- Integration with real-time satellite telemetry feeds.
- Direct connectivity with satellite hardware and onboard sensors.
- Advanced time-series forecasting models.
- Automated health alerts and notifications.
- Historical anomaly trend analysis.
- Enhanced satellite component degradation modelling.
- Persistent telemetry storage and historical monitoring.
- Cloud-based deployment for uninterrupted remote monitoring.
- Integration with orbital tracking data for additional space situational awareness capabilities.

---

## 👨‍💻 Author

**Atharv Chatur**

B.Tech – Artificial Intelligence and Machine Learning

Vishwakarma University, Pune

**Project Name:** Orbital Sentinel – Satellite Predictive Health Management

**Project Domain:** Artificial Intelligence | Machine Learning | Predictive Maintenance | Explainable AI

**Developed as part of:** Smart India Hackathon (SIH)

---

## 📜 License

This project is intended for educational, academic, and research purposes. Dataset and third-party library usage remains subject to their respective licenses and terms.

---

⭐ If you find this project interesting, consider giving the repository a star!
