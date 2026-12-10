# Orbital Sentinel — Satellite Predictive Health Management

A self-contained website (one Python process serves both the dashboard and
its API) for the SIH problem statement: anomaly detection, RUL forecasting,
and explainable AI for spacecraft telemetry. Built directly on top of the
team's actual work — Atharva's Isolation Forest, Shubham's XGBoost RUL
model, Tanishka's SHAP explainability, and Sayali's fused NASA + simulated
dataset.

No external accounts, no Colab dependency, no build step. Runs the same way
on a laptop, a college lab machine, or a free-tier cloud host.

## What it does

- **Live monitoring** — replays `data/final_dataset_for_SIH.csv` as a
  simulated telemetry stream (in deployment, swap this for a real feed).
- **Anomaly detection** — every record is scored by the real Isolation
  Forest model.
- **Remaining Useful Life** — every record is scored by the real XGBoost
  RUL model, shown in cycles (its native, trained unit).
- **Explainable AI** — whenever a record is flagged, live SHAP values show
  which telemetry features drove that decision, in plain language.

### An intentional scope note

The RUL model estimates cycles until the unit's health crosses a critical
threshold, based on degradation in voltage/temperature/power. It does
**not** predict orbital collisions — that requires separate debris/
conjunction-tracking data (TLEs, radar tracking) that isn't part of this
dataset or this problem statement. The dashboard says this explicitly so
it never overstates what the model can honestly support.

## Run it locally

```bash
pip install -r requirements.txt
python app.py
```

Open **http://localhost:8889** — that single URL is the whole dashboard.

(Change the port with `PORT=8080 python app.py` if 8889 is taken.)

## Run it in Google Colab

```python
!pip install -r requirements.txt --break-system-packages -q

import subprocess, time
server = subprocess.Popen(["python3", "app.py"], stdout=open("server.log","w"), stderr=subprocess.STDOUT)
time.sleep(6)
print(open("server.log").read())
```

Then either:
- use Colab's **port forwarding** (click the "Ports" icon in the left
  sidebar once the server is running), or
- use `ngrok`/`localtunnel` to get a public URL to open in a normal browser.

(Running it as a background process like this is what fixes the earlier
issue where the server blocked the notebook — see the note below.)

## Deploy it somewhere permanent (free tiers)

Any host that runs a Python web process works, since this is a plain
FastAPI app reading `$PORT` from the environment:

- **Render** — New → Web Service → connect this folder →
  Build: `pip install -r requirements.txt` →
  Start: `python app.py`
- **Railway** — same idea, auto-detects `requirements.txt`.
- **PythonAnywhere** — good free tier for always-on small demos.

## Project structure

```
SIH_webapp/
├── app.py                  # FastAPI app: API + serves the dashboard itself
├── requirements.txt
├── models/                 # your 4 trained .pkl files, untouched
├── data/final_dataset_for_SIH.csv
├── services/
│   ├── anomaly.py          # Isolation Forest inference
│   ├── rul.py              # XGBoost RUL inference
│   └── xai.py              # live SHAP explanations
└── static/                 # the dashboard (plain HTML/CSS/JS, no build step)
    ├── index.html
    ├── app.js
    └── vendor/chart.umd.js # Chart.js bundled locally — works fully offline
```

## API reference (if you want to use it outside the dashboard)

| Endpoint | Method | Purpose |
|---|---|---|
| `/health` | GET | Server + model status |
| `/api/telemetry?index=N` | GET | Fetch one raw record |
| `/api/telemetry/random` | GET | Fetch a random record |
| `/api/anomaly/predict` | POST | Run anomaly detection on a telemetry payload |
| `/api/rul/predict` | POST | Run RUL prediction on a telemetry payload |
| `/api/xai/explain` | POST | Get SHAP explanation for a telemetry payload |
| `/api/live/next` | GET | Advance the live simulation by one record (used by the dashboard) |

All POST endpoints expect this JSON body:

```json
{
  "voltage": 3.5, "current": 5.6, "power": 134.4, "temperature": 44.9,
  "capacity": 1.7, "health": 91.0, "temp_rate_of_change": 0.5,
  "voltage_rate_of_change": -0.06, "cycle_percentage": 2.0
}
```

## Why the server used to "hang" in Colab

Running `!python main.py` in a notebook cell blocks that cell forever,
since the notebook's single kernel can't run another cell until the
current one returns. Launching it with `subprocess.Popen(...)` (as shown
above) returns control immediately, so you can keep using the notebook
while the server runs underneath.
