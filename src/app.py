from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
import joblib
import numpy as np
import pandas as pd
import json
import os

app = FastAPI(title="Occupancy Detection API", version="1.0")

# ---- Tìm thư mục static ----
base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # thư mục gốc project
possible_static = [
    os.path.join(base_dir, "static"),           # cùng cấp với src
    os.path.join(base_dir, "src", "static"),    # fallback: trong src
    "static"                                     # relative
]
static_dir = None
for p in possible_static:
    if os.path.exists(p) and os.path.isdir(p):
        static_dir = p
        break

if static_dir:
    print(f"[INFO] Mounting static from {static_dir}")
    app.mount("/static", StaticFiles(directory=static_dir), name="static")
else:
    print("[WARN] No static directory found")

@app.get("/")
async def root():
    index_path = None
    if static_dir:
        index_path = os.path.join(static_dir, "index.html")
    else:
        # fallback: tìm trong các thư mục khả nghi
        for p in possible_static:
            candidate = os.path.join(p, "index.html")
            if os.path.exists(candidate):
                index_path = candidate
                break
    if index_path and os.path.exists(index_path):
        return FileResponse(index_path)
    return {"message": "Giao diện chưa được tạo. Hãy tạo file static/index.html"}

# Load model và các artifacts
model = joblib.load("models/occupancy_baseline.joblib")
scaler = joblib.load("models/scaler.joblib")
with open("models/feature_cols.json", "r") as f:
    feature_cols = json.load(f)

class Telemetry(BaseModel):
    room_id: str
    device_id: str
    timestamp: str
    Temperature: float
    Humidity: float
    Light: float
    CO2: float
    HumidityRatio: float

def make_decision_api(prob, is_anomaly, co2, light):
    if is_anomaly:
        decision = "Nghi ngờ dữ liệu - không điều khiển"
        command_hint = "none"
        safety_note = "Anomaly detected, override auto control"
    elif prob > 0.7:
        decision = "Phòng đang có người, bật điều hòa/bật đèn"
        command_hint = "AC_ON,LIGHT_ON"
        safety_note = "Occupancy high confidence"
    elif prob < 0.3:
        decision = "Phòng trống, giảm năng lượng"
        command_hint = "AC_OFF,LIGHT_OFF"
        safety_note = "Occupancy low confidence"
    else:
        decision = "Cần kiểm tra thêm, giữ nguyên trạng thái"
        command_hint = "NO_ACTION"
        safety_note = "Ambiguous occupancy"
    if co2 > 1000 and 'AC_OFF' in command_hint:
        command_hint = command_hint.replace("AC_OFF", "AC_VENT")
        decision += " (CO2 high, enable ventilation)"
    return decision, command_hint, safety_note

@app.get("/health")
def health():
    return {"model_loaded": True}

@app.get("/model-info")
def model_info():
    with open("outputs/metrics.json", "r") as f:
        metrics = json.load(f)
    return {"feature_cols": feature_cols, "metrics": metrics}

@app.post("/predict")
def predict(telemetry: Telemetry):
    try:
        dt = pd.to_datetime(telemetry.timestamp)
        hour = dt.hour
        dayofweek = dt.dayofweek
        temp_roll3 = telemetry.Temperature
        co2_roll3 = telemetry.CO2
        features = [
            telemetry.Temperature, telemetry.Humidity, telemetry.Light,
            telemetry.CO2, telemetry.HumidityRatio, hour, dayofweek,
            temp_roll3, co2_roll3
        ]
        if len(features) != len(feature_cols):
            features = features[:len(feature_cols)]
        X = np.array(features).reshape(1, -1)
        X_scaled = scaler.transform(X)
        prob = model.predict_proba(X_scaled)[0, 1]
        pred = int(prob >= 0.5)
        anomaly_score = 0.5
        is_anomaly = anomaly_score > 2.0
        decision, cmd, safe = make_decision_api(prob, is_anomaly, telemetry.CO2, telemetry.Light)
        return {
            "model_output": {
                "occupancy_probability": round(prob, 4),
                "predicted_occupancy": pred,
                "anomaly_score": anomaly_score,
                "is_anomaly": is_anomaly
            },
            "decision": {
                "decision": decision,
                "command_hint": cmd,
                "safety_note": safe
            }
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))