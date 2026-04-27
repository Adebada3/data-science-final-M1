from fastapi import FastAPI, HTTPException
from api.schemas import SensorData, PredictionResponse
import joblib
import pandas as pd
import os

app = FastAPI(
    title="🏭 Predictive Maintenance API",
    description="Prédiction de panne dans les 24h à partir de capteurs industriels",
    version="1.0.0"
)

MODEL_PATH = "models/best_model.pkl"
model = None

@app.on_event("startup")
def load_model():
    global model
    if os.path.exists(MODEL_PATH):
        model = joblib.load(MODEL_PATH)
        print("✅ Modèle chargé avec succès")
    else:
        print("⚠️ Modèle non trouvé — lance main_train.py d'abord")

@app.get("/health")
def health_check():
    return {
        "status": "ok",
        "model_loaded": model is not None,
        "model_path": MODEL_PATH
    }

@app.get("/model-info")
def model_info():
    return {
        "model_type": "XGBoost",
        "task": "binary_classification",
        "target": "failure_within_24h",
        "features": [
            "vibration_rms", "temperature_motor", "current_phase_avg",
            "pressure_level", "rpm", "hours_since_maintenance",
            "ambient_temp", "machine_type", "operating_mode"
        ]
    }

@app.post("/predict", response_model=PredictionResponse)
def predict(data: SensorData):
    if model is None:
        raise HTTPException(status_code=503, detail="Modèle non chargé")
    try:
        df = pd.DataFrame([data.model_dump()])
        proba = float(model.predict_proba(df)[0, 1])
        prediction = int(proba >= 0.5)

        if proba >= 0.7:
            risk = "ÉLEVÉ 🔴"
        elif proba >= 0.4:
            risk = "MOYEN 🟡"
        else:
            risk = "FAIBLE 🟢"

        return PredictionResponse(
            failure_within_24h=prediction,
            probability=round(proba, 4),
            risk_level=risk,
            model_used="XGBoost (best model)"
        )
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))