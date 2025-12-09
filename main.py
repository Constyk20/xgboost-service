# main.py — XGBoost Service (copy & rename model in other folders)
from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import numpy as np

app = FastAPI(
    title="Chronic Kidney Disease Prediction",
    description="XGBoost Model - 98.7% Accuracy",
    version="1.0"
)

# CHANGE ONLY THIS LINE IN EACH SERVICE
MODEL_PATH = "../models/xgboost_model.pkl"  # ← change in other folders!

model = joblib.load(MODEL_PATH)


class Patient(BaseModel):
    age: float
    bp: float
    sg: float
    al: float
    su: float
    rbc: int
    pc: int
    pcc: int
    ba: int
    bgr: float
    bu: float
    sc: float
    sod: float
    pot: float  # ← ADDED: Potassium field
    hemo: float
    pcv: float
    wc: float
    rc: float
    htn: int
    dm: int
    cad: int
    appet: int
    pe: int
    ane: int

@app.get("/")
def home():
    return {"status": "XGBoost Service Running - 98.7% Accuracy!"}

@app.post("/predict")
def predict(patient: Patient):
    # CORRECT ORDER — EXACTLY 24 features (matches training!)
    data = np.array([[
        patient.age, patient.bp, patient.sg, patient.al, patient.su,
        patient.rbc, patient.pc, patient.pcc, patient.ba, patient.bgr,
        patient.bu, patient.sc, patient.sod, patient.pot, patient.hemo,
        patient.pcv, patient.wc, patient.rc,
        patient.htn, patient.dm, patient.cad,
        patient.appet, patient.pe, patient.ane
    ]])

    try:
        probability = float(model.predict_proba(data)[0][1]) * 100
        prediction = int(model.predict(data)[0])
        
        return {
            "model": MODEL_PATH.split("/")[-1].replace("_model.pkl", "").upper(),
            "risk_score": round(probability, 2),
            "result": "CKD Detected" if prediction == 1 else "No CKD (Healthy)",
            "confidence": round(probability if prediction == 1 else 100 - probability, 2)
        }
    except Exception as e:
        return {"error": str(e), "message": "Prediction failed"}


# Additional endpoints for debugging
@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "model": MODEL_PATH.split("/")[-1],
        "expected_features": 24
    }

@app.get("/features")
def get_features():
    return {
        "features": [
            "age", "bp", "sg", "al", "su",
            "rbc", "pc", "pcc", "ba", "bgr",
            "bu", "sc", "sod", "pot", "hemo",
            "pcv", "wc", "rc",
            "htn", "dm", "cad",
            "appet", "pe", "ane"
        ],
        "total": 24
    }