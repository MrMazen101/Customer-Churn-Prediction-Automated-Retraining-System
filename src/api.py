from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib
import pandas as pd
import yaml
import sys
import os

# الحل للمشكلة الأولى: التأكد إن فولدر src مقروء عشان نقدر نعمل import
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from features import AdvancedChurnFeatureEngineer

# 1. إعدادات الـ API
app = FastAPI(
    title="Anomify Churn Prediction API",
    description="API for predicting customer churn in real-time.",
    version="1.0.0"
)

# 2. تعريف شكل الداتا
class CustomerData(BaseModel):
    CreditScore: int
    Geography: str
    Gender: str
    Age: int
    Tenure: int
    Balance: float
    NumOfProducts: int
    HasCrCard: int
    IsActiveMember: int
    EstimatedSalary: float

# 3. تحميل الموديل
def load_config(config_path="config.yaml"):
    with open(config_path, "r") as file:
        return yaml.safe_load(file)

config = load_config()
model_path = config['model']['save_path']

try:
    model_pipeline = joblib.load(model_path)
    print(f"Model loaded successfully from {model_path}")
except Exception as e:
    # الحل للمشكلة التانية: شيلنا الإيموجي
    print(f"Error loading model: {e}")

# 4. الـ Endpoint الأساسية
@app.post("/predict")
def predict_churn(customer: CustomerData):
    try:
        customer_dict = customer.dict()
        df = pd.DataFrame([customer_dict])
        
        churn_prob = float(model_pipeline.predict_proba(df)[0, 1])
        
        if churn_prob < 0.3:
            segment = "Low Risk"
        elif churn_prob < 0.6:
            segment = "Medium Risk"
        elif churn_prob < 0.8:
            segment = "High Risk"
        else:
            segment = "Very High Risk"
            
        return {
            "churn_probability": round(churn_prob, 4),
            "risk_segment": segment,
            "message": "Prediction successful"
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/")
def health_check():
    return {"status": "ok", "message": "Anomify API is up and running!"}