from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib
import pandas as pd
import yaml
import sys
import os

# 1. تظبيط مسارات دكر (ده هيخلي الكود يشوف الفولدرات صح 100%)
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BASE_DIR) 
sys.path.append(os.path.join(BASE_DIR, "src")) 

try:
    from features import AdvancedChurnFeatureEngineer
except ImportError:
    pass

app = FastAPI(title="Anomify Churn Prediction API")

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

# 2. تحميل الموديل بذكاء واصطياد أي إيرور
model_pipeline = None
startup_error = ""

try:
    config_path = os.path.join(BASE_DIR, "config.yaml")
    with open(config_path, "r") as file:
        config = yaml.safe_load(file)
    
    # هنجيب اسم ملف الموديل أياً كان، وندور عليه جوه فولدر models الأساسي
    model_filename = os.path.basename(config['model']['save_path'])
    model_path = os.path.join(BASE_DIR, "models", model_filename)
    
    model_pipeline = joblib.load(model_path)
    print(f"Model loaded successfully from {model_path}")
except Exception as e:
    startup_error = str(e)
    print(f"CRITICAL ERROR LOADING MODEL: {startup_error}")

# 3. الـ Endpoints
@app.post("/predict")
def predict_churn(customer: CustomerData):
    # لو الموديل زعل ومتحملش، هنفضح الإيرور في البراوزر عشان نحله في ثانية!
    if model_pipeline is None:
        raise HTTPException(status_code=500, detail=f"Model failed to load! Error: {startup_error}")
        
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
    if model_pipeline is None:
        return {"status": "error", "message": f"API running but model NOT loaded. Error: {startup_error}"}
    return {"status": "ok", "message": "Anomify API is up and running!"}