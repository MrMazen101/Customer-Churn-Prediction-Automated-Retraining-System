import joblib
import pandas as pd
import yaml
import warnings

# عشان نتجاهل التحذيرات بتاعت LightGBM اللي متكلمنا عنها
warnings.filterwarnings('ignore')

def load_config(config_path="config.yaml"):
    with open(config_path, "r") as file:
        return yaml.safe_load(file)

def predict_single_customer(customer_data):
    # 1. Load config and model path
    config = load_config()
    model_path = config['model']['save_path']
    
    # 2. Load the entire pipeline (Feature Engineering + Preprocessing + Model)
    model_pipeline = joblib.load(model_path)
    
    # 3. Convert the incoming dictionary to a Pandas DataFrame
    df = pd.DataFrame([customer_data])
    
    # 4. Predict the probability of Churn
    churn_prob = model_pipeline.predict_proba(df)[0, 1]
    
    # 5. Business Logic: Determine the Risk Segment (زي ما كنت كاتب في الـ Notebook)
    if churn_prob < 0.3:
        segment = "Low Risk 🟢"
    elif churn_prob < 0.6:
        segment = "Medium Risk 🟡"
    elif churn_prob < 0.8:
        segment = "High Risk 🟠"
    else:
        segment = "Very High Risk 🔴"
        
    return churn_prob, segment

if __name__ == "__main__":
    # ده تخيل لشكل الداتا اللي هتيجي من البنك لعميل جديد (JSON/Dictionary)
    new_customer = {
        'CreditScore': 600,
        'Geography': 'France',
        'Gender': 'Female',
        'Age': 40,
        'Tenure': 3,
        'Balance': 60000.0,
        'NumOfProducts': 2,
        'HasCrCard': 1,
        'IsActiveMember': 0,
        'EstimatedSalary': 50000.0
    }
    
    print("🔍 Testing Inference for New Customer...")
    prob, segment = predict_single_customer(new_customer)
    
    print("-" * 40)
    print(f"👤 Customer Data: {new_customer['Age']} years old, from {new_customer['Geography']}")
    print(f"📉 Churn Probability: {prob:.2%}")
    print(f"🎯 Risk Segment: {segment}")
    print("-" * 40)