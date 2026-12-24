"""Score one example customer from the command line."""
import joblib
import pandas as pd

from common import load_config, resolve, risk_segment


def predict_single_customer(customer):
    model = joblib.load(resolve(load_config()["model"]["save_path"]))
    probability = float(model.predict_proba(pd.DataFrame([customer]))[0, 1])
    return probability, risk_segment(probability)


if __name__ == "__main__":
    example = {
        "CreditScore": 600, "Geography": "France", "Gender": "Female", "Age": 40,
        "Tenure": 3, "Balance": 60000.0, "NumOfProducts": 2, "HasCrCard": 1,
        "IsActiveMember": 0, "EstimatedSalary": 50000.0,
    }
    probability, segment = predict_single_customer(example)
    print(f"Churn probability: {probability:.2%} ({segment})")
