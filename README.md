# Bank Customer Churn: Prediction API and Retraining

![tests](https://github.com/MrMazen101/Customer-Churn-Prediction-Automated-Retraining-System/actions/workflows/tests.yml/badge.svg)

Predicts how likely a bank customer is to leave. It includes a FastAPI service, a Streamlit dashboard,
MLflow tracking, and a retraining script that replaces the model only when the new one scores better.

![Dashboard showing a customer with an 82% risk of leaving](docs/dashboard.png)

```mermaid
graph LR
    A[Bank_Churn.csv] --> B[train.py]
    B --> C{Better test ROC AUC<br>than current model?}
    C -- yes --> D[Replace saved model]
    C -- no --> E[Keep current model]
    B --> F[MLflow]
    D --> G[FastAPI /predict]
    G --> H[Streamlit dashboard]
```

## Run it

With Docker:

```bash
docker compose up --build
```

Without Docker (Python 3.12):

```bash
pip install -r requirements.txt
uvicorn src.api:app
streamlit run dashboard.py   # in a second terminal
```

- API docs: http://localhost:8000/docs
- Dashboard: http://localhost:8501

To use an API on another host, set `CHURN_API_URL`.

## Example

```bash
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d '{
  "CreditScore": 600, "Geography": "France", "Gender": "Female", "Age": 40, "Tenure": 3,
  "Balance": 60000, "NumOfProducts": 2, "HasCrCard": 1, "IsActiveMember": 0, "EstimatedSalary": 50000}'
```

```json
{"churn_probability": 0.0958, "risk_segment": "Low Risk"}
```

## Model

A soft-voting ensemble of seven models (XGBoost, LightGBM, CatBoost, Random Forest, Extra Trees,
AdaBoost and Logistic Regression) with engineered ratio features and sigmoid calibration.

ROC AUC on the held-out 20%: **0.867**.

## Retraining

```bash
python src/train.py
```

The script trains a new model, scores it and the current model on the same held-out 20%, logs the run
to MLflow, and saves the new model only if it wins. For regular retraining, run it from cron or
Windows Task Scheduler after updating `data/raw/Bank_Churn.csv`. Restart the API to load a new model.

If the data changes, the current model may have trained on rows that are now in the test set, which
favours it. Use a fixed holdout set for a strict comparison.

## Tests

```bash
pip install pytest httpx
pytest
```

GitHub Actions runs the tests on every push.
