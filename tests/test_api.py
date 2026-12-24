import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from api import app  # noqa: E402
from common import risk_segment  # noqa: E402
from train import should_promote  # noqa: E402

client = TestClient(app)
CUSTOMER = {
    "CreditScore": 600, "Geography": "France", "Gender": "Female", "Age": 40,
    "Tenure": 3, "Balance": 60000.0, "NumOfProducts": 2, "HasCrCard": 1,
    "IsActiveMember": 1, "EstimatedSalary": 50000.0,
}


def test_health_reports_loaded_model():
    assert client.get("/").json() == {"status": "ok"}


def test_predict_returns_probability_and_segment():
    response = client.post("/predict", json=CUSTOMER)
    assert response.status_code == 200
    body = response.json()
    assert 0 <= body["churn_probability"] <= 1
    assert body["risk_segment"] == risk_segment(body["churn_probability"])


def test_older_inactive_customer_scores_higher():
    risky = {**CUSTOMER, "Age": 58, "IsActiveMember": 0, "NumOfProducts": 1}
    low = client.post("/predict", json=CUSTOMER).json()["churn_probability"]
    high = client.post("/predict", json=risky).json()["churn_probability"]
    assert high > low


@pytest.mark.parametrize("change", [{"Age": 5}, {"Geography": "Mars"}, {"HasCrCard": 3}])
def test_invalid_input_is_rejected(change):
    assert client.post("/predict", json={**CUSTOMER, **change}).status_code == 422


def test_promotion_rule():
    assert should_promote(0.86, None)
    assert should_promote(0.87, 0.86)
    assert not should_promote(0.86, 0.86)
    assert not should_promote(0.865, 0.86, min_gain=0.01)
