"""API contract tests. Need models/risk_model.joblib (committed; regenerate with scripts.train_model)."""
import pytest
from fastapi.testclient import TestClient

from src.api.main import DISCLAIMER, app

HIGH = {"age": 63, "sex": "male", "chest_pain_type": "asymptomatic", "resting_bp": 150, "cholesterol": 280,
        "fasting_blood_sugar_gt_120": True, "resting_ecg": "lv_hypertrophy", "max_heart_rate": 115,
        "exercise_angina": True, "st_depression": 3.0, "st_slope": "flat"}
LOW = {"age": 38, "sex": "female", "chest_pain_type": "non_anginal_pain", "resting_bp": 118, "cholesterol": 190,
       "fasting_blood_sugar_gt_120": False, "resting_ecg": "normal", "max_heart_rate": 178,
       "exercise_angina": False, "st_depression": 0.0, "st_slope": "upsloping"}


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok" and r.json()["model_loaded"] is True


def test_predict_valid_returns_probability_and_disclaimer(client):
    r = client.post("/predict", json=HIGH)
    assert r.status_code == 200
    body = r.json()
    assert 0.0 <= body["risk_probability"] <= 1.0
    assert body["risk_band"] in {"low", "moderate", "high"}
    assert body["disclaimer"] == DISCLAIMER and "NOT FOR CLINICAL USE" in body["disclaimer"]


def test_risk_ordering_is_clinically_sensible(client):
    hi = client.post("/predict", json=HIGH).json()["risk_probability"]
    lo = client.post("/predict", json=LOW).json()["risk_probability"]
    assert hi > 0.6 > 0.3 > lo


@pytest.mark.parametrize("field,value", [("age", 7), ("age", 140), ("resting_bp", 20), ("cholesterol", 5.2),
                                         ("max_heart_rate", 400), ("st_depression", 12)])
def test_out_of_range_values_rejected(client, field, value):
    r = client.post("/predict", json={**HIGH, field: value})
    assert r.status_code == 422
    assert r.json()["errors"][0]["field"] == field
    assert "disclaimer" in r.json()


def test_unknown_category_rejected(client):
    r = client.post("/predict", json={**HIGH, "chest_pain_type": "crushing"})
    assert r.status_code == 422


def test_missing_required_field_rejected(client):
    bad = {k: v for k, v in HIGH.items() if k != "age"}
    assert client.post("/predict", json=bad).status_code == 422


def test_extra_field_rejected(client):
    assert client.post("/predict", json={**HIGH, "ethnicity": "x"}).status_code == 422


def test_missing_cholesterol_is_imputed_with_warning(client):
    r = client.post("/predict", json={**HIGH, "cholesterol": None})
    assert r.status_code == 200
    assert any("cholesterol missing" in w for w in r.json()["warnings"])


def test_female_patient_gets_subgroup_warning(client):
    r = client.post("/predict", json=LOW)
    assert any("women" in w for w in r.json()["warnings"])


def test_model_info(client):
    r = client.get("/model-info")
    assert r.status_code == 200
    assert r.json()["external_validation_auc"] < r.json()["internal_cv_auc"]["mean"]
