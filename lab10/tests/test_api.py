import pytest
from fastapi.testclient import TestClient
from app.main import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as test_client:
        yield test_client


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "healthy"
    assert response.json()["model_loaded"] is True


def test_valid_prediction(client):
    response = client.post(
        "/predict",
        json={"image": [[0.5] * 28 for _ in range(28)]}
    )

    assert response.status_code == 200

    result = response.json()

    assert 0 <= result["prediction"] <= 9
    assert 0 <= result["confidence"] <= 1
    assert len(result["probabilities"]) == 10
    assert abs(sum(result["probabilities"]) - 1) < 1e-5
    assert result["latency_ms"] >= 0


def test_invalid_shape(client):
    response = client.post(
        "/predict",
        json={"image": [[0.5, 0.5]]}
    )
    assert response.status_code == 400


def test_invalid_range(client):
    response = client.post(
        "/predict",
        json={"image": [[2.0] * 28 for _ in range(28)]}
    )
    assert response.status_code == 400


def test_missing_image(client):
    response = client.post("/predict", json={})
    assert response.status_code == 400


def test_invalid_type(client):
    response = client.post(
        "/predict",
        json={"image": "invalid"}
    )
    assert response.status_code == 400
