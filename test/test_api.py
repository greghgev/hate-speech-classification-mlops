import pytest
from fastapi.testclient import TestClient

from app.main import app

VALID_INPUT = {
    "A": 2, "C": 30, "E": 2,
    "Valor_3": -0.771127, "Valor_4": 0.815665, "Valor_8": -2.97679,
    "Valor_9": 3.148722, "Valor_10": -0.18356,
}


@pytest.fixture(scope="module")
def client():
    # "with" runs the lifespan, so the model is loaded once for all tests
    with TestClient(app) as c:
        yield c


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_predict_valid_input(client):
    response = client.post("/predict", json=VALID_INPUT)
    assert response.status_code == 200
    body = response.json()
    assert 0.0 <= body["probability_hate"] <= 1.0
    assert body["is_hate"] == (body["probability_hate"] >= 0.5)


def test_predict_invalid_emotion_returns_422(client):
    response = client.post("/predict", json={**VALID_INPUT, "E": 9})
    assert response.status_code == 422