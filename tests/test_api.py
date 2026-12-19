"""These run against the committed model, so they also prove that it loads."""
import pytest
from fastapi.testclient import TestClient

from api.main import House, app

client = TestClient(app)
HOUSE = House.model_config["json_schema_extra"]["example"]


def price(**changes) -> float:
    response = client.post("/predict", json=HOUSE | changes)
    assert response.status_code == 200, response.text
    return response.json()["predicted_price"]


def test_health():
    assert client.get("/health").json()["status"] == "ok"


def test_prediction_has_ordered_interval():
    body = client.post("/predict", json=HOUSE).json()
    assert 0 < body["lower"] < body["predicted_price"] < body["upper"]


def test_model_responds_sensibly_to_inputs():
    assert price(area_sqft=3200) > price()
    assert price(neighborhood_tier="Luxury") > price() > price(neighborhood_tier="Budget")
    assert price(has_pool=True) > price()  # regression: v1 ignored pools


def test_optional_fields_are_imputed():
    house = {k: v for k, v in HOUSE.items() if k not in ("school_rating", "crime_index")}
    assert client.post("/predict", json=house).status_code == 200


@pytest.mark.parametrize("bad", [
    {"area_sqft": -5}, {"bedrooms": 99}, {"condition": "Haunted"}, {"unknown_field": 1},
])
def test_invalid_input_is_rejected(bad):
    assert client.post("/predict", json=HOUSE | bad).status_code == 422
