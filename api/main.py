"""
REST API for price predictions.

Run from the repository root:  uvicorn api.main:app --reload   (docs at /docs)
"""
from functools import lru_cache
from typing import Literal

from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict, Field

from src.config import BOUNDS
from src.predict import PricePredictor

app = FastAPI(title="House Price API", version="2.0.0")


@lru_cache
def get_predictor() -> PricePredictor:
    return PricePredictor()


def bounded(name: str, **kwargs):
    low, high = BOUNDS[name]
    return Field(ge=low, le=high, **kwargs)


class House(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={"example": {
            "area_sqft": 2200, "lot_size_sqft": 6500, "bedrooms": 4, "bathrooms": 3,
            "stories": 2, "garage_spaces": 2, "age_years": 15, "distance_to_city_km": 8,
            "school_rating": 7, "crime_index": 40, "has_pool": False,
            "neighborhood_tier": "Standard", "condition": "Good",
        }},
    )

    area_sqft: float = bounded("area_sqft")
    lot_size_sqft: float = bounded("lot_size_sqft")
    bedrooms: int = bounded("bedrooms")
    bathrooms: int = bounded("bathrooms")
    stories: int = bounded("stories")
    garage_spaces: int = bounded("garage_spaces")
    age_years: float = bounded("age_years")
    distance_to_city_km: float = bounded("distance_to_city_km")
    # Optional: the pipeline imputes these when they are unknown.
    school_rating: float | None = bounded("school_rating", default=None)
    crime_index: float | None = bounded("crime_index", default=None)
    has_pool: bool = False
    neighborhood_tier: Literal["Budget", "Standard", "Premium", "Luxury"]
    condition: Literal["Poor", "Fair", "Good", "Excellent"]


class Prediction(BaseModel):
    predicted_price: float
    lower: float
    upper: float
    interval_coverage: float


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model": get_predictor().metrics["selected_model"]}


@app.get("/model-info")
def model_info() -> dict:
    return get_predictor().metrics


@app.post("/predict")
def predict(house: House) -> Prediction:
    predictor = get_predictor()
    row = house.model_dump() | {"has_pool": int(house.has_pool)}
    # None would give an object column; NaN is what the imputer expects.
    row = {k: float("nan") if v is None else v for k, v in row.items()}
    result = predictor.predict([row]).iloc[0].round(2).to_dict()
    return Prediction(**result, interval_coverage=predictor.metrics["interval"]["target_coverage"])
