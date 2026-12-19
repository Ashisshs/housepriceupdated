"""Project paths and constants, resolved relative to the repository root."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "house_prices.csv"
MODEL_DIR = ROOT / "models"

RANDOM_STATE = 42
TEST_SIZE = 0.2
CV_FOLDS = 5
INTERVAL_COVERAGE = 0.90

TIERS = ["Budget", "Standard", "Premium", "Luxury"]
CONDITIONS = ["Poor", "Fair", "Good", "Excellent"]

# Accepted input ranges, shared by the API schema and the dashboard form.
BOUNDS = {
    "area_sqft": (400, 12000),
    "lot_size_sqft": (1500, 22000),
    "bedrooms": (1, 8),
    "bathrooms": (1, 6),
    "stories": (1, 3),
    "garage_spaces": (0, 3),
    "age_years": (0.0, 120.0),
    "distance_to_city_km": (0.2, 75.0),
    "school_rating": (1.0, 10.0),
    "crime_index": (1.0, 100.0),
}
