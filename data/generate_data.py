"""
Generates the synthetic house price dataset used by this project.

The price formula mixes additive effects with neighborhood and condition
multipliers, then adds 8% market noise. Missing values and outliers are injected
on purpose so that imputation and robust evaluation have real work to do.

Run from the repository root:  python data/generate_data.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

RANDOM_STATE = 42
N_ROWS = 6000


def generate(n_rows: int = N_ROWS, random_state: int = RANDOM_STATE) -> pd.DataFrame:
    rng = np.random.default_rng(random_state)

    lot_size = rng.gamma(shape=6.0, scale=900, size=n_rows) + 1500
    area_sqft = lot_size * rng.uniform(0.25, 0.55, n_rows) + rng.normal(0, 150, n_rows)
    area_sqft = np.clip(area_sqft, 400, None)

    bedrooms = np.clip(np.round(area_sqft / 550 + rng.normal(0, 0.6, n_rows)), 1, 8).astype(int)
    bathrooms = np.clip(np.round(bedrooms * 0.75 + rng.normal(0, 0.5, n_rows)), 1, 6).astype(int)
    stories = rng.choice([1, 1, 2, 2, 2, 3], size=n_rows)
    garage_spaces = rng.choice([0, 1, 1, 2, 2, 3], size=n_rows)
    age_years = np.clip(rng.exponential(scale=18, size=n_rows), 0, 120)
    distance_to_city_km = np.clip(rng.exponential(scale=9, size=n_rows), 0.2, 90)
    school_rating = np.clip(rng.normal(6.5, 1.8, n_rows), 1, 10)
    crime_index = np.clip(rng.normal(45, 20, n_rows) + distance_to_city_km * -0.3, 1, 100)
    has_pool = rng.choice([0, 1], size=n_rows, p=[0.82, 0.18])

    neighborhood_tier = rng.choice(
        ["Budget", "Standard", "Premium", "Luxury"],
        size=n_rows,
        p=[0.30, 0.40, 0.22, 0.08],
    )
    tier_multiplier = pd.Series(neighborhood_tier).map(
        {"Budget": 0.75, "Standard": 1.0, "Premium": 1.35, "Luxury": 1.9}
    ).to_numpy()

    condition = rng.choice(["Poor", "Fair", "Good", "Excellent"], size=n_rows, p=[0.08, 0.27, 0.45, 0.20])
    condition_multiplier = pd.Series(condition).map(
        {"Poor": 0.82, "Fair": 0.93, "Good": 1.0, "Excellent": 1.12}
    ).to_numpy()

    base_price = (
        area_sqft * 145
        + bedrooms * 4200
        + bathrooms * 6800
        + stories * 3000
        + garage_spaces * 5200
        + school_rating * 7000
        + has_pool * 18000
        + lot_size * 8
        - age_years * 900
        - distance_to_city_km * 1800
        - crime_index * 650
    )
    price = base_price * tier_multiplier * condition_multiplier
    price *= rng.normal(1.0, 0.08, n_rows)  # market noise
    price = np.clip(price, 25000, None)

    df = pd.DataFrame({
        "area_sqft": area_sqft.round(0),
        "lot_size_sqft": lot_size.round(0),
        "bedrooms": bedrooms,
        "bathrooms": bathrooms,
        "stories": stories,
        "garage_spaces": garage_spaces,
        "age_years": age_years.round(1),
        "distance_to_city_km": distance_to_city_km.round(2),
        "school_rating": school_rating.round(1),
        "crime_index": crime_index.round(1),
        "has_pool": has_pool,
        "neighborhood_tier": neighborhood_tier,
        "condition": condition,
        "price": price.round(0),
    })

    for col, frac in [("school_rating", 0.03), ("crime_index", 0.02), ("area_sqft", 0.01)]:
        mask = rng.random(n_rows) < frac
        df.loc[mask, col] = np.nan

    outlier_idx = rng.choice(n_rows, size=max(20, n_rows // 150), replace=False)
    half = len(outlier_idx) // 2
    df.loc[outlier_idx[:half], "price"] *= rng.uniform(3.5, 6.0, half)
    df.loc[outlier_idx[half:], "area_sqft"] *= rng.uniform(0.05, 0.15, len(outlier_idx) - half)

    return df.sample(frac=1.0, random_state=random_state).reset_index(drop=True)


if __name__ == "__main__":
    df = generate()
    out_path = Path(__file__).resolve().parent / "house_prices.csv"
    df.to_csv(out_path, index=False, lineterminator="\n")
    print(f"Wrote {len(df)} rows to {out_path}")
