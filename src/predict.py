"""Inference layer used by both the API and the dashboard."""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.config import MODEL_DIR
from src.preprocessing import ALL_FEATURES


class PricePredictor:
    def __init__(self, model_dir: Path = MODEL_DIR):
        self.pipeline = joblib.load(model_dir / "house_price_pipeline.joblib")
        self.metrics = json.loads((model_dir / "metrics.json").read_text())

    def predict(self, houses: list[dict] | pd.DataFrame) -> pd.DataFrame:
        """Return predicted_price with its lower/upper interval, one row per house."""
        X = pd.DataFrame(houses)[ALL_FEATURES]
        price = self.pipeline.predict(X)
        factor = np.exp(self.metrics["interval"]["log_half_width"])
        return pd.DataFrame(
            {"predicted_price": price, "lower": price / factor, "upper": price * factor},
            index=X.index,
        )
