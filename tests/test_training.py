import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import Ridge

from data.generate_data import generate
from src.predict import PricePredictor
from src.train import train


def test_generator_is_deterministic():
    pd.testing.assert_frame_equal(generate(200), generate(200))


def test_training_beats_baseline_and_roundtrips(tmp_path):
    df = generate(800)
    candidates = {
        "baseline_median": (DummyRegressor(strategy="median"), {}),
        "ridge": (Ridge(), {"alpha": [1.0]}),
    }
    model, metrics = train(df, tmp_path, candidates, cv_folds=3)
    cv = metrics["candidate_cv_results"]
    assert metrics["selected_model"] == "ridge"
    assert cv["ridge"]["cv_mae"] < 0.6 * cv["baseline_median"]["cv_mae"]

    houses = df.head(5)
    reloaded = PricePredictor(tmp_path).predict(houses)
    np.testing.assert_allclose(reloaded["predicted_price"], model.predict(houses))
    assert (reloaded["lower"] < reloaded["predicted_price"]).all()
    assert (reloaded["predicted_price"] < reloaded["upper"]).all()
