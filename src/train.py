"""
Train, select and evaluate the price model, then export serving artifacts.

  1. Split off a held-out test set before anything is fitted.
  2. Tune every candidate with k-fold CV on the training split only.
  3. Pick the winner by CV MAE. (A few labels are corrupted by 3.5-6x; RMSE
     would let those few rows decide the model.)
  4. Calibrate a prediction interval from out-of-fold training residuals.
  5. Evaluate the chosen model on the test set.

Run from the repository root:  python -m src.train
"""
from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import (
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GridSearchCV, KFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline

from src.config import CV_FOLDS, DATA_PATH, INTERVAL_COVERAGE, MODEL_DIR, RANDOM_STATE, TEST_SIZE
from src.preprocessing import ALL_FEATURES, TARGET, build_preprocessor

CANDIDATES = {
    "baseline_median": (DummyRegressor(strategy="median"), {}),
    "ridge": (Ridge(), {"alpha": [0.1, 1.0, 10.0, 50.0]}),
    "random_forest": (
        RandomForestRegressor(n_estimators=300, random_state=RANDOM_STATE),
        {"min_samples_leaf": [1, 3], "max_features": [0.5, 1.0]},
    ),
    "gradient_boosting": (
        GradientBoostingRegressor(subsample=0.8, random_state=RANDOM_STATE),
        {"n_estimators": [300, 600], "learning_rate": [0.03, 0.06], "max_depth": [3, 4]},
    ),
    "hist_gradient_boosting": (
        HistGradientBoostingRegressor(random_state=RANDOM_STATE),
        {"max_iter": [200, 400], "learning_rate": [0.03, 0.06], "max_leaf_nodes": [7, 15]},
    ),
}


def build_pipeline(estimator) -> Pipeline:
    """Prices are multiplicative (tier x condition x size), so fit log(price)."""
    return Pipeline([
        ("preprocess", build_preprocessor()),
        ("model", TransformedTargetRegressor(estimator, func=np.log, inverse_func=np.exp)),
    ])


def evaluate(y_true, y_pred) -> dict[str, float]:
    ape = np.abs(np.asarray(y_true) - y_pred) / np.asarray(y_true)
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(root_mean_squared_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
        "mape": float(ape.mean()),
        "median_ape": float(np.median(ape)),
    }


def calibrate_interval(pipeline, X, y, cv, coverage: float, n_jobs=None) -> float:
    """
    Conformal-style half-width in log space, from out-of-fold residuals.

    The interval is [pred / exp(q), pred * exp(q)].
    """
    oof = cross_val_predict(pipeline, X, y, cv=cv, n_jobs=n_jobs)
    residuals = np.abs(np.log(y) - np.log(oof))
    level = min(1.0, np.ceil((len(y) + 1) * coverage) / len(y))
    return float(np.quantile(residuals, level, method="higher"))


def train(df: pd.DataFrame, model_dir: Path, candidates=None, cv_folds=CV_FOLDS, n_jobs=None):
    candidates = CANDIDATES if candidates is None else candidates
    model_dir.mkdir(parents=True, exist_ok=True)

    X, y = df[ALL_FEATURES], df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )
    cv = KFold(n_splits=cv_folds, shuffle=True, random_state=RANDOM_STATE)

    searches, cv_results = {}, {}
    for name, (estimator, grid) in candidates.items():
        search = GridSearchCV(
            build_pipeline(estimator),
            {f"model__regressor__{key}": values for key, values in grid.items()},
            scoring={"mae": "neg_mean_absolute_error", "rmse": "neg_root_mean_squared_error"},
            refit="mae",
            cv=cv,
            n_jobs=n_jobs,
        ).fit(X_train, y_train)
        i = search.best_index_
        searches[name] = search
        cv_results[name] = {
            "cv_mae": float(-search.cv_results_["mean_test_mae"][i]),
            "cv_mae_std": float(search.cv_results_["std_test_mae"][i]),
            "cv_rmse": float(-search.cv_results_["mean_test_rmse"][i]),
            "best_params": {k.split("__")[-1]: v for k, v in search.best_params_.items()},
        }
        print(f"[{name}] CV MAE {cv_results[name]['cv_mae']:,.0f}  {cv_results[name]['best_params']}")

    best_name = min(cv_results, key=lambda n: cv_results[n]["cv_mae"])
    best = searches[best_name].best_estimator_
    half_width = calibrate_interval(best, X_train, y_train, cv, INTERVAL_COVERAGE, n_jobs)

    y_pred = best.predict(X_test)
    lower, upper = y_pred / np.exp(half_width), y_pred * np.exp(half_width)
    metrics = {
        "selected_model": best_name,
        "test_metrics": evaluate(y_test, y_pred),
        "interval": {
            "target_coverage": INTERVAL_COVERAGE,
            "log_half_width": half_width,
            "test_coverage": float(((y_test >= lower) & (y_test <= upper)).mean()),
        },
        "candidate_cv_results": cv_results,
        "n_train": len(X_train),
        "n_test": len(X_test),
        "cv_folds": cv_folds,
        "sklearn_version": sklearn.__version__,
        "trained_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }

    # How much worse the MAE gets when one raw input column is shuffled.
    importance = permutation_importance(
        best, X_test, y_test, scoring="neg_mean_absolute_error",
        n_repeats=10, random_state=RANDOM_STATE, n_jobs=n_jobs,
    )
    pd.DataFrame({
        "feature": ALL_FEATURES,
        "mae_increase": importance.importances_mean,
        "std": importance.importances_std,
    }).sort_values("mae_increase", ascending=False).to_csv(
        model_dir / "feature_importance.csv", index=False
    )
    X_test.assign(
        actual_price=y_test, predicted_price=y_pred, lower=lower, upper=upper
    ).round(2).to_csv(model_dir / "test_predictions.csv", index=False)
    joblib.dump(best, model_dir / "house_price_pipeline.joblib", compress=3)
    (model_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    return best, metrics


def main():
    parser = argparse.ArgumentParser(description="Train and evaluate the house price model.")
    parser.add_argument("--data", type=Path, default=DATA_PATH)
    parser.add_argument("--model-dir", type=Path, default=MODEL_DIR)
    parser.add_argument("--n-jobs", type=int, default=-2, help="-2 = all cores but one")
    args = parser.parse_args()

    _, metrics = train(pd.read_csv(args.data), args.model_dir, n_jobs=args.n_jobs)
    print(f"\nSelected: {metrics['selected_model']}")
    print(json.dumps({**metrics["test_metrics"], **metrics["interval"]}, indent=2))


if __name__ == "__main__":
    main()
