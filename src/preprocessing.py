"""
Feature engineering and preprocessing, shared by training and serving.

Everything here is fitted inside one sklearn Pipeline and serialized with the
model, so the API and the dashboard can never apply different transforms from
the ones used in training (no train/serve skew).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.utils.validation import check_is_fitted

TARGET = "price"

CONTINUOUS_FEATURES = [
    "area_sqft", "lot_size_sqft", "bedrooms", "bathrooms", "stories",
    "garage_spaces", "age_years", "distance_to_city_km", "school_rating",
    "crime_index",
]
BINARY_FEATURES = ["has_pool"]
CATEGORICAL_FEATURES = ["neighborhood_tier", "condition"]
ALL_FEATURES = CONTINUOUS_FEATURES + BINARY_FEATURES + CATEGORICAL_FEATURES

ENGINEERED_FEATURES = [
    "log_area_sqft", "log_lot_size_sqft", "area_to_lot_ratio", "area_per_bedroom",
]


class FeatureEngineer(TransformerMixin, BaseEstimator):
    """Adds row-wise derived features. Stateless, so it cannot leak."""

    def fit(self, X: pd.DataFrame, y=None):
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        X["log_area_sqft"] = np.log(X["area_sqft"])
        X["log_lot_size_sqft"] = np.log(X["lot_size_sqft"])
        X["area_to_lot_ratio"] = X["area_sqft"] / X["lot_size_sqft"]
        X["area_per_bedroom"] = X["area_sqft"] / X["bedrooms"]
        return X


class IQROutlierCapper(TransformerMixin, BaseEstimator):
    """
    Clips each column to [Q1 - k*IQR, Q3 + k*IQR], with bounds learned in fit().

    Only use this on continuous columns. On a rare binary flag Q1 == Q3 == 0,
    so the bounds collapse to [0, 0] and the feature is silently erased. As a
    safeguard, columns with zero IQR are left unclipped.
    """

    def __init__(self, k: float = 3.0):
        self.k = k

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.n_features_in_ = X.shape[1]
        q1, q3 = np.nanpercentile(X, [25, 75], axis=0)
        iqr = q3 - q1
        self.lower_ = np.where(iqr > 0, q1 - self.k * iqr, -np.inf)
        self.upper_ = np.where(iqr > 0, q3 + self.k * iqr, np.inf)
        return self

    def transform(self, X):
        check_is_fitted(self, ["lower_", "upper_"])
        return np.clip(np.asarray(X, dtype=float), self.lower_, self.upper_)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features, dtype=object)


def build_preprocessor() -> Pipeline:
    continuous = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("cap_outliers", IQROutlierCapper()),
        ("scale", StandardScaler()),
    ])
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    columns = ColumnTransformer([
        ("num", continuous, CONTINUOUS_FEATURES + ENGINEERED_FEATURES),
        ("bin", SimpleImputer(strategy="most_frequent"), BINARY_FEATURES),
        ("cat", categorical, CATEGORICAL_FEATURES),
    ])
    return Pipeline([("engineer", FeatureEngineer()), ("columns", columns)])
