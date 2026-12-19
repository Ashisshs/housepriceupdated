import numpy as np
import pandas as pd

from src.config import DATA_PATH
from src.preprocessing import ALL_FEATURES, IQROutlierCapper, build_preprocessor


def test_capper_uses_bounds_learned_in_fit():
    capper = IQROutlierCapper(k=1.5).fit(np.arange(101.0).reshape(-1, 1))
    np.testing.assert_allclose(capper.transform([[1e6], [-1e6], [50]]).ravel(), [150, -50, 50])


def test_capper_does_not_erase_rare_binary_flag():
    flag = np.array([[0.0]] * 82 + [[1.0]] * 18)
    assert IQROutlierCapper().fit_transform(flag).sum() == 18


def test_preprocessor_handles_missing_and_unseen_values():
    df = pd.read_csv(DATA_PATH, nrows=300)[ALL_FEATURES]
    pre = build_preprocessor().fit(df)
    row = df.head(1).assign(area_sqft=np.nan, school_rating=np.nan, condition="Unknown")
    assert np.isfinite(pre.transform(row)).all()


def test_has_pool_reaches_the_model():
    df = pd.read_csv(DATA_PATH, nrows=300)[ALL_FEATURES]
    pre = build_preprocessor().fit(df)
    row = df.head(1)
    assert not np.array_equal(
        pre.transform(row.assign(has_pool=0)), pre.transform(row.assign(has_pool=1))
    )
