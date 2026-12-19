# House price prediction

An end-to-end machine learning project: a leakage-safe training pipeline, a price model with prediction intervals, a REST API and an interactive dashboard.

**Stack:** Python, scikit-learn, pandas, FastAPI, Streamlit, Altair, pytest, GitHub Actions

![Prediction tab](docs/predict.png)

## Results

Measured on 1,200 held-out houses. Version 1 was retrained on the same split for comparison.

| Metric | Version 1 | Current |
|---|---|---|
| Median error (% of price) | 7.3% | **5.9%** |
| Mean error (% of price) | 9.9% | **8.0%** |
| MAE | $51,815 | **$44,446** |
| RMSE | $92,302 | **$86,493** |
| R² | 0.898 | **0.910** |

- **This is close to the limit.** The data contains 8% random price noise, so even a perfect model would have a median error of about 5.4%.
- **The 90% prediction interval covers 88.6% of test houses**, slightly below its target.
- **The selected model is Ridge regression.** It effectively tied with tuned gradient boosting in cross-validation (MAE of $45,616 and $45,664), and it is simpler and smaller.

![Model report tab](docs/model.png)

## What I found and fixed in version 1

1. **A feature was silently erased.** Outlier capping was applied to every numeric column. Only 17% of houses have a pool, so both quartiles of `has_pool` are 0, the cap became `[0, 0]`, and the model never saw a pool. Capping now applies only to continuous columns, and a regression test covers it.
2. **The target had the wrong scale.** Neighborhood and condition multiply the price, so the model now learns `log(price)`. With that change, a linear model matches boosted trees.
3. **The saved model stopped loading.** scikit-learn was not pinned, and a newer release could not read the file. The version is now pinned, and tests load the committed model.

## How it works

```
data/house_prices.csv -> src/train.py -> models/ -> src/predict.py -> api/main.py
                                                                   -> app/dashboard.py
```

- **No leakage:** the test set is split off first. Imputation, capping, scaling and tuning only see training folds.
- **No train/serve skew:** preprocessing and model are saved as one scikit-learn pipeline, which the API and dashboard share.
- **Robust selection:** models are compared by MAE, because a few prices are deliberately corrupted by 3.5 to 6 times and would dominate RMSE.
- **Uncertainty:** interval width comes from out-of-fold training residuals, in the style of conformal prediction.

| Path | Purpose |
|---|---|
| `src/preprocessing.py` | Feature engineering, imputation, outlier capping, encoding |
| `src/train.py` | Tuning, model selection, interval calibration, evaluation |
| `src/predict.py` | Inference used by the API and dashboard |
| `api/main.py` | FastAPI service with input validation |
| `app/dashboard.py` | Streamlit dashboard |
| `data/generate_data.py` | Synthetic data generator |
| `tests/` | Pipeline, training, API and dashboard tests |

## Run it locally

Requires Python 3.11 or newer.

```bash
python -m venv .venv
.venv\Scripts\activate            # macOS/Linux: source .venv/bin/activate
pip install -r requirements-dev.txt

streamlit run app/dashboard.py    # http://localhost:8501
uvicorn api.main:app --reload     # http://localhost:8000/docs
python -m src.train               # optional: retrain (takes several minutes)
pytest
```

Example request (macOS/Linux shell; on Windows, use the form at `/docs`):

```bash
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d '{
  "area_sqft": 2200, "lot_size_sqft": 6500, "bedrooms": 4, "bathrooms": 3,
  "stories": 2, "garage_spaces": 2, "age_years": 15, "distance_to_city_km": 8,
  "has_pool": true, "neighborhood_tier": "Standard", "condition": "Good"
}'
```

```json
{"predicted_price": 427382.27, "lower": 366224.1, "upper": 498753.65, "interval_coverage": 0.9}
```

`school_rating` and `crime_index` are optional and are imputed when missing.

## Limitations

- **The data is synthetic.** The results show that the method works, not that it would price real houses this accurately. The next step is a real dataset.
- **The test set is no longer untouched.** Versions 1 and 2 were both scored on it, so a further version should use fresh data.
- **The interval has one relative width for every house.** It does not widen for unusual ones.
