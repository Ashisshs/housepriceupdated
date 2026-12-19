"""
Streamlit dashboard: live price estimates, market analytics and model report.

Run from the repository root:  streamlit run app/dashboard.py
"""
import sys
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import BOUNDS, CONDITIONS, DATA_PATH, MODEL_DIR, TIERS  # noqa: E402
from src.predict import PricePredictor  # noqa: E402
from src.preprocessing import CONTINUOUS_FEATURES  # noqa: E402

BLUE, RED, GRAY, LIGHT_GRAY = "#257de0", "#ec4647", "#666666", "#c2c2c2"
LABELS = {
    "area_sqft": "Area (sqft)", "lot_size_sqft": "Lot size (sqft)", "bedrooms": "Bedrooms",
    "bathrooms": "Bathrooms", "stories": "Stories", "garage_spaces": "Garage spaces",
    "age_years": "Age (years)", "distance_to_city_km": "Distance to city (km)",
    "school_rating": "School rating", "crime_index": "Crime index", "has_pool": "Pool",
    "neighborhood_tier": "Neighborhood", "condition": "Condition",
}
MODEL_NAMES = {
    "baseline_median": "Baseline (median)", "ridge": "Ridge", "random_forest": "Random forest",
    "gradient_boosting": "Gradient boosting", "hist_gradient_boosting": "Hist gradient boosting",
}

st.set_page_config(page_title="House Price Predictor", page_icon="🏠", layout="wide")


@st.cache_resource
def load_predictor() -> PricePredictor:
    return PricePredictor()


@st.cache_data
def load_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)


def number(name: str, default, step):
    low, high = BOUNDS[name]
    return st.number_input(LABELS[name], low, high, default, step=step, key=name)


def money_axis(**kwargs) -> alt.Axis:
    return alt.Axis(format="$~s", tickCount=6, **kwargs)


predictor = load_predictor()
metrics = predictor.metrics
test = metrics["test_metrics"]
coverage = f"{metrics['interval']['target_coverage']:.0%}"

st.title("House price prediction")
st.caption("Built on a synthetic dataset. Estimates are a demonstration, not valuations.")
tab_predict, tab_market, tab_model = st.tabs(["Predict", "Market analytics", "Model report"])

# ---------------------------------------------------------------- Predict --
with tab_predict:
    form, result = st.columns([3, 2], gap="large")
    with form:
        st.subheader("Describe the house")
        a, b, c = st.columns(3)
        with a:
            house = {
                "area_sqft": number("area_sqft", 2200, 50),
                "lot_size_sqft": number("lot_size_sqft", 6500, 100),
                "bedrooms": number("bedrooms", 4, 1),
                "bathrooms": number("bathrooms", 3, 1),
            }
        with b:
            house |= {
                "stories": number("stories", 2, 1),
                "garage_spaces": number("garage_spaces", 2, 1),
                "age_years": number("age_years", 15.0, 1.0),
                "distance_to_city_km": number("distance_to_city_km", 8.0, 0.5),
            }
        with c:
            house |= {
                "neighborhood_tier": st.selectbox(LABELS["neighborhood_tier"], TIERS, index=1),
                "condition": st.selectbox(LABELS["condition"], CONDITIONS, index=2),
                "school_rating": st.slider(LABELS["school_rating"], *BOUNDS["school_rating"], 7.0),
                "crime_index": st.slider(LABELS["crime_index"], *BOUNDS["crime_index"], 40.0),
                "has_pool": int(st.checkbox("Has a pool")),
            }

    estimate = predictor.predict([house]).iloc[0]
    with result:
        st.subheader("Estimate")
        st.metric("Predicted price", f"${estimate.predicted_price:,.0f}")
        st.markdown(
            f"{coverage} prediction interval: "
            f"**\\${estimate.lower:,.0f} to \\${estimate.upper:,.0f}**"
        )
        st.caption(f"On unseen houses, the median error is {test['median_ape']:.1%} of the price.")

    st.subheader("What if one thing changed?")
    options = {
        "condition": CONDITIONS, "neighborhood_tier": TIERS, "has_pool": [0, 1],
        "bedrooms": range(1, 9), "bathrooms": range(1, 7), "garage_spaces": range(4),
    }
    feature = st.selectbox("Change only", list(options), format_func=LABELS.get)
    values = list(options[feature])
    scenarios = predictor.predict([house | {feature: value} for value in values])
    scenarios["option"] = ["No", "Yes"] if feature == "has_pool" else [str(v) for v in values]
    scenarios["selected"] = [house[feature] == value for value in values]
    base = alt.Chart(scenarios).encode(
        y=alt.Y("option:N", sort=None, title=None),
        x=alt.X("predicted_price:Q", title="Predicted price", axis=money_axis()),
        tooltip=[
            alt.Tooltip("option:N", title=LABELS[feature]),
            alt.Tooltip("predicted_price:Q", title="Predicted price", format="$,.0f"),
        ],
    )
    bars = base.mark_bar(size=20, cornerRadiusEnd=4).encode(
        color=alt.condition("datum.selected", alt.value(BLUE), alt.value(LIGHT_GRAY))
    )
    text = base.mark_text(align="left", dx=6, color=GRAY).encode(
        text=alt.Text("predicted_price:Q", format="$,.0f")
    )
    st.altair_chart((bars + text).properties(height=42 * len(values) + 50), width="stretch")
    st.caption("The blue bar is the house described above.")

# ------------------------------------------------------- Market analytics --
with tab_market:
    df = load_csv(DATA_PATH)
    tiers = st.multiselect("Neighborhoods", TIERS, default=TIERS)
    view = df[df["neighborhood_tier"].isin(tiers)]
    if view.empty:
        st.info("Select at least one neighborhood.")
    else:
        a, b, c, d = st.columns(4)
        a.metric("Houses", f"{len(view):,}")
        b.metric("Median price", f"${view['price'].median():,.0f}")
        c.metric("Median price per sqft", f"${(view['price'] / view['area_sqft']).median():,.0f}")
        d.metric("Missing values", f"{int(view.isna().sum().sum()):,}")

        left, right = st.columns(2, gap="large")
        with left:
            st.markdown("**Price distribution**")
            cutoff = df["price"].quantile(0.99)
            bins = alt.Bin(maxbins=40)
            histogram = alt.Chart(view.loc[view["price"] <= cutoff, ["price"]]).mark_bar(color=BLUE)
            st.altair_chart(histogram.encode(
                x=alt.X("price:Q", bin=bins, title="Price", axis=money_axis()),
                y=alt.Y("count():Q", title="Houses"),
                tooltip=[
                    alt.Tooltip("price:Q", bin=bins, format="$,.0f", title="Price"),
                    alt.Tooltip("count():Q", title="Houses"),
                ],
            ).properties(height=300), width="stretch")
            st.caption(f"Prices above \\${cutoff:,.0f} (the top 1% of the dataset) are not shown.")
        with right:
            st.markdown("**Median price by neighborhood and condition**")
            grid = view.groupby(["neighborhood_tier", "condition"], as_index=False)["price"].median()
            middle = (grid["price"].min() + grid["price"].max()) / 2
            heat = alt.Chart(grid).encode(
                x=alt.X("condition:N", sort=CONDITIONS, title=None, axis=alt.Axis(labelAngle=0)),
                y=alt.Y("neighborhood_tier:N", sort=TIERS, title=None),
                tooltip=[
                    alt.Tooltip("neighborhood_tier:N", title="Neighborhood"),
                    alt.Tooltip("condition:N", title="Condition"),
                    alt.Tooltip("price:Q", title="Median price", format="$,.0f"),
                ],
            )
            cells = heat.mark_rect(stroke="white", strokeWidth=2).encode(
                color=alt.Color("price:Q", legend=None, scale=alt.Scale(range=["#cce3fd", "#0e3d7e"]))
            )
            cell_text = heat.mark_text().encode(
                text=alt.Text("price:Q", format="$.3s"),
                color=alt.condition(f"datum.price > {middle}", alt.value("white"), alt.value("#191919")),
            )
            st.altair_chart((cells + cell_text).properties(height=300), width="stretch")

        st.markdown("**How strongly each feature moves with price** (Spearman rank correlation)")
        corr = view[CONTINUOUS_FEATURES].corrwith(view["price"], method="spearman")
        corr = corr.rename(LABELS).rename_axis("feature").reset_index(name="correlation")
        st.altair_chart(alt.Chart(corr).mark_bar(size=16, cornerRadiusEnd=4).encode(
            x=alt.X("correlation:Q", title="Correlation with price"),
            y=alt.Y("feature:N", sort="-x", title=None, axis=alt.Axis(labelLimit=200)),
            color=alt.condition("datum.correlation > 0", alt.value(BLUE), alt.value(RED)),
            tooltip=[
                alt.Tooltip("feature:N", title="Feature"),
                alt.Tooltip("correlation:Q", title="Correlation", format=".2f"),
            ],
        ).properties(height=320), width="stretch")

# ----------------------------------------------------------- Model report --
with tab_model:
    preds = load_csv(MODEL_DIR / "test_predictions.csv")
    st.subheader(f"{MODEL_NAMES[metrics['selected_model']]}, tested on {metrics['n_test']:,} unseen houses")
    a, b, c, d = st.columns(4)
    a.metric("Median error", f"{test['median_ape']:.1%}")
    b.metric("Mean absolute error", f"${test['mae']:,.0f}")
    c.metric("R²", f"{test['r2']:.3f}")
    d.metric(
        f"{coverage} interval coverage", f"{metrics['interval']['test_coverage']:.1%}",
        help="Share of test houses whose actual price fell inside the predicted interval.",
    )

    left, right = st.columns(2, gap="large")
    with left:
        st.markdown("**Predicted vs actual price**")
        limit = preds["actual_price"].quantile(0.99)
        points = alt.Chart(preds[preds["actual_price"] <= limit]).mark_circle(
            size=40, opacity=0.35, color=BLUE
        ).encode(
            x=alt.X("actual_price:Q", title="Actual price", axis=money_axis()),
            y=alt.Y("predicted_price:Q", title="Predicted price", axis=money_axis()),
            tooltip=[
                alt.Tooltip("actual_price:Q", title="Actual", format="$,.0f"),
                alt.Tooltip("predicted_price:Q", title="Predicted", format="$,.0f"),
                alt.Tooltip("neighborhood_tier:N", title="Neighborhood"),
                alt.Tooltip("area_sqft:Q", title="Area (sqft)", format=",.0f"),
            ],
        )
        perfect = alt.Chart(pd.DataFrame({"price": [0, limit]})).mark_line(
            color=GRAY, strokeDash=[5, 4], strokeWidth=2
        ).encode(x="price:Q", y="price:Q")
        st.altair_chart((points + perfect).properties(height=380), width="stretch")
        st.caption("The dashed line is a perfect prediction. The most expensive 1% is not shown.")
    with right:
        st.markdown("**What the model relies on**")
        importance = load_csv(MODEL_DIR / "feature_importance.csv").replace({"feature": LABELS})
        st.altair_chart(alt.Chart(importance).mark_bar(size=16, cornerRadiusEnd=4, color=BLUE).encode(
            x=alt.X("mae_increase:Q", title="Extra error when the feature is shuffled", axis=money_axis()),
            y=alt.Y("feature:N", sort="-x", title=None, axis=alt.Axis(labelLimit=200)),
            tooltip=[
                alt.Tooltip("feature:N", title="Feature"),
                alt.Tooltip("mae_increase:Q", title="Extra error", format="$,.0f"),
            ],
        ).properties(height=380), width="stretch")
        st.caption("Permutation importance on the test set.")

    st.markdown("**Candidates compared by cross-validation** (training data only)")
    table = pd.DataFrame([
        {
            "Model": MODEL_NAMES[name],
            "CV MAE": f"${r['cv_mae']:,.0f} ± {r['cv_mae_std']:,.0f}",
            "CV RMSE": f"${r['cv_rmse']:,.0f}",
            "Best parameters": ", ".join(f"{k}={v}" for k, v in r["best_params"].items()) or "none",
        }
        for name, r in sorted(metrics["candidate_cv_results"].items(), key=lambda kv: kv[1]["cv_mae"])
    ])
    st.dataframe(table, hide_index=True, width="stretch")

    st.markdown("**Accuracy by neighborhood** (test set)")
    ape = (preds["actual_price"] - preds["predicted_price"]).abs() / preds["actual_price"]
    covered = preds["actual_price"].between(preds["lower"], preds["upper"])
    segments = preds.assign(ape=ape, covered=covered).groupby("neighborhood_tier").agg(
        houses=("ape", "size"), error=("ape", "median"), covered=("covered", "mean")
    ).loc[TIERS]
    st.dataframe(pd.DataFrame({
        "Neighborhood": TIERS,
        "Test houses": segments["houses"].to_numpy(),
        "Median error": segments["error"].map("{:.1%}".format).to_numpy(),
        "Inside interval": segments["covered"].map("{:.1%}".format).to_numpy(),
    }), hide_index=True, width="stretch")
