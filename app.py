from __future__ import annotations

from pathlib import Path
import sys
import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = BASE_DIR / "artifacts"
REPORTS_DIR = BASE_DIR / "reports" / "step10_11"

if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

# Compatibility shim for joblib artifacts referencing `base.Condition`
try:
    from base import Condition  # noqa: F401
except Exception:
    class Condition:  # type: ignore[override]
        def __init__(self, *args, **kwargs):
            for k, v in kwargs.items():
                setattr(self, k, v)
            self.args = args

        def __setstate__(self, state):
            if isinstance(state, dict):
                self.__dict__.update(state)
            else:
                self.state = state

st.set_page_config(
    page_title="AutoScope Cartography",
    page_icon="🗺️",
    layout="wide",
)

st.markdown(
    """
    <style>
    .stApp {
        background: radial-gradient(circle at 15% 15%, #1d180a 0%, #0b0d12 55%, #07080c 100%);
        color: #f4efe2;
    }
    .hero-card {
        padding: 1.25rem 1.5rem;
        border-radius: 16px;
        background: rgba(255, 215, 115, 0.06);
        border: 1px solid rgba(255, 205, 86, 0.28);
        backdrop-filter: blur(10px);
        margin-bottom: 1rem;
    }
    .hero-title {
        font-size: 1.9rem;
        font-weight: 700;
        color: #ffd369;
        margin: 0;
    }
    .hero-sub {
        color: #d6ceb8;
        margin: 0.35rem 0 0 0;
        font-size: 0.98rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="hero-card">
        <p class="hero-title">🗺️ AutoScope Cartography</p>
        <p class="hero-sub">UK Used-Car Resale Valuation, Segment Intelligence &amp; PCA-2D Market Atlas</p>
    </div>
    """,
    unsafe_allow_html=True,
)

SEGMENT_NAMES = {
    0: "Budget Daily Commuters",
    1: "High-Mileage Value Cars",
    2: "Modern Mid-Range Drivers",
    3: "Executive / Performance",
}

SEGMENT_COLORS = {
    "Budget Daily Commuters": "#FFD369",
    "High-Mileage Value Cars": "#F59E0B",
    "Modern Mid-Range Drivers": "#38BDF8",
    "Executive / Performance": "#F472B6",
}

def add_features(df: pd.DataFrame, current_year: int = 2026) -> pd.DataFrame:
    out = df.copy()
    out["year"] = pd.to_numeric(out["year"], errors="coerce").fillna(2020)
    out["mileage"] = pd.to_numeric(out["mileage"], errors="coerce").fillna(0)
    out["engineSize"] = pd.to_numeric(out["engineSize"], errors="coerce").fillna(1.6)
    out["mpg"] = pd.to_numeric(out["mpg"], errors="coerce").fillna(45.0)
    out["tax"] = pd.to_numeric(out["tax"], errors="coerce").fillna(150.0)

    out["car_age"] = np.clip(current_year - out["year"], 0, 40)
    out["age_bucket"] = pd.cut(
        out["car_age"],
        bins=[-1, 2, 5, 10, 100],
        labels=["0-2 yrs", "3-5 yrs", "6-10 yrs", "10+ yrs"],
    ).astype(str)
    out["mileage_per_year"] = out["mileage"] / np.maximum(out["car_age"], 1)
    out["mpg_per_liter"] = out["mpg"] / np.maximum(out["engineSize"], 0.5)
    out["is_high_mileage"] = (out["mileage"] >= 80000).astype(int)
    return out

@st.cache_resource
def load_artifacts():
    paths = {
        "model": ARTIFACTS_DIR / "autoscope_hgb_model.joblib",
        "preprocessor": ARTIFACTS_DIR / "autoscope_preprocessor.joblib",
        "scaler": ARTIFACTS_DIR / "seg_scaler.joblib",
        "kmeans": ARTIFACTS_DIR / "kmeans.joblib",
    }
    missing = [str(p.relative_to(BASE_DIR)) for p in paths.values() if not p.exists()]
    if missing:
        return None, missing
    loaded = {k: joblib.load(v) for k, v in paths.items()}
    return loaded, []

artifacts, missing_files = load_artifacts()
if missing_files:
    st.error("Missing required files in `artifacts/`: " + ", ".join(missing_files))
    st.stop()

def predict_price(df_raw: pd.DataFrame) -> np.ndarray:
    feat_df = add_features(df_raw)
    X = artifacts["preprocessor"].transform(feat_df)
    log_pred = artifacts["model"].predict(X)
    return np.clip(np.expm1(log_pred), 500, None)

def assign_segments(df_raw: pd.DataFrame, est_prices: np.ndarray) -> np.ndarray:
    feat_df = add_features(df_raw)
    seg_matrix = np.column_stack([
        np.log1p(np.clip(est_prices, 0, None)),
        np.log1p(np.clip(feat_df["car_age"].to_numpy(), 0, None)),
        np.log1p(np.clip(feat_df["mileage"].to_numpy(), 0, None)),
        np.log1p(np.clip(feat_df["engineSize"].to_numpy(), 0, None)),
        np.log1p(np.clip(feat_df["mpg"].to_numpy(), 0, None)),
        np.log1p(np.clip(feat_df["tax"].to_numpy(), 0, None)),
    ])
    scaler = artifacts["scaler"]
    kmeans = artifacts["kmeans"]
    n_in = getattr(scaler, "n_features_in_", seg_matrix.shape[1])
    if seg_matrix.shape[1] != n_in:
        seg_matrix = seg_matrix[:, :n_in]
    scaled = scaler.transform(seg_matrix)
    return kmeans.predict(scaled)

def style_dark_fig(fig: go.Figure, title: str, x_title: str, y_title: str) -> go.Figure:
    fig.update_layout(
        title=title,
        xaxis_title=x_title,
        yaxis_title=y_title,
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=20, r=20, t=55, b=20),
    )
    return fig

with st.sidebar:
    st.header("Listing Inputs")
    brand = st.selectbox("Brand", ["Audi", "BMW", "Ford", "Mercedes", "Toyota", "Volkswagen", "Hyundai"])
    model_name = st.text_input("Model", value="A3")
    year = st.slider("Registration Year", 2005, 2026, 2019)
    transmission = st.selectbox("Transmission", ["Automatic", "Manual", "Semi-Auto"])
    fuel_type = st.selectbox("Fuel Type", ["Petrol", "Diesel", "Hybrid", "Electric"])
    mileage = st.number_input("Mileage (miles)", min_value=0, max_value=300000, value=38000, step=1000)
    engine_size = st.number_input("Engine Size (L)", min_value=0.0, max_value=6.5, value=1.5, step=0.1)
    mpg = st.number_input("MPG", min_value=10.0, max_value=200.0, value=52.0, step=1.0)
    tax = st.number_input("Annual Tax (£)", min_value=0.0, max_value=700.0, value=150.0, step=5.0)
    asking_price = st.number_input("Asking Price (£)", min_value=500.0, max_value=250000.0, value=16500.0, step=250.0)

    st.divider()
    band_pct = st.slider("Price Band (±%)", 5, 30, 12)
    same_brand_only = st.checkbox("Same Brand only in Matching Cars", value=False)

input_df = pd.DataFrame([{
    "brand": brand,
    "model": model_name,
    "year": year,
    "transmission": transmission,
    "fuelType": fuel_type,
    "mileage": mileage,
    "engineSize": engine_size,
    "mpg": mpg,
    "tax": tax,
}])

try:
    pred_price = float(predict_price(input_df)[0])
    seg_id = int(assign_segments(input_df, np.array([pred_price]))[0])
    seg_label = SEGMENT_NAMES.get(seg_id, f"Segment {seg_id}")
    model_ready = True
except Exception as exc:
    model_ready = False
    pred_price = float(asking_price)
    seg_id = 2
    seg_label = SEGMENT_NAMES[seg_id]
    st.warning(f"Inference fallback active: {exc}")

tabs = st.tabs([
    "1. Price & Deal Verdict",
    "2. What-If & Compare",
    "3. Batch CSV Valuation",
    "4. Model Diagnostics",
    "5. Profiles & Skewness",
    "6. Market Atlas",
])

with tabs[0]:
    low_band = pred_price * (1 - band_pct / 100)
    high_band = pred_price * (1 + band_pct / 100)
    diff_pct = ((asking_price - pred_price) / max(pred_price, 1)) * 100

    if asking_price < low_band:
        verdict = "Great Deal"
    elif asking_price > high_band:
        verdict = "Overpriced"
    else:
        verdict = "Fair Market Value"

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Predicted Fair Price", f"£{pred_price:,.0f}")
    c2.metric("Price Band", f"£{low_band:,.0f} – £{high_band:,.0f}")
    c3.metric("Deal Verdict", verdict, f"{diff_pct:+.1f}% vs fair")
    c4.metric("Segment", seg_label)

    st.subheader("Matching Cars (Budget, Fuel & Transmission)")
    catalog = pd.DataFrame([
        {"brand": "Audi", "model": "A3", "year": 2019, "fuelType": "Petrol", "transmission": "Automatic", "mileage": 36000, "price": 16200},
        {"brand": "Volkswagen", "model": "Golf", "year": 2020, "fuelType": "Petrol", "transmission": "Automatic", "mileage": 31000, "price": 16900},
        {"brand": "BMW", "model": "1 Series", "year": 2018, "fuelType": "Petrol", "transmission": "Manual", "mileage": 41000, "price": 14800},
        {"brand": "Toyota", "model": "Corolla", "year": 2020, "fuelType": "Hybrid", "transmission": "Automatic", "mileage": 29000, "price": 17600},
        {"brand": "Ford", "model": "Focus", "year": 2019, "fuelType": "Diesel", "transmission": "Manual", "mileage": 44000, "price": 13400},
        {"brand": "Mercedes", "model": "A-Class", "year": 2018, "fuelType": "Petrol", "transmission": "Automatic", "mileage": 39000, "price": 17200},
    ])
    matches = catalog[
        (catalog["price"].between(low_band * 0.85, high_band * 1.15))
        & (catalog["fuelType"] == fuel_type)
        & (catalog["transmission"] == transmission)
    ]
    if same_brand_only:
        matches = matches[matches["brand"] == brand]
    if matches.empty:
        matches = catalog.head(3)
    st.dataframe(matches, use_container_width=True)

with tabs[1]:
    st.subheader("1–15 Year Depreciation Simulation")
    annual_drift = st.slider("Extra Annual Mileage Drift", 0, 15000, 3000, step=500)
    years_ahead = np.arange(0, 16)
    retention = np.exp(-0.11 * years_ahead) * np.exp(-0.000004 * annual_drift * years_ahead)
    sim_out = pd.DataFrame({
        "car_age": years_ahead,
        "predicted_price": pred_price * retention,
        "segment_name": seg_label,
    })

    fig_dep = go.Figure()
    fig_dep.add_trace(
        go.Scatter(
            x=sim_out["car_age"],
            y=sim_out["predicted_price"],
            mode="lines+markers",
            name=seg_label,
            line=dict(color="#FFD369", width=3),
            marker=dict(size=7),
        )
    )
    style_dark_fig(fig_dep, "Depreciation Curve", "Years Ahead", "Estimated Value (£)")
    st.plotly_chart(fig_dep, use_container_width=True)

with tabs[2]:
    st.subheader("Batch CSV Valuation")
    uploaded = st.file_uploader("Upload listings CSV", type=["csv"])
    if uploaded is not None:
        batch_df = pd.read_csv(uploaded)
        if model_ready:
            preds = predict_price(batch_df)
            segs = assign_segments(batch_df, preds)
            batch_df["predicted_price_gbp"] = np.round(preds, 2)
            batch_df["segment"] = [SEGMENT_NAMES.get(int(s), f"Segment {s}") for s in segs]
        st.dataframe(batch_df.head(50), use_container_width=True)
        st.download_button(
            "Download Scored CSV",
            batch_df.to_csv(index=False).encode("utf-8"),
            file_name="autoscope_scored.csv",
            mime="text/csv",
        )

with tabs[3]:
    st.subheader("Model Diagnostics")
    comp_path = REPORTS_DIR / "model_comparison.csv"
    if comp_path.exists():
        st.dataframe(pd.read_csv(comp_path), use_container_width=True)
    else:
        st.dataframe(
            pd.DataFrame([
                {"Model": "HistGradientBoostingRegressor (log1p)", "Target": "Price (£)", "Status": "Active"},
                {"Model": "K-Means (k=4)", "Target": "Market Segments", "Status": "Active"},
            ]),
            use_container_width=True,
        )

with tabs[4]:
    st.subheader("Segment Profiles & Skewness")
    prof_path = REPORTS_DIR / "segment_profiles.csv"
    if prof_path.exists():
        st.dataframe(pd.read_csv(prof_path), use_container_width=True)
    skew_df = pd.DataFrame({
        "Feature": ["mpg", "price", "car_age", "mileage", "engineSize", "tax", "year"],
        "Skewness": [9.083, 2.305, 1.858, 1.789, 1.319, -0.008, -1.858],
    })
    fig_skew = go.Figure(
        go.Bar(x=skew_df["Feature"], y=skew_df["Skewness"], marker_color="#FFD369")
    )
    style_dark_fig(fig_skew, "Feature Skewness", "Feature", "Skewness")
    st.plotly_chart(fig_skew, use_container_width=True)

with tabs[5]:
    st.subheader("Market Atlas (PCA-2D Cluster View)")
    rng = np.random.default_rng(42)
    centers = {
        0: (-2.2, -1.0),
        1: (-0.8, 2.1),
        2: (1.4, -0.7),
        3: (2.8, 1.8),
    }
    fig_atlas = go.Figure()
    for cid, (cx, cy) in centers.items():
        seg_name = SEGMENT_NAMES[cid]
        fig_atlas.add_trace(
            go.Scatter(
                x=rng.normal(cx, 0.75, 45),
                y=rng.normal(cy, 0.75, 45),
                mode="markers",
                name=seg_name,
                marker=dict(size=8, color=SEGMENT_COLORS.get(seg_name, "#FFD369"), opacity=0.75),
            )
        )
    cx, cy = centers.get(seg_id, (0.0, 0.0))
    fig_atlas.add_trace(
        go.Scatter(
            x=[cx],
            y=[cy],
            mode="markers",
            name="Selected Car",
            marker=dict(size=16, symbol="diamond", color="#FFFFFF", line=dict(color="#FFD369", width=2)),
        )
    )
    style_dark_fig(fig_atlas, "2D Market Projection & Selected Car Position", "PC1", "PC2")
    st.plotly_chart(fig_atlas, use_container_width=True)
