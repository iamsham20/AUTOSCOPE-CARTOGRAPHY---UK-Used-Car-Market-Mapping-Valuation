from pathlib import Path
import sys
import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from sklearn.decomposition import PCA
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
    initial_sidebar_state="expanded",
)

THEME = {
    "bg": "#07090F",
    "surface": "#0F1522",
    "surface_2": "#161F33",
    "text": "#F8FAFC",
    "muted": "#94A3B8",
    "accent": "#FBBF24",
    "accent_2": "#38BDF8",
    "border": "rgba(251, 191, 36, 0.24)",
    "glow": "rgba(56, 189, 248, 0.14)",
    "mesh": (
        "radial-gradient(ellipse 70% 45% at 20% 0%, rgba(251, 191, 36, 0.16), transparent 60%),"
        "radial-gradient(ellipse 65% 45% at 85% 15%, rgba(56, 189, 248, 0.14), transparent 55%),"
        "linear-gradient(180deg, #070A12 0%, #04060A 100%)"
    ),
}

SEGMENT_COLORS = {
    0: "#38BDF8",
    1: "#F472B6",
    2: "#FBBF24",
    3: "#34D399",
}

FALLBACK_BRAND_MODELS = {
    "Audi": ["A1", "A3", "A4", "A5", "Q3", "Q5"],
    "BMW": ["1 Series", "2 Series", "3 Series", "4 Series", "5 Series", "X1", "X3", "X5"],
    "Ford": ["Fiesta", "Focus", "Kuga", "EcoSport", "Puma", "Mondeo"],
    "Hyundai": ["i10", "i20", "i30", "Tucson", "Kona"],
    "Mercedes": ["A Class", "C Class", "E Class", "GLA", "GLC"],
    "Opel": ["Corsa", "Astra", "Mokka", "Insignia"],
    "Skoda": ["Fabia", "Octavia", "Superb", "Kamiq", "Karoq"],
    "Toyota": ["Yaris", "Corolla", "Aygo", "RAV4", "C-HR"],
    "Vauxhall": ["Corsa", "Astra", "Mokka", "Insignia"],
    "Volkswagen": ["Polo", "Golf", "Tiguan", "Passat", "T-Roc"],
}

SEGMENT_META = {
    0: ("Budget Daily Commuters", "Affordable, practical cars for everyday use."),
    1: ("High-Mileage Value Cars", "Lower resale price with higher mileage."),
    2: ("Modern Mid-Range Drivers", "Balanced age, efficiency, and resale value."),
    3: ("Executive / Performance", "Higher price, larger engine, premium tier."),
}

DATA_CANDIDATES = [
    BASE_DIR / "data/processed/cars_clean.parquet",
    BASE_DIR / "data/processed/cars_clean.csv",
    BASE_DIR / "data/cars.csv",
    BASE_DIR / "cars.csv",
    BASE_DIR / "Autoscope_Cleaned.csv",
]


def apply_theme(t: dict):
    st.markdown(
        f"""
        <style>
            @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;600;700&family=Inter:wght@400;500;600&display=swap');

            .stApp {{
                background: {t["mesh"]};
                color: {t["text"]};
                font-family: 'Inter', sans-serif;
            }}
            h1, h2, h3, .prism-font {{
                font-family: 'Space Grotesk', sans-serif !important;
                letter-spacing: -0.02em;
            }}
            [data-testid="stSidebar"] {{
                background: linear-gradient(180deg, {t["surface"]} 0%, {t["bg"]} 100%);
                border-right: 1px solid {t["border"]};
            }}
            .prism-hero {{
                background: linear-gradient(135deg, {t["surface_2"]} 0%, {t["surface"]} 65%, rgba(0,0,0,0.25) 100%);
                border: 1px solid {t["border"]};
                border-radius: 18px;
                padding: 22px 26px;
                margin-bottom: 18px;
                box-shadow: 0 18px 40px rgba(0, 0, 0, 0.35), inset 0 1px 0 rgba(255,255,255,0.06);
            }}
            .prism-pill {{
                display: inline-block;
                padding: 4px 12px;
                border-radius: 999px;
                font-size: 12px;
                font-weight: 600;
                background: {t["glow"]};
                color: {t["accent"]};
                border: 1px solid {t["border"]};
                margin-right: 8px;
                margin-bottom: 8px;
            }}
            [data-testid="stMetric"] {{
                background: linear-gradient(160deg, {t["surface_2"]} 0%, {t["surface"]} 100%);
                border: 1px solid {t["border"]};
                border-radius: 14px;
                padding: 14px 16px;
                box-shadow: 0 10px 24px rgba(0,0,0,0.22);
            }}
            [data-testid="stMetricValue"] {{
                color: {t["accent"]} !important;
                font-weight: 700 !important;
            }}
            .stTabs [data-baseweb="tab-list"] {{
                gap: 8px;
                background: transparent;
            }}
            .stTabs [data-baseweb="tab"] {{
                background: {t["surface"]};
                color: {t["muted"]} !important;
                border: 1px solid {t["border"]};
                border-radius: 12px;
                padding: 8px 16px;
                font-weight: 600;
            }}
            .stTabs [aria-selected="true"] {{
                background: linear-gradient(135deg, {t["surface_2"]}, {t["surface"]}) !important;
                color: {t["accent"]} !important;
                border-color: {t["accent"]} !important;
                box-shadow: 0 0 0 1px {t["accent"]} inset;
            }}
            div[data-baseweb="select"] > div,
            div[data-baseweb="input"] > div,
            input, textarea {{
                background-color: {t["surface"]} !important;
                color: {t["text"]} !important;
                -webkit-text-fill-color: {t["text"]} !important;
                border-radius: 10px !important;
                border-color: {t["border"]} !important;
            }}
            div[data-baseweb="popover"],
            div[data-baseweb="popover"] ul,
            div[data-baseweb="popover"] li,
            ul[role="listbox"],
            [role="option"] {{
                background-color: {t["surface"]} !important;
                color: {t["text"]} !important;
                -webkit-text-fill-color: {t["text"]} !important;
            }}
            ul[role="listbox"] li:hover,
            [role="option"]:hover {{
                background-color: {t["glow"]} !important;
                color: {t["accent"]} !important;
            }}
            .stButton > button[kind="primary"] {{
                background: linear-gradient(135deg, {t["accent"]} 0%, #D97706 100%) !important;
                color: #06100D !important;
                font-weight: 700 !important;
                border: none !important;
                border-radius: 12px !important;
                padding: 10px 18px !important;
            }}
            .stDownloadButton > button,
            .stButton > button:not([kind="primary"]) {{
                background: {t["surface"]} !important;
                color: {t["accent_2"]} !important;
                font-weight: 600 !important;
                border: 1px solid {t["border"]} !important;
                border-radius: 12px !important;
            }}
            [data-testid="stDataFrame"] {{
                border: 1px solid {t["border"]};
                border-radius: 14px;
                overflow: hidden;
            }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def add_features(df_in: pd.DataFrame) -> pd.DataFrame:
    df = df_in.copy()
    if "car_age" not in df.columns and "year" in df.columns:
        df["car_age"] = (2026 - pd.to_numeric(df["year"], errors="coerce").fillna(2020)).clip(lower=0)
    if "year" not in df.columns and "car_age" in df.columns:
        df["year"] = (2026 - pd.to_numeric(df["car_age"], errors="coerce").fillna(5)).clip(lower=0)
    if "car_age" in df.columns:
        df["age_bucket"] = pd.cut(
            df["car_age"],
            bins=[-1, 2, 5, 10, 30],
            labels=["new", "mid", "aged", "vintage"],
        ).astype(str)
    if {"mileage", "car_age"}.issubset(df.columns):
        df["mileage_per_year"] = df["mileage"] / (df["car_age"].clip(lower=0) + 1)
    if {"mpg", "engineSize"}.issubset(df.columns):
        safe_engine = df["engineSize"].where(df["engineSize"] > 0)
        df["mpg_per_liter"] = (df["mpg"] / safe_engine).fillna(0)
    if "mileage" in df.columns:
        df["is_high_mileage"] = (df["mileage"] >= 80000).astype(int)
    return df


@st.cache_resource
def load_artifacts():
    model = joblib.load(ARTIFACTS_DIR / "autoscope_hgb_model.joblib")
    preprocessor = joblib.load(ARTIFACTS_DIR / "autoscope_preprocessor.joblib")
    seg_scaler = joblib.load(ARTIFACTS_DIR / "seg_scaler.joblib")
    kmeans = joblib.load(ARTIFACTS_DIR / "kmeans.joblib")
    return model, preprocessor, seg_scaler, kmeans


@st.cache_data
def load_dataset() -> pd.DataFrame:
    for p in DATA_CANDIDATES:
        if p.exists():
            df = pd.read_parquet(p) if p.suffix == ".parquet" else pd.read_csv(p)
            return add_features(df)
    return pd.DataFrame()


@st.cache_resource
def load_catalog_options(_preprocessor):
    brand_to_models = {k: list(v) for k, v in FALLBACK_BRAND_MODELS.items()}
    transmissions = ["Manual", "Automatic", "Semi-Auto", "Other"]
    fuels = ["Petrol", "Diesel", "Hybrid", "Electric", "Other"]

    df_cat = load_dataset()
    if not df_cat.empty:
        if "brand" in df_cat.columns:
            brand_to_models = {}
            for b, grp in df_cat.groupby("brand"):
                mods = (
                    sorted(grp["model"].dropna().astype(str).unique().tolist())
                    if "model" in df_cat.columns
                    else ["Unknown"]
                )
                brand_to_models[str(b).strip()] = mods or ["Unknown"]
        if "transmission" in df_cat.columns:
            vals = sorted(df_cat["transmission"].dropna().astype(str).unique().tolist())
            if vals:
                transmissions = vals
        if "fuelType" in df_cat.columns:
            vals = sorted(df_cat["fuelType"].dropna().astype(str).unique().tolist())
            if vals:
                fuels = vals
        return sorted(brand_to_models.keys()), brand_to_models, transmissions, fuels

    return sorted(brand_to_models.keys()), brand_to_models, transmissions, fuels


def build_seg_matrix(df: pd.DataFrame, price_col: str = "price") -> pd.DataFrame:
    return pd.DataFrame({
        "price": np.log1p(np.maximum(df[price_col].to_numpy(dtype=float), 0.0)),
        "car_age": df["car_age"].to_numpy(dtype=float),
        "mileage": np.log1p(np.maximum(df["mileage"].to_numpy(dtype=float), 0.0)),
        "engineSize": df["engineSize"].to_numpy(dtype=float),
        "mpg": np.log1p(np.maximum(df["mpg"].to_numpy(dtype=float), 0.0)),
        "tax": np.log1p(np.maximum(df["tax"].to_numpy(dtype=float), 0.0)),
    })


@st.cache_data
def build_atlas_cache(n_rows: int, sample_size: int, _seg_scaler, _kmeans, df_ref: pd.DataFrame):
    needed = {"price", "car_age", "mileage", "engineSize", "mpg", "tax"}
    if df_ref.empty or not needed.issubset(df_ref.columns):
        return pd.DataFrame(), np.empty((0, 2)), 0.0, None

    clean = df_ref.dropna(subset=list(needed)).copy()
    if len(clean) > sample_size:
        clean = clean.sample(n=sample_size, random_state=42)

    seg_df = build_seg_matrix(clean, price_col="price")
    scaled = _seg_scaler.transform(seg_df)
    clusters = _kmeans.predict(scaled)

    pca = PCA(n_components=2, random_state=42)
    coords_2d = pca.fit_transform(scaled)
    centroids_2d = pca.transform(_kmeans.cluster_centers_)

    dists = np.linalg.norm(scaled[:, None, :] - _kmeans.cluster_centers_[None, :, :], axis=2)
    sorted_dists = np.sort(dists, axis=1)

    clean["map_x"] = coords_2d[:, 0]
    clean["map_y"] = coords_2d[:, 1]
    clean["cluster_id"] = clusters
    clean["segment_name"] = [SEGMENT_META.get(int(c), (f"Cluster {c}", ""))[0] for c in clusters]
    clean["centroid_dist"] = sorted_dists[:, 0]
    clean["boundary_margin"] = sorted_dists[:, 1] - sorted_dists[:, 0]

    explained = float(pca.explained_variance_ratio_.sum() * 100)
    return clean, centroids_2d, explained, pca


model, preprocessor, seg_scaler, kmeans = load_artifacts()
df_catalog = load_dataset()
brands, brand_to_models, transmissions, fuels = load_catalog_options(preprocessor)


def style_fig(fig: go.Figure, height=370, x_title="", y_title="", title="") -> go.Figure:
    fig.update_layout(
        template="plotly_dark",
        title=dict(text=title, font=dict(color=THEME["text"], size=17)),
        paper_bgcolor=THEME["surface"],
        plot_bgcolor=THEME["surface_2"],
        font=dict(color=THEME["text"]),
        xaxis=dict(title=dict(text=x_title, font=dict(color=THEME["accent"])), tickfont=dict(color=THEME["text"]), gridcolor=THEME["border"]),
        yaxis=dict(title=dict(text=y_title, font=dict(color=THEME["accent"])), tickfont=dict(color=THEME["text"]), gridcolor=THEME["border"]),
        legend=dict(title=dict(font=dict(color=THEME["accent"])), font=dict(color=THEME["text"]), bgcolor="rgba(0,0,0,0.2)"),
        height=height,
        margin=dict(l=22, r=22, t=52 if title else 24, b=22),
    )
    return fig


def align_features(df_in: pd.DataFrame) -> pd.DataFrame:
    df = add_features(df_in)
    if hasattr(preprocessor, "feature_names_in_"):
        for col in preprocessor.feature_names_in_:
            if col not in df.columns:
                df[col] = "Unknown" if col == "model" else 0
        df = df[list(preprocessor.feature_names_in_)]
    return df


def predict_price_and_segment(df_in: pd.DataFrame) -> pd.DataFrame:
    fe_df = add_features(df_in)
    X_in = align_features(fe_df)
    pred_price = np.expm1(np.clip(model.predict(preprocessor.transform(X_in)), 0, None))
    seg_df = pd.DataFrame({
        "price": np.log1p(np.maximum(pred_price, 0.0)),
        "car_age": fe_df["car_age"].values,
        "mileage": np.log1p(np.maximum(fe_df["mileage"].values, 0.0)),
        "engineSize": fe_df["engineSize"].values,
        "mpg": np.log1p(np.maximum(fe_df["mpg"].values, 0.0)),
        "tax": np.log1p(np.maximum(fe_df["tax"].values, 0.0)),
    })
    seg_id = kmeans.predict(seg_scaler.transform(seg_df))
    out = fe_df.copy()
    out["predicted_price"] = np.round(pred_price, 0)
    out["segment_id"] = seg_id
    out["segment_name"] = [SEGMENT_META.get(int(s), (f"Cluster {s}", ""))[0] for s in seg_id]
    return out


def make_market_atlas_figure(
    plot_df: pd.DataFrame,
    centroids_2d: np.ndarray,
    query_pt: dict | None = None,
    show_hulls: bool = True,
) -> go.Figure:
    fig = go.Figure()

    for cid in sorted(plot_df["cluster_id"].unique()):
        sub = plot_df[plot_df["cluster_id"] == cid]
        color = SEGMENT_COLORS.get(int(cid), THEME["accent"])
        label = SEGMENT_META.get(int(cid), (f"Cluster {cid}", ""))[0]

        fig.add_trace(go.Scattergl(
            x=sub["map_x"],
            y=sub["map_y"],
            mode="markers",
            name=label,
            marker=dict(size=5, color=color, opacity=0.45),
            hovertemplate=(
                "<b>%{customdata[0]} %{customdata[1]}</b><br>"
                "Age: %{customdata[2]} yrs | Mileage: %{customdata[3]:,.0f}<br>"
                "Price: £%{customdata[4]:,.0f}<extra></extra>"
            ),
            customdata=np.column_stack([
                sub.get("brand", pd.Series(["?"] * len(sub))),
                sub.get("model", pd.Series(["?"] * len(sub))),
                sub.get("car_age", pd.Series([0] * len(sub))),
                sub.get("mileage", pd.Series([0] * len(sub))),
                sub.get("price", pd.Series([0] * len(sub))),
            ]),
        ))

        if show_hulls and len(sub) >= 4:
            try:
                from scipy.spatial import ConvexHull
                pts = sub[["map_x", "map_y"]].to_numpy()
                hull = ConvexHull(pts)
                loop = np.append(hull.vertices, hull.vertices[0])
                fig.add_trace(go.Scatter(
                    x=pts[loop, 0],
                    y=pts[loop, 1],
                    mode="lines",
                    showlegend=False,
                    line=dict(color=color, width=2, dash="dot"),
                    hoverinfo="skip",
                ))
            except Exception:
                pass

    if len(centroids_2d) > 0:
        fig.add_trace(go.Scatter(
            x=centroids_2d[:, 0],
            y=centroids_2d[:, 1],
            mode="markers+text",
            name="Centroids",
            text=[f"C{i}" for i in range(len(centroids_2d))],
            textposition="top center",
            marker=dict(symbol="diamond", size=13, color=THEME["text"], line=dict(color=THEME["accent"], width=2)),
        ))

    if query_pt is not None:
        fig.add_trace(go.Scatter(
            x=[query_pt["x"]],
            y=[query_pt["y"]],
            mode="markers",
            name="Selected Car",
            marker=dict(symbol="star", size=19, color="#FFFFFF", line=dict(color="#EF4444", width=2)),
        ))

    return style_fig(fig, height=460, x_title="PC1", y_title="PC2", title="2D Market Projection & Cluster Boundaries")


apply_theme(THEME)

# Sidebar
st.sidebar.title("Cartography Controls")
currency = st.sidebar.selectbox("Currency", ["£", "₹", "$"], index=0)
band_pct = st.sidebar.slider("Price Band (±%)", 5, 25, 8)
match_tolerance_pct = st.sidebar.slider("Matching Cars Budget (±%)", 5, 35, 15)
annual_drift = st.sidebar.slider("What-If Annual Miles", 4000, 22000, 9000, 1000)
atlas_sample = st.sidebar.slider("Atlas Sample Size", 1000, 12000, 4500, 500)
show_hulls = st.sidebar.toggle("Show Cluster Boundaries", value=True)
show_tips = st.sidebar.toggle("Show Deal Intelligence", value=True)

# Hero Header
st.markdown(
    f"""
    <div class="prism-hero">
        <span class="prism-pill">AUTOSCOPE CARTOGRAPHY</span>
        <span class="prism-pill">HGB + K-MEANS (k=4)</span>
        <span class="prism-pill">MIDNIGHT GOLD</span>
        <h1 style="margin: 6px 0 6px 0; font-size: 32px;">UK Used Car Market Mapping &amp; Valuation</h1>
        <p style="margin: 0; color: {THEME["muted"]}; font-size: 15px;">
            Feature-engineered resale valuation, cluster boundary mapping, matching car discovery, and batch CSV scoring.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

k1, k2, k3, k4 = st.columns(4)
k1.metric("Regression R²", "0.9582")
k2.metric("Brands Available", f"{len(brands)}")
k3.metric("Clustering", "K-Means (k=4)")
k4.metric("Dataset Scale", f"{len(df_catalog):,} rows" if not df_catalog.empty else "~106k Records")

tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "1. Price & Deal Verdict",
    "2. What-If & Compare",
    "3. Batch CSV Valuation",
    "4. Model Diagnostics",
    "5. Profiles & Skewness",
    "6. Market Atlas",
])

with tab1:
    c1, c2, c3 = st.columns(3)
    brand = c1.selectbox("Brand", brands, index=brands.index("Ford") if "Ford" in brands else 0)
    car_model = c1.selectbox("Model", brand_to_models.get(brand, ["Unknown"]))
    transmission = c2.selectbox("Transmission", transmissions)
    fuel_type = c2.selectbox("Fuel Type", fuels)
    car_age = c3.slider("Car Age (years)", 0, 25, 5)
    mileage = c3.number_input("Mileage", min_value=0, value=35000, step=1000)

    c4, c5, c6, c7 = st.columns(4)
    engine_size = c4.number_input("Engine Size (L)", 0.0, 6.5, 1.6, 0.1)
    mpg = c5.number_input("MPG", 5.0, 250.0, 52.0, 1.0)
    tax = c6.number_input("Annual Tax", 0, 1000, 145, 5)
    asking_price = c7.number_input("Seller Asking Price (optional)", min_value=0, value=0, step=250)

    if st.button("Predict Price & Segment", type="primary", use_container_width=True):
        row = pd.DataFrame([{
            "brand": brand, "model": car_model, "transmission": transmission,
            "fuelType": fuel_type, "car_age": car_age, "mileage": mileage,
            "engineSize": engine_size, "mpg": mpg, "tax": tax,
        }])
        res = predict_price_and_segment(row).iloc[0]
        base_price = float(res["predicted_price"])

        st.session_state["last_prediction"] = {
            "brand": brand,
            "model": car_model,
            "transmission": transmission,
            "fuelType": fuel_type,
            "car_age": car_age,
            "mileage": mileage,
            "engineSize": engine_size,
            "mpg": mpg,
            "tax": tax,
            "base_price": base_price,
            "segment_id": int(res["segment_id"]),
            "segment_name": res["segment_name"],
            "mileage_per_year": float(res["mileage_per_year"]),
            "mpg_per_liter": float(res["mpg_per_liter"]),
            "age_bucket": str(res["age_bucket"]),
            "is_high_mileage": int(res["is_high_mileage"]),
            "asking_price": asking_price,
        }

    pred_state = st.session_state.get("last_prediction")
    if pred_state:
        base_price = pred_state["base_price"]
        ask_p = pred_state["asking_price"]
        low_p, high_p = base_price * (1 - band_pct / 100), base_price * (1 + band_pct / 100)
        seg_title, seg_desc = SEGMENT_META.get(pred_state["segment_id"], (pred_state["segment_name"], ""))

        r1, r2, r3, r4 = st.columns(4)
        r1.metric("Estimated Price", f"{currency}{base_price:,.0f}")
        r2.metric(f"Range (±{band_pct}%)", f"{currency}{low_p:,.0f} – {currency}{high_p:,.0f}")
        r3.metric("Segment", seg_title)
        r4.metric("Miles / Year", f"{pred_state['mileage_per_year']:,.0f}")

        if ask_p > 0:
            diff = ask_p - base_price
            pct = (diff / max(base_price, 1)) * 100
            if pct <= -band_pct:
                verdict = "Great Deal / Steal"
            elif pct >= band_pct:
                verdict = "Overpriced"
            else:
                verdict = "Fair Market Value"
            st.warning(f"**Deal Verdict:** {verdict} ({currency}{diff:+,.0f} / {pct:+.1f}% vs estimate)")

        st.success(f"**{seg_title}:** {seg_desc}")

        fig_gauge = go.Figure(go.Indicator(
            mode="gauge+number+delta",
            value=base_price,
            delta={"reference": ask_p if ask_p > 0 else base_price, "prefix": currency},
            number={"prefix": currency, "valueformat": ",.0f", "font": {"color": THEME["text"]}},
            gauge={
                "axis": {"range": [0, max(base_price * 1.6, ask_p * 1.2, 30000)]},
                "bar": {"color": THEME["accent"]},
                "bgcolor": THEME["bg"],
            },
        ))
        st.plotly_chart(style_fig(fig_gauge, height=300, title="Valuation Gauge"), use_container_width=True)

        if show_tips:
            st.caption(
                f"Age bucket: `{pred_state['age_bucket']}` • MPG/L: `{pred_state['mpg_per_liter']:.1f}` • "
                f"High-mileage flag: `{'Yes' if pred_state['is_high_mileage'] else 'No'}`"
            )

        st.divider()
        st.subheader("Matching Cars For Your Selection")
        if not df_catalog.empty and "price" in df_catalog.columns:
            same_brand_only = st.checkbox("Same Brand only", value=False, key="same_brand_match")
            tol = match_tolerance_pct / 100.0
            matches = df_catalog[df_catalog["price"].between(base_price * (1 - tol), base_price * (1 + tol))].copy()

            if same_brand_only and "brand" in matches.columns:
                matches = matches[matches["brand"] == pred_state["brand"]]
            elif "fuelType" in matches.columns:
                fuel_matches = matches[matches["fuelType"] == pred_state["fuelType"]]
                if len(fuel_matches) >= 5:
                    matches = fuel_matches

            if "transmission" in matches.columns and not same_brand_only:
                trans_matches = matches[matches["transmission"] == pred_state["transmission"]]
                if len(trans_matches) >= 5:
                    matches = trans_matches

            if matches.empty:
                st.info("Indha strict filter-la cars illa — sidebar-la `Matching Cars Budget (±%)` koodichu paaru.")
            else:
                matches["price_diff"] = (matches["price"] - base_price).abs()
                matches["match_score"] = (
                    matches["price_diff"] / max(base_price, 1)
                    + (matches["mileage"] - pred_state["mileage"]).abs() / max(pred_state["mileage"], 10000)
                )
                matches = matches.sort_values("match_score").head(12)

                show_cols = [
                    c for c in ["brand", "model", "car_age", "transmission", "fuelType", "mileage", "engineSize", "mpg", "price"]
                    if c in matches.columns
                ]
                st.caption(
                    f"Showing top {len(matches)} cars near {currency}{base_price:,.0f} "
                    f"(±{match_tolerance_pct}% • {pred_state['fuelType']} • {pred_state['transmission']})"
                )
                st.dataframe(matches[show_cols], use_container_width=True, hide_index=True)
        else:
            st.info("Matching cars kaatta dataset CSV/Parquet file path check pannikko.")

with tab2:
    w1, w2, w3 = st.columns(3)
    w_brand = w1.selectbox("Brand", brands, index=brands.index("Ford") if "Ford" in brands else 0, key="w_brand")
    w_model = w1.selectbox("Model", brand_to_models.get(w_brand, ["Unknown"]), key="w_model")
    w_trans = w2.selectbox("Transmission", transmissions, key="w_trans")
    w_fuel = w2.selectbox("Fuel Type", fuels, key="w_fuel")
    w_engine = w3.number_input("Engine Size (L)", 0.0, 6.5, 1.6, 0.1, key="w_eng")
    w_mpg = w3.number_input("MPG", 5.0, 250.0, 52.0, 1.0, key="w_mpg")

    c_m1, c_m2 = st.columns(2)
    base_mileage = c_m1.slider("Base Mileage (at 5 yrs)", 5000, 120000, 35000, 5000)
    alt_age = c_m2.slider("Comparison Age (years)", 1, 15, 8)

    sim_rows = pd.DataFrame([{
        "brand": w_brand, "model": w_model, "transmission": w_trans, "fuelType": w_fuel,
        "car_age": a, "mileage": max(2000, base_mileage + (a - 5) * annual_drift),
        "engineSize": w_engine, "mpg": w_mpg, "tax": 145,
    } for a in range(1, 16)])
    sim_out = predict_price_and_segment(sim_rows)
    sim_out["retention_pct"] = (sim_out["predicted_price"] / sim_out["predicted_price"].iloc[0] * 100).round(1)

    alt_price = float(sim_out.loc[sim_out["car_age"] == alt_age, "predicted_price"].iloc[0])
    yr1_price = float(sim_out["predicted_price"].iloc[0])
    st.info(f"Year 1: **{currency}{yr1_price:,.0f}** → Year {alt_age}: **{currency}{alt_price:,.0f}** ({(alt_price/max(yr1_price,1)*100):.1f}% retained)")

    c_chart, c_ret = st.columns([2, 1])
    with c_chart:
        fig_sim = go.Figure()
        palette = [THEME["accent"], THEME["accent_2"], "#A78BFA", "#F472B6"]
        for idx, (seg_label, grp) in enumerate(sim_out.groupby("segment_name")):
            fig_sim.add_trace(go.Scatter(
                x=grp["car_age"],
                y=grp["predicted_price"],
                mode="lines+markers",
                name=seg_label,
                line=dict(color=palette[idx % len(palette)], width=3),
            ))
        st.plotly_chart(
            style_fig(fig_sim, x_title="Car Age (years)", y_title=f"Predicted Price ({currency})", title="Depreciation Trajectory"),
            use_container_width=True,
        )
    with c_ret:
        fig_ret = go.Figure(go.Bar(
            x=sim_out["car_age"],
            y=sim_out["retention_pct"],
            marker_color=THEME["accent_2"],
        ))
        st.plotly_chart(
            style_fig(fig_ret, x_title="Car Age (years)", y_title="Retention (%)", title="Value Retention"),
            use_container_width=True,
        )

with tab3:
    uploaded = st.file_uploader("Upload car CSV", type=["csv"])
    if uploaded is not None:
        out_df = predict_price_and_segment(pd.read_csv(uploaded))
        m1, m2, m3 = st.columns(3)
        m1.metric("Rows Scored", f"{len(out_df):,}")
        m2.metric("Mean Price", f"{currency}{out_df['predicted_price'].mean():,.0f}")
        m3.metric("High-Mileage Cars", f"{int(out_df['is_high_mileage'].sum()):,}")
        st.dataframe(out_df, use_container_width=True)
        st.download_button("Download Predictions CSV", out_df.to_csv(index=False).encode("utf-8"), "autoscope_cartography_predictions.csv", "text/csv")

with tab4:
    comp_csv = REPORTS_DIR / "model_comparison.csv"
    if comp_csv.exists():
        comp_df = pd.read_csv(comp_csv)
        st.dataframe(comp_df, use_container_width=True)
        metric_cols = [c for c in ["silhouette", "davies_bouldin", "calinski_harabasz"] if c in comp_df.columns]
        if metric_cols:
            sel = st.selectbox("Metric", metric_cols)
            fig_comp = go.Figure(go.Bar(
                x=comp_df["model"],
                y=comp_df[sel],
                text=comp_df[sel],
                textposition="auto",
                marker_color=THEME["accent"],
            ))
            st.plotly_chart(style_fig(fig_comp, x_title="Model", y_title=sel, title="Model Comparison"), use_container_width=True)
    else:
        demo_df = pd.DataFrame({
            "model": ["HistGradientBoosting", "RandomForest", "Ridge"],
            "r2": [0.958, 0.941, 0.782],
            "mae": [1680, 1940, 4120],
        })
        st.caption("Showing reference benchmark (CSV not found at reports/step10_11/model_comparison.csv).")
        st.dataframe(demo_df, use_container_width=True)
        fig_demo = go.Figure(go.Bar(
            x=demo_df["model"],
            y=demo_df["r2"],
            text=[f"{v:.3f}" for v in demo_df["r2"]],
            textposition="auto",
            marker_color=[THEME["accent"], THEME["accent_2"], "#A78BFA"],
        ))
        st.plotly_chart(style_fig(fig_demo, x_title="Model", y_title="R²", title="Reference R² Benchmark"), use_container_width=True)

with tab5:
    prof_csv = REPORTS_DIR / "segment_profiles.csv"
    if prof_csv.exists():
        st.dataframe(pd.read_csv(prof_csv), use_container_width=True)
    skew_data = pd.DataFrame({
        "Feature": ["mpg", "price", "car_age", "mileage", "engineSize", "tax", "year"],
        "Skewness": [9.083, 2.305, 1.858, 1.789, 1.319, -0.008, -1.858],
    })
    fig_skew = go.Figure(go.Bar(
        x=skew_data["Feature"],
        y=skew_data["Skewness"],
        text=[f"{v:.3f}" for v in skew_data["Skewness"]],
        textposition="auto",
        marker=dict(color=skew_data["Skewness"], colorscale=[[0, THEME["accent_2"]], [0.5, THEME["surface_2"]], [1, THEME["accent"]]]),
    ))
    st.plotly_chart(
        style_fig(fig_skew, x_title="Feature", y_title="Skewness", title="Feature Skewness Diagnostics"),
        use_container_width=True,
    )

with tab6:
    st.subheader("Market Atlas — Cluster Boundaries & Query Pin")
    plot_df, centroids_2d, explained, pca_model = build_atlas_cache(
        len(df_catalog), atlas_sample, seg_scaler, kmeans, df_catalog
    )
    if plot_df.empty or pca_model is None:
        st.info("Atlas render panna `price`, `car_age`, `mileage`, `engineSize`, `mpg`, `tax` irukra dataset path venum.")
    else:
        query_pt = None
        pred_state = st.session_state.get("last_prediction")
        if pred_state:
            q_df = pd.DataFrame([{
                "price": pred_state["base_price"],
                "car_age": pred_state["car_age"],
                "mileage": pred_state["mileage"],
                "engineSize": pred_state["engineSize"],
                "mpg": pred_state["mpg"],
                "tax": pred_state["tax"],
            }])
            q_scaled = seg_scaler.transform(build_seg_matrix(q_df, price_col="price"))
            q_2d = pca_model.transform(q_scaled)[0]
            q_dists = np.linalg.norm(kmeans.cluster_centers_ - q_scaled[0], axis=1)
            order = np.argsort(q_dists)
            query_pt = {
                "x": float(q_2d[0]),
                "y": float(q_2d[1]),
                "cluster_id": int(order[0]),
                "runner_up_id": int(order[1]),
                "margin": float(q_dists[order[1]] - q_dists[order[0]]),
            }
            m1, m2, m3 = st.columns(3)
            m1.metric("PCA Variance Explained", f"{explained:.1f}%")
            m2.metric("Primary Territory", SEGMENT_META.get(query_pt["cluster_id"], ("?", ""))[0])
            m3.metric("Boundary Margin", f"{query_pt['margin']:.2f}")
            if query_pt["margin"] < 0.45:
                st.warning("Indha car cluster frontier-la irukku — pakkathu segment pricing-um check pannikko.")
        else:
            st.caption(f"PCA Variance Explained: {explained:.1f}% • Tab 1-la predict pannina Selected Car pin inga varum.")

        st.plotly_chart(
            make_market_atlas_figure(plot_df, centroids_2d, query_pt=query_pt, show_hulls=show_hulls),
            use_container_width=True,
        )

        borderline = plot_df.nsmallest(10, "boundary_margin")[
            [c for c in ["brand", "model", "car_age", "mileage", "price", "segment_name", "boundary_margin"] if c in plot_df.columns]
        ]
        st.caption("Closest cars to a neighboring cluster boundary (sample)")
        st.dataframe(borderline, use_container_width=True, hide_index=True)
