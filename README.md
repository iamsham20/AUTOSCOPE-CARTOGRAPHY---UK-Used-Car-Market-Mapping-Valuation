# 🗺️ AutoScope Cartography — UK Used-Car Market Mapping & Valuation

An interactive **Streamlit** market intelligence dashboard for UK used-car resale valuation, deal verdicts, depreciation simulation, batch CSV scoring, and **PCA-2D cluster-boundary mapping** using Machine Learning.

---

## ✨ Key Features (6 Interactive Tabs)

1. **Price & Deal Verdict:** Predicts fair resale value with `±%` price bands, compares seller asking price (`Great Deal / Fair Market Value / Overpriced`), assigns a market segment, and recommends **matching cars** filtered by budget, fuel type, transmission, and an optional *Same Brand only* toggle.
2. **What-If & Compare:** Simulates 1–15 year depreciation curves and value retention (%) with adjustable annual mileage drift.
3. **Batch CSV Valuation:** Upload a CSV of car listings, score prices and segments in bulk, and export the results as a downloadable CSV.
4. **Model Diagnostics:** Displays regression/clustering model benchmarks and comparison metrics (reads from `reports/step10_11/model_comparison.csv` with a reference fallback).
5. **Profiles & Skewness:** Summarizes cluster profiles and feature skewness diagnostics across key numeric attributes.
6. **Market Atlas (Cartography):** Maps the 4 K-Means segments into 2D PCA space with convex-hull cluster boundaries, projected centroids, a live **Selected Car** pin, and boundary-margin alerts.

---

## 🧠 Architecture & Methodology

* **Regression Model:** `HistGradientBoostingRegressor` trained on `log1p(price)` with inverse transformation (`expm1`) for prediction.
* **Segmentation:** `K-Means (k=4)` clustering on standardized log-transformed features (`price`, `car_age`, `mileage`, `engineSize`, `mpg`, `tax`):
  * *Budget Daily Commuters*
  * *High-Mileage Value Cars*
  * *Modern Mid-Range Drivers*
  * *Executive / Performance*
* **Feature Engineering (`add_features`):** Computes `car_age`, `age_bucket`, `mileage_per_year`, `mpg_per_liter`, and `is_high_mileage` consistently across training and inference.
* **UI Theme:** Custom **Midnight Gold** glassmorphism theme with mesh-gradient background, hero banner, and styled Plotly visualizations.

---

## 📂 Repository Structure

```text
autoscope-cartography/
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
├── artifacts/
│   ├── autoscope_hgb_model.joblib
│   ├── autoscope_preprocessor.joblib
│   ├── seg_scaler.joblib
│   └── kmeans.joblib
└── reports/
    └── step10_11/
        ├── model_comparison.csv
        └── segment_profiles.csv

1. Clone the repository

git clone [https://github.com/](https://github.com/)<your-username>/autoscope-cartography.git
cd autoscope-cartography

2. Install dependencies

pip install -r requirements.txt

3. Run the app

streamlit run app.py

