🗺️ AutoScope Cartography — UK Used-Car Market Mapping & Valuation

An interactive Streamlit dashboard for UK used-car resale valuation, deal verdicts, depreciation simulation, batch CSV scoring, matching car discovery, and PCA-2D cluster-boundary mapping using Machine Learning.

🔗 Live Demo: https://autoscope-cartography---uk-used-car-market-mapping-valuation-y.streamlit.app/

----------------------------------------------------------------------------------------------------------------------

📌 Project Description

AutoScope Cartography evaluates UK used-car resale prices and segments using a trained regression model and clustering pipeline:

Resale Valuation & Deal Verdicts: Estimates fair price with ±% bands, compares seller asking prices, assigns a cluster segment, and lists matching cars from Autoscope_Cleaned.csv.

What-If Depreciation & Retention: Simulates 1–15 year depreciation curves and value retention (%) with adjustable annual mileage.

Batch CSV Scoring: Scores uploaded car CSV files in bulk and exports predictions.

Market Atlas: Maps K-Means clusters into 2D PCA space with optional convex-hull boundaries, centroids, and a live Selected Car pin.

----------------------------------------------------------------------------------------------------------------------------

✨ Key Features (6 Interactive Tabs)

Price & Deal Verdict: Price prediction, deal verdict, segment info, and matching cars table.

What-If & Compare: 1–15 year depreciation and retention charts.

Batch CSV Valuation: Bulk CSV upload, scoring, and download.

Model Diagnostics: Benchmark view with built-in reference fallback.

Profiles & Skewness: Feature skewness diagnostics.

Market Atlas: 2D PCA cluster map, centroids, convex hulls, and selected-car pin.

-----------------------------------------------------------------------------------------------------------------------------

🧠 Architecture & Fixes

Models: HistGradientBoostingRegressor (autoscope_hgb_model.joblib), autoscope_preprocessor.joblib, seg_scaler.joblib, and kmeans.joblib (k=4).

Dataset: Autoscope_Cleaned.csv (106,264 rows, 6.42 MB) at repository root.

Deployment Updates:

base.py compatibility shim for unpickling artifacts.

plotly.graph_objects charts to avoid plotly.express circular imports.

Path updates so Autoscope_Cleaned.csv loads on Streamlit Community Cloud.

--------------------------------------------------------------------------------------------------------------------

📂 Repository Structure

autoscope-cartography/
├── app.py
├── base.py
├── Autoscope_Cleaned.csv
├── requirements.txt
├── README.md
├── Data cleaning.ipynb
├── Data Preprocessing.ipynb
├── Modeling.ipynb
├── Clustering.ipynb
└── artifacts/
    ├── autoscope_hgb_model.joblib
    ├── autoscope_preprocessor.joblib
    ├── kmeans.joblib
    └── seg_scaler.joblib

----------------------------------------------------------------------------------------------------------------
🚀 Steps to Run This Project Locally

Clone the repository and open the project folder:

git clone https://github.com/<your-username>/autoscope-cartography.git
cd autoscope-cartography


Create and activate a virtual environment:

python -m venv .venv
# Windows (PowerShell)
.\.venv\Scripts\Activate.ps1
# macOS / Linux
source .venv/bin/activate


Install required dependencies:

pip install -r requirements.txt


Confirm required files are present:

app.py, base.py, Autoscope_Cleaned.csv, requirements.txt

artifacts/ folder with all 4 .joblib files

Start the Streamlit app:

streamlit run app.py


Open in browser & verify:
Visit the local URL shown in the terminal (usually http://localhost:8501).
Check Tab 1 (Matching Cars) and Tab 6 (Market Atlas) to confirm the dataset loads without errors.


---------------------------------------------------------------------------------------------------------------------

☁️ Streamlit Community Cloud
Keep app.py, base.py, Autoscope_Cleaned.csv, requirements.txt, and artifacts/ in the repository.
Set Main file path to app.py on Streamlit Community Cloud.
After pushing updates, open Manage app → ⋮ → Reboot app.
