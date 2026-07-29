# Crypto User Segmentation — Streamlit App

An interactive front-end version of the notebook, with a "What is this / why / formula"
explainer on every page — not just charts.

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

Then open the local URL it prints (usually http://localhost:8501), and upload
`UserSummary1.csv` in the sidebar.

## Deploy for free (Streamlit Community Cloud)

1. Create a public GitHub repo containing `app.py` and `requirements.txt` (and this README).
2. Go to https://share.streamlit.io → "New app" → select the repo/branch/`app.py`.
3. Click Deploy. You'll get a shareable `https://<name>.streamlit.app` URL.
4. Anyone with the link can upload their own CSV (same schema) and use the app — no local
   Python setup needed on their end.

## What "joblib" actually does here

`joblib` isn't a hosting platform — it's the library used inside `app.py` (page 16, Export) to
serialize the trained K-Means model (`kmeans_model.pkl`) and the fitted `StandardScaler`
(`scaler.pkl`) so you can download them and reuse the exact same model later (e.g. to score new
users without retraining), or load them into another app/service.

## App structure

Sixteen pages, navigable from the sidebar, mirroring the notebook:
1. Dataset Overview
2. Statistical Summary
3. Distributions & Outliers
4. Correlation Analysis
5. Feature Engineering
6. Feature Scaling
7. Optimal K (Elbow & Silhouette)
8. K-Means Clustering
9. Cluster Analysis & Visuals
10. Business Insights
11. RFM Scoring
12. Activation Funnel
13. Anomaly Detection (Isolation Forest)
14. Active-Trader Sub-Clustering
15. Signup Cohort Trend
16. Export (download processed CSVs + the trained model)

Every technical section (Elbow Method, Silhouette Score, PCA, StandardScaler, Isolation Forest,
RFM, Pearson correlation) has a "📘 What is X?" expander with the underlying formula and why it's
used for this specific dataset.
