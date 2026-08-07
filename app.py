"""
Crypto Platform — Churn, CLV & Segmentation
=============================================
Product-facing Streamlit app. Only 3 things are shown to the user:
  1. Churn Prediction
  2. Customer Lifetime Value (CLV)
  3. User Segmentation (K-Means)

All EDA, cleaning, feature engineering, and scaling happen silently in the
backend (cached) and simply feed these three models — nothing about the
prep work is shown as a separate page.

Run locally:
    pip install -r requirements.txt
    streamlit run app.py
"""

import io

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score

st.set_page_config(page_title="Crypto Platform Intelligence", page_icon="🪙", layout="wide")
sns.set_theme(style="whitegrid")
plt.rcParams["figure.dpi"] = 120
CLUSTER_PALETTE = "Set2"

CLUSTER_FEATURES = [
    "account_age_days", "total_trades", "total_volume", "trading_days",
    "days_since_last_trade", "total_deposit", "deposit_count",
    "total_withdrawal", "withdrawal_count", "wallet_balance",
    "avg_trade_size", "trades_per_day", "activity_ratio",
]
LOG_COLS = [
    "total_trades", "total_volume", "trading_days", "total_deposit",
    "deposit_count", "total_withdrawal", "withdrawal_count",
    "wallet_balance", "avg_trade_size",
]
CHURN_FEATURES = [
    "total_trades", "total_volume", "trading_days",
    "total_deposit", "deposit_count", "total_withdrawal", "withdrawal_count",
    "wallet_balance", "avg_trade_size", "avg_deposit",
    "avg_withdrawal", "net_investment", "has_deposited",
]
FRIENDLY_NAMES = {
    "total_trades": "Number of Trades",
    "total_volume": "Trading Volume",
    "trading_days": "Days Active Trading",
    "total_deposit": "Total Deposited",
    "deposit_count": "Number of Deposits",
    "total_withdrawal": "Total Withdrawn",
    "withdrawal_count": "Number of Withdrawals",
    "wallet_balance": "Wallet Balance",
    "avg_trade_size": "Avg. Trade Size",
    "avg_deposit": "Avg. Deposit Size",
    "avg_withdrawal": "Avg. Withdrawal Size",
    "net_investment": "Net Money In (Deposits - Withdrawals)",
    "has_deposited": "Has Ever Deposited",
}

# ----------------------------------------------------------------------------
# BACKEND — all data prep, hidden from navigation
# ----------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_data(file_bytes: bytes) -> pd.DataFrame:
    return pd.read_csv(io.BytesIO(file_bytes))


@st.cache_data(show_spinner=False)
def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    fe = df.copy()
    fe["has_traded"] = (fe["total_trades"] > 0).astype(int)
    fe["has_deposited"] = (fe["total_deposit"] > 0).astype(int)
    fe["days_since_last_trade"] = fe["days_since_last_trade"].fillna(fe["account_age_days"])
    fe["avg_trade_size"] = np.where(fe["total_trades"] > 0, fe["total_volume"] / fe["total_trades"], 0)
    fe["net_investment"] = fe["total_deposit"] - fe["total_withdrawal"]
    fe["trades_per_day"] = np.where(fe["account_age_days"] > 0, fe["total_trades"] / fe["account_age_days"], 0)
    fe["avg_deposit"] = np.where(fe["deposit_count"] > 0, fe["total_deposit"] / fe["deposit_count"], 0)
    fe["avg_withdrawal"] = np.where(fe["withdrawal_count"] > 0, fe["total_withdrawal"] / fe["withdrawal_count"], 0)
    fe["activity_ratio"] = np.where(fe["account_age_days"] > 0, fe["trading_days"] / fe["account_age_days"], 0)
    return fe


@st.cache_data(show_spinner=False)
def scale_features(fe: pd.DataFrame):
    X = fe[CLUSTER_FEATURES].copy()
    for col in LOG_COLS:
        X[col] = np.log1p(X[col].clip(lower=0))
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    return X_scaled, scaler


@st.cache_data(show_spinner=False)
def pick_best_k(X_scaled: np.ndarray, k_min=2, k_max=8):
    best_k, best_score = k_min, -1
    for k in range(k_min, k_max + 1):
        labels = KMeans(n_clusters=k, random_state=42, n_init=10).fit_predict(X_scaled)
        score = silhouette_score(X_scaled, labels)
        if score > best_score:
            best_k, best_score = k, score
    return best_k


@st.cache_resource(show_spinner=False)
def run_segmentation(X_scaled: np.ndarray, k: int):
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = km.fit_predict(X_scaled)
    return km, labels


@st.cache_resource(show_spinner=False)
def run_churn_model(fe: pd.DataFrame):
    data = fe.copy()
    data["churn_label"] = (data["days_since_last_trade"] > 30).astype(int)
    X = data[CHURN_FEATURES]
    y = data["churn_label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )
    clf = RandomForestClassifier(n_estimators=300, max_depth=8, class_weight="balanced", random_state=42)
    clf.fit(X_train, y_train)

    test_pred = clf.predict(X_test)
    test_proba = clf.predict_proba(X_test)[:, 1]
    acc = accuracy_score(y_test, test_pred)
    auc = roc_auc_score(y_test, test_proba)

    data["churn_probability"] = clf.predict_proba(X)[:, 1]
    importances = pd.Series(clf.feature_importances_, index=CHURN_FEATURES).sort_values(ascending=False)
    return data, clf, acc, auc, importances


@st.cache_data(show_spinner=False)
def compute_clv(fe: pd.DataFrame, fee_rate: float, projection_days: int):
    data = fe.copy()
    safe_age = data["account_age_days"].clip(lower=1)
    volume_per_day = data["total_volume"] / safe_age
    data["historical_revenue"] = data["total_volume"] * fee_rate
    data["predicted_future_volume"] = volume_per_day * projection_days
    data["predicted_clv"] = data["predicted_future_volume"] * fee_rate

    def tier(v):
        if v <= 0:
            return "No Activity"
        return pd.qcut(
            data.loc[data["predicted_clv"] > 0, "predicted_clv"], 4, labels=["Bronze", "Silver", "Gold", "VIP"]
        )

    active_mask = data["predicted_clv"] > 0
    data["clv_tier"] = "No Activity"
    if active_mask.sum() >= 4:
        data.loc[active_mask, "clv_tier"] = pd.qcut(
            data.loc[active_mask, "predicted_clv"], 4, labels=["Bronze", "Silver", "Gold", "VIP"]
        )
    return data


# ----------------------------------------------------------------------------
# SIDEBAR — only 3 options
# ----------------------------------------------------------------------------
st.sidebar.title("🪙 Platform Intelligence")
uploaded = st.sidebar.file_uploader("Upload UserSummary1.csv", type=["csv"])

if uploaded is None:
    st.title("🪙 Crypto Platform Intelligence")
    st.info("👈 Upload `UserSummary1.csv` in the sidebar to begin.")
    st.stop()

df_raw = load_data(uploaded.getvalue())
fe = engineer_features(df_raw)
X_scaled, scaler = scale_features(fe)

page = st.sidebar.radio("Navigate", ["🚨 Churn Prediction", "💰 Customer Lifetime Value (CLV)", "🧩 User Segmentation"])
st.sidebar.markdown("---")
st.sidebar.caption(f"{len(fe):,} users • {fe['has_traded'].sum():,} have ever traded")

# ----------------------------------------------------------------------------
# PAGE — Churn Prediction
# ----------------------------------------------------------------------------
if page == "🚨 Churn Prediction":
    st.header("🚨 Churn Prediction")

    with st.spinner("Scoring users..."):
        churn_df, clf, acc, auc, importances = run_churn_model(fe)

    c1, c2, c3 = st.columns(3)
    c1.metric("Total Users", f"{len(churn_df):,}")
    c2.metric("Currently Inactive", f"{churn_df['churn_label'].sum():,}", f"{churn_df['churn_label'].mean()*100:.1f}%")
    c3.metric("Model Accuracy", f"{acc*100:.1f}%")

    st.caption(
        "A user counts as **inactive** once they've gone 30 days without a trade. The model "
        "looks at each user's trading and deposit behavior and predicts how likely they are to "
        "go inactive — so we can flag currently-active users heading that way early, not just "
        "after the fact."
    )

    # --- Simple 3-bucket risk levels instead of a raw probability histogram ---
    def risk_bucket(p):
        if p < 0.4:
            return "Low Risk"
        elif p < 0.7:
            return "Medium Risk"
        return "High Risk"

    churn_df["risk_level"] = churn_df["churn_probability"].apply(risk_bucket)
    risk_counts = churn_df["risk_level"].value_counts().reindex(["Low Risk", "Medium Risk", "High Risk"]).fillna(0)

    col1, col2 = st.columns(2)
    with col1:
        fig, ax = plt.subplots(figsize=(6, 6))
        colors = ["#2ECC71", "#F1C40F", "#E74C3C"]
        ax.pie(risk_counts.values, labels=risk_counts.index, autopct="%1.0f%%",
               colors=colors, startangle=90, wedgeprops={"edgecolor": "white", "linewidth": 2})
        ax.set_title("Users by Churn Risk Level")
        st.pyplot(fig)
    with col2:
        top_drivers = importances.head(5).sort_values()
        top_drivers.index = [FRIENDLY_NAMES.get(i, i) for i in top_drivers.index]
        fig, ax = plt.subplots(figsize=(6, 6))
        ax.barh(top_drivers.index, top_drivers.values, color="#4C5FA6")
        ax.set_title("Top 5 Signals Behind Churn Risk")
        ax.set_xlabel("Relative Importance")
        st.pyplot(fig)

    st.subheader("Active users at highest risk of going inactive")
    at_risk = churn_df[churn_df["churn_label"] == 0].sort_values("churn_probability", ascending=False)
    display_df = at_risk[["user_id", "total_trades", "days_since_last_trade", "wallet_balance", "risk_level"]].head(25)
    st.dataframe(display_df)

    st.download_button(
        "⬇️ Download churn scores (CSV)",
        churn_df[["user_id", "churn_label", "churn_probability"]].to_csv(index=False).encode(),
        "churn_scores.csv", "text/csv",
    )

# ----------------------------------------------------------------------------
# PAGE — CLV
# ----------------------------------------------------------------------------
elif page == "💰 Customer Lifetime Value (CLV)":
    st.header("💰 Customer Lifetime Value (CLV)")

    col1, col2 = st.columns(2)
    fee_rate = col1.slider("Platform fee rate (% of trading volume)", 0.01, 1.00, 0.10, 0.01) / 100
    projection_days = col2.slider("Projection horizon (days)", 30, 730, 365, 30)

    clv_df = compute_clv(fe, fee_rate, projection_days)

    total_clv = clv_df["predicted_clv"].sum()
    c1, c2, c3 = st.columns(3)
    c1.metric("Total projected CLV (all users)", f"₹{total_clv:,.0f}")
    c2.metric("Avg CLV per active trader", f"₹{clv_df.loc[clv_df['has_traded']==1, 'predicted_clv'].mean():,.2f}")
    c3.metric("Users with ₹0 projected CLV", f"{(clv_df['predicted_clv']==0).sum():,}")

    st.caption(
        f"**How this is calculated:** each user's daily trading volume rate "
        f"(`total_volume / account_age_days`) is projected forward {projection_days} days, then "
        f"multiplied by an assumed {fee_rate*100:.2f}% platform fee to estimate future revenue. "
        "This is a simple extrapolation, not a formal survival/retention model — treat it as a "
        "directional ranking of user value, not a guaranteed revenue forecast."
    )

    st.subheader("Top 25 users by projected CLV")
    st.dataframe(
        clv_df.sort_values("predicted_clv", ascending=False)[
            ["user_id", "account_age_days", "total_volume", "wallet_balance", "clv_tier", "predicted_clv"]
        ].head(25).style.format({"predicted_clv": "₹{:,.2f}", "total_volume": "{:,.0f}"})
    )

    tier_order = ["No Activity", "Bronze", "Silver", "Gold", "VIP"]
    tier_counts = clv_df["clv_tier"].value_counts().reindex(tier_order).fillna(0)
    tier_revenue = clv_df.groupby("clv_tier")["predicted_clv"].sum().reindex(tier_order).fillna(0)

    col1, col2 = st.columns(2)
    with col1:
        fig, ax = plt.subplots(figsize=(6, 6))
        ax.pie(tier_counts.values, labels=tier_counts.index, autopct="%1.0f%%",
               colors=sns.color_palette("crest", len(tier_counts)), startangle=90,
               wedgeprops={"edgecolor": "white", "linewidth": 2})
        ax.set_title("Users by Value Tier")
        st.pyplot(fig)
    with col2:
        fig, ax = plt.subplots(figsize=(6, 6))
        ax.bar(tier_revenue.index.astype(str), tier_revenue.values, color=sns.color_palette("crest", len(tier_revenue)))
        ax.set_title("Projected Revenue by Tier (₹)")
        ax.set_ylabel("Projected Revenue (₹)")
        plt.xticks(rotation=15)
        st.pyplot(fig)
    st.caption(
        "The revenue chart is the key takeaway: it shows which tier actually drives the money, "
        "which is often a small share of users producing most of the value."
    )

    st.download_button(
        "⬇️ Download CLV scores (CSV)",
        clv_df[["user_id", "predicted_clv", "clv_tier"]].to_csv(index=False).encode(),
        "clv_scores.csv", "text/csv",
    )

# ----------------------------------------------------------------------------
# PAGE — User Segmentation
# ----------------------------------------------------------------------------
elif page == "🧩 User Segmentation":
    st.header("🧩 User Segmentation")

    with st.spinner("Finding optimal segments..."):
        best_k = pick_best_k(X_scaled)

    k = st.slider("Number of segments", 2, 8, best_k)
    kmeans_final, labels = run_segmentation(X_scaled, k)
    fe_c = fe.copy()
    fe_c["cluster"] = labels

    cluster_summary = fe_c.groupby("cluster").agg(
        num_users=("user_id", "count"),
        avg_account_age=("account_age_days", "mean"),
        avg_trades=("total_trades", "mean"),
        avg_trading_volume=("total_volume", "mean"),
        avg_deposits=("total_deposit", "mean"),
        avg_wallet_balance=("wallet_balance", "mean"),
        avg_days_since_last_trade=("days_since_last_trade", "mean"),
    ).round(2)
    cluster_summary["pct_of_users"] = (cluster_summary["num_users"] / len(fe_c) * 100).round(1)
    st.dataframe(cluster_summary)

    counts = fe_c["cluster"].value_counts().sort_index()

    col1, col2 = st.columns(2)
    with col1:
        fig, ax = plt.subplots(figsize=(6, 6))
        ax.pie(counts.values, labels=[f"Segment {c}" for c in counts.index], autopct="%1.0f%%",
               colors=sns.color_palette(CLUSTER_PALETTE, len(counts)), startangle=90,
               wedgeprops={"edgecolor": "white", "linewidth": 2})
        ax.set_title("Share of Users per Segment")
        st.pyplot(fig)
    with col2:
        fig, ax = plt.subplots(figsize=(6, 6))
        ax.bar([f"Segment {c}" for c in cluster_summary.index], cluster_summary["avg_wallet_balance"],
               color=sns.color_palette(CLUSTER_PALETTE, len(cluster_summary)))
        ax.set_title("Avg. Wallet Balance per Segment")
        ax.set_ylabel("Avg. Wallet Balance (₹)")
        st.pyplot(fig)

    col3, col4 = st.columns(2)
    with col3:
        fig, ax = plt.subplots(figsize=(6, 5))
        ax.bar([f"Segment {c}" for c in cluster_summary.index], cluster_summary["avg_trades"], color="#66C2A5")
        ax.set_title("Avg. Number of Trades per Segment")
        st.pyplot(fig)
    with col4:
        fig, ax = plt.subplots(figsize=(6, 5))
        ax.bar([f"Segment {c}" for c in cluster_summary.index], cluster_summary["avg_deposits"], color="#FC8D62")
        ax.set_title("Avg. Deposits (₹) per Segment")
        st.pyplot(fig)

    st.info(
        "**Reading the segments:** highest wallet balance + trades → *Power Traders / VIPs*. "
        "`days_since_last_trade` ≈ `account_age` + near-zero deposits → *Dormant / Never Activated*. "
        "High deposits but low trades → *Funded but Not Trading Yet*."
    )

    st.download_button(
        "⬇️ Download segment assignments (CSV)",
        fe_c[["user_id", "cluster"]].to_csv(index=False).encode(),
        "user_segments.csv", "text/csv",
    )
    buf = io.BytesIO()
    joblib.dump(kmeans_final, buf)
    st.download_button("⬇️ Download trained model (kmeans_model.pkl)", buf.getvalue(), "kmeans_model.pkl")