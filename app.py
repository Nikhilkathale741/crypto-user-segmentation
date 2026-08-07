"""
Crypto Platform — Churn, CLV & Segmentation
=============================================
Executive-facing Streamlit dashboard. Only 3 things are shown to the user:
  1. Churn Prediction
  2. Customer Lifetime Value (CLV)
  3. User Segmentation (K-Means)

All EDA, cleaning, feature engineering, and scaling happen silently in the
backend (cached) and simply feed these three models.

Run locally:
    pip install -r requirements.txt
    streamlit run app.py
"""

import io

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score

st.set_page_config(page_title="Crypto Platform Intelligence", page_icon="🪙", layout="wide")

# ----------------------------------------------------------------------------
# Design system — brand colors, fonts, KPI cards, chart helpers
# ----------------------------------------------------------------------------
BRAND = {
    "primary": "#5B6EF5",
    "primary_dark": "#3B4CCB",
    "success": "#22C55E",
    "warning": "#F5A623",
    "danger": "#EF4444",
    "neutral": "#8B93A7",
    "bg_card": "#FFFFFF",
}
CHART_FONT = dict(family="Segoe UI, Helvetica, Arial, sans-serif", size=14, color="#1F2937")

st.markdown(
    """
    <style>
    .kpi-card {
        background: linear-gradient(135deg, #FFFFFF 0%, #F7F8FC 100%);
        border: 1px solid #E7E9F3;
        border-radius: 14px;
        padding: 18px 20px;
        box-shadow: 0 2px 10px rgba(30, 41, 59, 0.06);
        text-align: left;
    }
    .kpi-label { font-size: 13px; color: #6B7280; font-weight: 600; text-transform: uppercase; letter-spacing: 0.03em; }
    .kpi-value { font-size: 30px; font-weight: 700; color: #111827; margin-top: 4px; }
    .kpi-sub   { font-size: 13px; color: #9CA3AF; margin-top: 2px; }
    .section-note {
        background: #F5F6FB; border-left: 4px solid #5B6EF5; padding: 12px 16px;
        border-radius: 6px; font-size: 14.5px; color: #374151; margin: 10px 0 18px 0;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def kpi_row(items):
    """items: list of (label, value, sub) tuples"""
    cols = st.columns(len(items))
    for col, (label, value, sub) in zip(cols, items):
        col.markdown(
            f"""<div class="kpi-card">
                    <div class="kpi-label">{label}</div>
                    <div class="kpi-value">{value}</div>
                    <div class="kpi-sub">{sub or ''}</div>
                </div>""",
            unsafe_allow_html=True,
        )


def note(text):
    st.markdown(f'<div class="section-note">{text}</div>', unsafe_allow_html=True)


def donut_chart(labels, values, colors, title, center_text=""):
    fig = go.Figure(
        data=[go.Pie(
            labels=labels, values=values, hole=0.62,
            marker=dict(colors=colors, line=dict(color="white", width=3)),
            textinfo="percent", textfont=dict(size=14, color="white"),
            hovertemplate="<b>%{label}</b><br>%{value:,} users (%{percent})<extra></extra>",
            sort=False,
        )]
    )
    fig.update_layout(
        title=dict(text=title, font=dict(size=17, family=CHART_FONT["family"], color="#111827")),
        showlegend=True, legend=dict(orientation="h", yanchor="bottom", y=-0.15, x=0.15),
        font=CHART_FONT, margin=dict(t=60, b=40, l=10, r=10), height=380,
        annotations=[dict(text=center_text, x=0.5, y=0.5, font=dict(size=18, color="#111827"), showarrow=False)],
    )
    return fig


def hbar_chart(labels, values, title, colorscale="Blues", value_suffix="", value_prefix=""):
    fig = go.Figure(
        go.Bar(
            x=values, y=labels, orientation="h",
            marker=dict(color=values, colorscale=colorscale, line=dict(width=0)),
            text=[f"{value_prefix}{v:,.1f}{value_suffix}" for v in values],
            textposition="outside",
            hovertemplate="%{y}: %{x:,.2f}<extra></extra>",
        )
    )
    fig.update_layout(
        title=dict(text=title, font=dict(size=17, family=CHART_FONT["family"], color="#111827")),
        font=CHART_FONT, margin=dict(t=60, b=30, l=10, r=30), height=380,
        xaxis=dict(showgrid=True, gridcolor="#EEF0F6", zeroline=False),
        yaxis=dict(showgrid=False, autorange="reversed"),
        plot_bgcolor="white", paper_bgcolor="white",
    )
    return fig


def vbar_chart(labels, values, title, color, value_prefix="", value_suffix=""):
    fig = go.Figure(
        go.Bar(
            x=labels, y=values,
            marker=dict(color=color, line=dict(width=0)),
            text=[f"{value_prefix}{v:,.0f}{value_suffix}" for v in values],
            textposition="outside",
            hovertemplate="%{x}: %{y:,.2f}<extra></extra>",
        )
    )
    fig.update_layout(
        title=dict(text=title, font=dict(size=16, family=CHART_FONT["family"], color="#111827")),
        font=CHART_FONT, margin=dict(t=55, b=30, l=10, r=10), height=340,
        yaxis=dict(showgrid=True, gridcolor="#EEF0F6", zeroline=False),
        xaxis=dict(showgrid=False),
        plot_bgcolor="white", paper_bgcolor="white",
    )
    return fig


# ----------------------------------------------------------------------------
# Feature sets
# ----------------------------------------------------------------------------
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
    st.title("🚨 Churn Prediction")

    with st.spinner("Scoring users..."):
        churn_df, clf, acc, auc, importances = run_churn_model(fe)

    def risk_bucket(p):
        if p < 0.4:
            return "Low Risk"
        elif p < 0.7:
            return "Medium Risk"
        return "High Risk"

    churn_df["risk_level"] = churn_df["churn_probability"].apply(risk_bucket)
    risk_counts = churn_df["risk_level"].value_counts().reindex(["Low Risk", "Medium Risk", "High Risk"]).fillna(0)
    needs_attention_pct = (risk_counts["Medium Risk"] + risk_counts["High Risk"]) / len(churn_df) * 100

    kpi_row([
        ("Total Users", f"{len(churn_df):,}", None),
        ("Currently Inactive", f"{churn_df['churn_label'].sum():,}", f"{churn_df['churn_label'].mean()*100:.1f}% of users"),
        ("Need Attention", f"{needs_attention_pct:.1f}%", "Medium + High risk, still active"),
        ("Model Accuracy", f"{acc*100:.1f}%", f"AUC {auc:.2f}"),
    ])

    note(
        "A user counts as <b>inactive</b> once they've gone 30 days without a trade. The model "
        "learns each user's trading and deposit behavior and predicts how likely they are to go "
        "inactive — so currently-active users heading that way can be flagged early, not after "
        "the fact."
    )

    col1, col2 = st.columns([1, 1.1])
    with col1:
        fig = donut_chart(
            risk_counts.index.tolist(), risk_counts.values.tolist(),
            [BRAND["success"], BRAND["warning"], BRAND["danger"]],
            "Users by Churn Risk Level",
            center_text=f"{len(churn_df):,}<br>users",
        )
        st.plotly_chart(fig, use_container_width=True)
    with col2:
        top_drivers = importances.head(5).sort_values()
        pretty_labels = [FRIENDLY_NAMES.get(i, i) for i in top_drivers.index]
        fig = hbar_chart(pretty_labels, (top_drivers.values * 100).tolist(), "Top 5 Signals Behind Churn Risk", value_suffix="%")
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Active users at highest risk of going inactive")
    at_risk = churn_df[churn_df["churn_label"] == 0].sort_values("churn_probability", ascending=False).head(25)
    st.dataframe(
        at_risk[["user_id", "total_trades", "days_since_last_trade", "wallet_balance", "churn_probability", "risk_level"]],
        column_config={
            "user_id": "User ID",
            "total_trades": "Trades",
            "days_since_last_trade": "Days Since Last Trade",
            "wallet_balance": st.column_config.NumberColumn("Wallet Balance (₹)", format="₹%.0f"),
            "churn_probability": st.column_config.ProgressColumn("Churn Risk", min_value=0, max_value=1, format="%.0f%%"),
            "risk_level": "Risk Level",
        },
        hide_index=True, use_container_width=True,
    )

    st.download_button(
        "⬇️ Download churn scores (CSV)",
        churn_df[["user_id", "churn_label", "churn_probability", "risk_level"]].to_csv(index=False).encode(),
        "churn_scores.csv", "text/csv",
    )

# ----------------------------------------------------------------------------
# PAGE — CLV
# ----------------------------------------------------------------------------
elif page == "💰 Customer Lifetime Value (CLV)":
    st.title("💰 Customer Lifetime Value (CLV)")

    col1, col2 = st.columns(2)
    fee_rate = col1.slider("Platform fee rate (% of trading volume)", 0.01, 1.00, 0.10, 0.01) / 100
    projection_days = col2.slider("Projection horizon (days)", 30, 730, 365, 30)

    clv_df = compute_clv(fe, fee_rate, projection_days)
    total_clv = clv_df["predicted_clv"].sum()

    tier_order = ["No Activity", "Bronze", "Silver", "Gold", "VIP"]
    tier_counts = clv_df["clv_tier"].value_counts().reindex(tier_order).fillna(0)
    tier_revenue = clv_df.groupby("clv_tier")["predicted_clv"].sum().reindex(tier_order).fillna(0)
    vip_share = (tier_revenue["VIP"] / total_clv * 100) if total_clv > 0 else 0

    kpi_row([
        ("Total Projected Revenue", f"₹{total_clv:,.0f}", f"Over next {projection_days} days"),
        ("Avg. CLV / Active Trader", f"₹{clv_df.loc[clv_df['has_traded']==1, 'predicted_clv'].mean():,.0f}", None),
        ("VIP Tier Revenue Share", f"{vip_share:.1f}%", "of total projected revenue"),
        ("Zero-Value Users", f"{(clv_df['predicted_clv']==0).sum():,}", "no trading activity yet"),
    ])

    note(
        f"Each user's daily trading-volume rate is projected forward {projection_days} days, then "
        f"multiplied by an assumed {fee_rate*100:.2f}% platform fee to estimate future revenue. "
        "This is a directional ranking of user value, not a guaranteed revenue forecast."
    )

    col1, col2 = st.columns([1, 1.1])
    with col1:
        colors = ["#D1D5DB", "#CD9575", "#B0B7C6", "#F1C453", "#5B6EF5"]
        fig = donut_chart(
            tier_counts.index.tolist(), tier_counts.values.tolist(), colors,
            "Users by Value Tier", center_text=f"{len(clv_df):,}<br>users",
        )
        st.plotly_chart(fig, use_container_width=True)
    with col2:
        fig = hbar_chart(
            tier_revenue.index.tolist(), tier_revenue.values.tolist(),
            "Projected Revenue by Tier (₹)", colorscale="Purples", value_prefix="₹",
        )
        st.plotly_chart(fig, use_container_width=True)

    st.caption("The revenue chart is the key takeaway: it shows which tier actually drives the money — often a small share of users producing most of the value.")

    st.subheader("Top 25 users by projected CLV")
    top25 = clv_df.sort_values("predicted_clv", ascending=False).head(25)
    st.dataframe(
        top25[["user_id", "account_age_days", "total_volume", "wallet_balance", "clv_tier", "predicted_clv"]],
        column_config={
            "user_id": "User ID",
            "account_age_days": "Account Age (days)",
            "total_volume": st.column_config.NumberColumn("Trading Volume (₹)", format="₹%.0f"),
            "wallet_balance": st.column_config.NumberColumn("Wallet Balance (₹)", format="₹%.0f"),
            "clv_tier": "Tier",
            "predicted_clv": st.column_config.NumberColumn("Projected CLV (₹)", format="₹%.2f"),
        },
        hide_index=True, use_container_width=True,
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
    st.title("🧩 User Segmentation")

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

    largest_seg = cluster_summary["num_users"].idxmax()
    kpi_row([
        ("Total Users", f"{len(fe_c):,}", None),
        ("Segments Found", f"{k}", None),
        ("Largest Segment", f"Segment {largest_seg}", f"{cluster_summary.loc[largest_seg, 'pct_of_users']:.1f}% of users"),
        ("Highest-Value Segment", f"Segment {cluster_summary['avg_wallet_balance'].idxmax()}", "by avg. wallet balance"),
    ])

    counts = fe_c["cluster"].value_counts().sort_index()
    seg_colors = ["#5B6EF5", "#22C55E", "#F5A623", "#EF4444", "#8B5CF6", "#14B8A6", "#EC4899", "#84CC16"][:len(counts)]

    col1, col2 = st.columns([1, 1.1])
    with col1:
        fig = donut_chart(
            [f"Segment {c}" for c in counts.index], counts.values.tolist(), seg_colors,
            "Share of Users per Segment", center_text=f"{k}<br>segments",
        )
        st.plotly_chart(fig, use_container_width=True)
    with col2:
        fig = hbar_chart(
            [f"Segment {c}" for c in cluster_summary.index], cluster_summary["avg_wallet_balance"].tolist(),
            "Avg. Wallet Balance per Segment (₹)", colorscale="Blues", value_prefix="₹",
        )
        st.plotly_chart(fig, use_container_width=True)

    col3, col4 = st.columns(2)
    with col3:
        fig = vbar_chart(
            [f"Seg {c}" for c in cluster_summary.index], cluster_summary["avg_trades"].tolist(),
            "Avg. Number of Trades per Segment", "#66C2A5",
        )
        st.plotly_chart(fig, use_container_width=True)
    with col4:
        fig = vbar_chart(
            [f"Seg {c}" for c in cluster_summary.index], cluster_summary["avg_deposits"].tolist(),
            "Avg. Deposits per Segment (₹)", "#FC8D62", value_prefix="₹",
        )
        st.plotly_chart(fig, use_container_width=True)

    note(
        "<b>Reading the segments:</b> highest wallet balance + trades → <i>Power Traders / VIPs</i>. "
        "Days since last trade close to account age + near-zero deposits → <i>Dormant / Never Activated</i>. "
        "High deposits but low trades → <i>Funded but Not Trading Yet</i>."
    )

    st.subheader("Segment summary")
    st.dataframe(
        cluster_summary,
        column_config={
            "num_users": "Users",
            "avg_account_age": "Avg. Account Age (days)",
            "avg_trades": "Avg. Trades",
            "avg_trading_volume": st.column_config.NumberColumn("Avg. Volume (₹)", format="₹%.0f"),
            "avg_deposits": st.column_config.NumberColumn("Avg. Deposits (₹)", format="₹%.0f"),
            "avg_wallet_balance": st.column_config.NumberColumn("Avg. Wallet Balance (₹)", format="₹%.0f"),
            "avg_days_since_last_trade": "Avg. Days Since Last Trade",
            "pct_of_users": st.column_config.NumberColumn("% of Users", format="%.1f%%"),
        },
        use_container_width=True,
    )

    st.download_button(
        "⬇️ Download segment assignments (CSV)",
        fe_c[["user_id", "cluster"]].to_csv(index=False).encode(),
        "user_segments.csv", "text/csv",
    )
    buf = io.BytesIO()
    joblib.dump(kmeans_final, buf)
    st.download_button("⬇️ Download trained model (kmeans_model.pkl)", buf.getvalue(), "kmeans_model.pkl")

    # ------------------------------------------------------------------
    # Segment Deep-Dive — inspect one segment in isolation
    # ------------------------------------------------------------------
    st.markdown("---")
    st.header("🔍 Segment Deep-Dive")
    selected = st.selectbox(
        "Choose a segment to inspect",
        options=sorted(fe_c["cluster"].unique()),
        format_func=lambda c: f"Segment {c} ({cluster_summary.loc[c, 'num_users']:,} users)",
    )

    seg_df = fe_c[fe_c["cluster"] == selected].copy()
    seg_row = cluster_summary.loc[selected]
    overall_avg_wallet = fe_c["wallet_balance"].mean()
    overall_avg_trades = fe_c["total_trades"].mean()
    overall_avg_deposit = fe_c["total_deposit"].mean()
    overall_avg_recency = fe_c["days_since_last_trade"].mean()

    def pct_delta(seg_val, overall_val):
        if overall_val == 0:
            return "—"
        d = (seg_val - overall_val) / overall_val * 100
        return f"{d:+.0f}% vs. avg"

    kpi_row([
        ("Users in Segment", f"{seg_row['num_users']:,.0f}", f"{seg_row['pct_of_users']:.1f}% of all users"),
        ("Avg. Wallet Balance", f"₹{seg_row['avg_wallet_balance']:,.0f}", pct_delta(seg_row["avg_wallet_balance"], overall_avg_wallet)),
        ("Avg. Trades", f"{seg_row['avg_trades']:,.1f}", pct_delta(seg_row["avg_trades"], overall_avg_trades)),
        ("Avg. Days Since Last Trade", f"{seg_row['avg_days_since_last_trade']:,.0f}", pct_delta(seg_row["avg_days_since_last_trade"], overall_avg_recency)),
    ])

    col1, col2 = st.columns([1, 1.1])
    with col1:
        compare_labels = ["Wallet Balance", "Total Deposits", "Trading Volume"]
        seg_vals = [seg_row["avg_wallet_balance"], seg_row["avg_deposits"], seg_row["avg_trading_volume"]]
        overall_vals = [overall_avg_wallet, fe_c["total_deposit"].mean(), fe_c["total_volume"].mean()]
        fig = go.Figure()
        fig.add_trace(go.Bar(name=f"Segment {selected}", x=compare_labels, y=seg_vals, marker_color=BRAND["primary"]))
        fig.add_trace(go.Bar(name="All Users Avg.", x=compare_labels, y=overall_vals, marker_color=BRAND["neutral"]))
        fig.update_layout(
            title=dict(text=f"Segment {selected} vs. Overall Average (₹)", font=dict(size=16, family=CHART_FONT["family"], color="#111827")),
            barmode="group", font=CHART_FONT, height=360, margin=dict(t=55, b=30, l=10, r=10),
            plot_bgcolor="white", paper_bgcolor="white",
            yaxis=dict(showgrid=True, gridcolor="#EEF0F6"),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0.1),
        )
        st.plotly_chart(fig, use_container_width=True)
    with col2:
        activity_labels = ["Never Traded", "Has Traded"]
        activity_vals = [(seg_df["has_traded"] == 0).sum(), (seg_df["has_traded"] == 1).sum()]
        fig = donut_chart(
            activity_labels, activity_vals, [BRAND["neutral"], BRAND["primary"]],
            f"Activity Mix — Segment {selected}", center_text=f"{len(seg_df):,}<br>users",
        )
        st.plotly_chart(fig, use_container_width=True)

    st.subheader(f"Users in Segment {selected}")
    st.dataframe(
        seg_df[["user_id", "account_age_days", "total_trades", "total_deposit", "wallet_balance", "days_since_last_trade"]]
        .sort_values("wallet_balance", ascending=False)
        .head(50),
        column_config={
            "user_id": "User ID",
            "account_age_days": "Account Age (days)",
            "total_trades": "Trades",
            "total_deposit": st.column_config.NumberColumn("Total Deposited (₹)", format="₹%.0f"),
            "wallet_balance": st.column_config.NumberColumn("Wallet Balance (₹)", format="₹%.0f"),
            "days_since_last_trade": "Days Since Last Trade",
        },
        hide_index=True, use_container_width=True,
    )

    st.download_button(
        f"⬇️ Download Segment {selected} users (CSV)",
        seg_df.to_csv(index=False).encode(),
        f"segment_{selected}_users.csv", "text/csv",
    )