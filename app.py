"""
Crypto Platform User Segmentation — Streamlit App
==================================================
An interactive, educational front-end for the EDA + Feature Engineering +
K-Means clustering + bonus analyses performed on live crypto-platform user data.

Every section explains WHAT the chart/technique is, WHY it's used here, and
the FORMULA/MATH behind it — not just the output.

Run locally:
    pip install -r requirements.txt
    streamlit run app.py

Deploy free on Streamlit Community Cloud:
    1. Push this folder (app.py + requirements.txt) to a public GitHub repo.
    2. Go to https://share.streamlit.io -> "New app" -> point at the repo.
    3. Done — you get a shareable URL.
"""

import io
from math import pi

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

# ----------------------------------------------------------------------------
# Page config & global styling
# ----------------------------------------------------------------------------
st.set_page_config(
    page_title="Crypto User Segmentation",
    page_icon="🪙",
    layout="wide",
    initial_sidebar_state="expanded",
)

sns.set_theme(style="whitegrid")
plt.rcParams["figure.dpi"] = 120
PALETTE = "viridis"
CLUSTER_PALETTE = "Set2"

NUMERIC_COLS = [
    "account_age_days", "total_trades", "total_volume", "trading_days",
    "days_since_last_trade", "total_deposit", "deposit_count",
    "total_withdrawal", "withdrawal_count", "wallet_balance",
]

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


# ----------------------------------------------------------------------------
# Cached data pipeline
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
    fe["deposit_withdrawal_ratio"] = np.where(
        fe["total_withdrawal"] > 0, fe["total_deposit"] / fe["total_withdrawal"], fe["total_deposit"]
    )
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
def compute_elbow_silhouette(X_scaled: np.ndarray, k_min=2, k_max=10):
    k_range = list(range(k_min, k_max + 1))
    inertias, sil_scores = [], []
    for k in k_range:
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = km.fit_predict(X_scaled)
        inertias.append(km.inertia_)
        sil_scores.append(silhouette_score(X_scaled, labels))
    return k_range, inertias, sil_scores


@st.cache_resource(show_spinner=False)
def train_kmeans(X_scaled: np.ndarray, k: int):
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = km.fit_predict(X_scaled)
    return km, labels


# ----------------------------------------------------------------------------
# Sidebar — data source + navigation
# ----------------------------------------------------------------------------
st.sidebar.title("🪙 Crypto User Segmentation")
uploaded = st.sidebar.file_uploader("Upload UserSummary1.csv", type=["csv"])

if uploaded is None:
    st.title("🪙 Crypto Platform User Segmentation")
    st.info("👈 Upload `UserSummary1.csv` in the sidebar to begin.")
    st.markdown(
        """
        This app walks through a full user-behavior analysis of a live crypto trading
        platform: EDA, feature engineering, K-Means clustering, and several bonus models
        (RFM scoring, activation funnel, anomaly detection). Every page explains **what**
        the technique is, **why** it's used here, and the **formula** behind it — not just
        the chart.
        """
    )
    st.stop()

df_raw = load_data(uploaded.getvalue())
fe = engineer_features(df_raw)
X_scaled, scaler = scale_features(fe)

PAGES = [
    "1. Dataset Overview",
    "2. Statistical Summary",
    "3. Distributions & Outliers",
    "4. Correlation Analysis",
    "5. Feature Engineering",
    "6. Feature Scaling",
    "7. Optimal K (Elbow & Silhouette)",
    "8. K-Means Clustering",
    "9. Cluster Analysis & Visuals",
    "10. Business Insights",
    "11. RFM Scoring",
    "12. Activation Funnel",
    "13. Anomaly Detection",
    "14. Active-Trader Sub-Clustering",
    "15. Signup Cohort Trend",
    "16. Export",
]
page = st.sidebar.radio("Navigate", PAGES)

st.sidebar.markdown("---")
st.sidebar.caption(f"{len(fe):,} users • {fe['has_traded'].sum():,} have ever traded")


def explain(title: str, body: str):
    with st.expander(f"📘 What is {title}? (click to expand)", expanded=False):
        st.markdown(body)


# ----------------------------------------------------------------------------
# PAGE 1 — Dataset Overview
# ----------------------------------------------------------------------------
if page == PAGES[0]:
    st.header("1. Dataset Overview")
    st.markdown(
        "Before touching the data with any model, we check its basic shape and health. "
        "This catches load errors, duplicate accounts, and tells us whether missing values "
        "are a data-quality bug or a real business signal."
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Rows", f"{df_raw.shape[0]:,}")
    c2.metric("Columns", df_raw.shape[1])
    c3.metric("Duplicate user_ids", int(df_raw["user_id"].duplicated().sum()))
    c4.metric("Fully duplicate rows", int(df_raw.duplicated().sum()))

    st.subheader("Data types")
    st.dataframe(df_raw.dtypes.astype(str).rename("dtype"))

    st.subheader("Missing values")
    missing = df_raw.isnull().sum()
    missing_pct = (missing / len(df_raw) * 100).round(2)
    missing_df = pd.DataFrame({"missing_count": missing, "missing_pct": missing_pct})
    missing_df = missing_df[missing_df["missing_count"] > 0].sort_values("missing_count", ascending=False)
    st.dataframe(missing_df)

    fig, ax = plt.subplots(figsize=(9, 5))
    sns.heatmap(df_raw.isnull(), cbar=False, cmap="rocket_r", yticklabels=False, ax=ax)
    ax.set_title("Missing Value Heatmap")
    plt.xticks(rotation=45, ha="right")
    st.pyplot(fig)

    st.success(
        f"**Interpretation:** `last_trade_date` / `days_since_last_trade` are missing for "
        f"{fe['has_traded'].eq(0).sum():,} of {len(fe):,} users ({fe['has_traded'].eq(0).mean()*100:.1f}%) "
        "— purely because those users have never placed a trade. Every other column is fully "
        "populated, so there's no genuine data-quality issue to clean up here."
    )

# ----------------------------------------------------------------------------
# PAGE 2 — Statistical Summary
# ----------------------------------------------------------------------------
elif page == PAGES[1]:
    st.header("2. Statistical Summary")
    explain(
        "descriptive statistics",
        r"""
Descriptive statistics summarize a column's distribution with a handful of numbers instead
of scrolling through thousands of rows:

- **Mean** $\bar{x} = \frac{1}{n}\sum_{i=1}^n x_i$ — the average.
- **Median** — the middle value when sorted; more robust to outliers than the mean.
- **Standard deviation** $s = \sqrt{\frac{1}{n-1}\sum_{i=1}^n (x_i - \bar{x})^2}$ — how spread out
  values are around the mean.
- **Quartiles (25%, 50%, 75%)** — the values below which 25%, 50%, 75% of the data falls.

**Why it matters here:** a huge gap between the mean and median (mean >> median) is a classic
sign of right-skew — exactly what we expect from trading/deposit data with a few whales and many
zero-activity users.
        """,
    )
    stats = fe[NUMERIC_COLS].describe().T
    stats["median"] = fe[NUMERIC_COLS].median()
    stats = stats[["count", "mean", "median", "std", "min", "25%", "50%", "75%", "max"]]
    st.dataframe(stats.style.format("{:,.2f}"))

    skew_col = st.selectbox("Compare mean vs. median for:", NUMERIC_COLS, index=NUMERIC_COLS.index("total_volume"))
    m, med = fe[skew_col].mean(), fe[skew_col].median()
    st.metric(f"Mean vs Median — {skew_col}", f"{m:,.2f}", f"median = {med:,.2f}")
    st.caption(
        "Mean far above median ⇒ right-skewed (a few very large values pull the average up)."
        if m > med * 2 else "Mean and median are relatively close — distribution is more symmetric."
    )

# ----------------------------------------------------------------------------
# PAGE 3 — Distributions & Outliers
# ----------------------------------------------------------------------------
elif page == PAGES[2]:
    st.header("3. Distributions & Outliers")
    explain(
        "histograms, KDE plots, and boxplots",
        r"""
- **Histogram** — bins values into ranges and counts how many rows fall in each bin. Shows the
  overall *shape* of a distribution (skewed? multi-modal? spike at zero?).
- **KDE (Kernel Density Estimate)** — a smoothed version of a histogram; instead of hard bins,
  it estimates a continuous probability curve, making skew/shape easier to read at a glance.
- **Boxplot** — draws the 25th percentile (Q1), median, 75th percentile (Q3) as a box, with
  "whiskers" out to $Q1 - 1.5 \times IQR$ and $Q3 + 1.5 \times IQR$, where
  $IQR = Q3 - Q1$. Any point beyond the whiskers is flagged as a statistical **outlier**.

**Why it matters here:** these three views together are how we discovered that most monetary/
activity columns are heavily zero-inflated and right-skewed — which directly drove the decision
to log-transform before scaling (see Section 6).
        """,
    )
    feat = st.selectbox("Feature to inspect", NUMERIC_COLS, index=NUMERIC_COLS.index("total_volume"))
    log_view = st.checkbox("Apply log1p transform for viewing", value=True)
    series = np.log1p(fe[feat].clip(lower=0)) if log_view else fe[feat]

    col1, col2 = st.columns(2)
    with col1:
        fig, ax = plt.subplots(figsize=(6, 4.5))
        sns.histplot(series, bins=40, kde=True, ax=ax, color=sns.color_palette(PALETTE, 6)[1])
        ax.set_title(f"Histogram — {feat}" + (" (log1p)" if log_view else ""))
        st.pyplot(fig)
    with col2:
        fig, ax = plt.subplots(figsize=(6, 4.5))
        sns.boxplot(y=series, ax=ax, color=sns.color_palette(PALETTE, 6)[3])
        ax.set_title(f"Boxplot — {feat}" + (" (log1p)" if log_view else ""))
        st.pyplot(fig)

    q1, q3 = fe[feat].quantile([0.25, 0.75])
    iqr = q3 - q1
    n_outliers = ((fe[feat] < q1 - 1.5 * iqr) | (fe[feat] > q3 + 1.5 * iqr)).sum()
    st.info(f"**IQR outlier rule** flags **{n_outliers:,}** users ({n_outliers/len(fe)*100:.1f}%) as outliers on `{feat}`.")

# ----------------------------------------------------------------------------
# PAGE 4 — Correlation Analysis
# ----------------------------------------------------------------------------
elif page == PAGES[3]:
    st.header("4. Correlation Analysis")
    explain(
        "Pearson correlation",
        r"""
Pearson correlation measures the strength and direction of a **linear** relationship between two
numeric variables:

$$r = \frac{\sum_i (x_i - \bar{x})(y_i - \bar{y})}{\sqrt{\sum_i (x_i-\bar{x})^2}\sqrt{\sum_i (y_i-\bar{y})^2}}$$

$r$ ranges from $-1$ (perfect inverse relationship) to $+1$ (perfect direct relationship); $0$ means
no linear relationship.

**Why it matters here:** highly correlated features (e.g. `total_trades` and `trading_days`) carry
overlapping information — useful to know before clustering, since redundant features can silently
over-weight one underlying signal.
        """,
    )
    corr = fe[NUMERIC_COLS].corr(method="pearson")
    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, square=True, linewidths=0.5, ax=ax)
    ax.set_title("Correlation Heatmap (Pearson)")
    st.pyplot(fig)

    strongest = corr.where(~np.eye(len(corr), dtype=bool)).abs().unstack().sort_values(ascending=False).head(5)
    st.markdown("**Strongest relationships:**")
    for (a, b), v in strongest.items():
        st.write(f"- `{a}` ↔ `{b}`: r = {corr.loc[a,b]:.2f}")

# ----------------------------------------------------------------------------
# PAGE 5 — Feature Engineering
# ----------------------------------------------------------------------------
elif page == PAGES[4]:
    st.header("5. Feature Engineering")
    explain(
        "these engineered features",
        r"""
Raw columns describe totals; engineered features describe **behavior per unit**, which is what
actually separates user types:

- **Average Trade Size** $= \dfrac{\text{total\_volume}}{\text{total\_trades}}$ — big-ticket
  trader vs. many-small-trades trader.
- **Net Investment** $= \text{total\_deposit} - \text{total\_withdrawal}$ — is the user net
  funding the platform or net cashing out?
- **Trades per Day** $= \dfrac{\text{total\_trades}}{\text{account\_age\_days}}$ — trading habit
  intensity, normalized for how long they've had an account.
- **Average Deposit** $= \dfrac{\text{total\_deposit}}{\text{deposit\_count}}$ — typical deposit
  size.
- **Activity Ratio** $= \dfrac{\text{trading\_days}}{\text{account\_age\_days}}$ — what fraction
  of the time since signup the user has actually been active.

All ratios use `np.where` guards to avoid divide-by-zero for users with 0 trades/deposits.
        """,
    )
    eng_features = ["avg_trade_size", "net_investment", "trades_per_day", "avg_deposit", "activity_ratio"]
    st.dataframe(fe[["user_id"] + eng_features].head(20))

    feat = st.selectbox("Visualize distribution of:", eng_features)
    plot_df = fe[fe["has_traded"] == 1] if feat in ["avg_trade_size", "trades_per_day", "activity_ratio"] else fe
    fig, ax = plt.subplots(figsize=(9, 4.5))
    sns.histplot(plot_df[feat], bins=40, kde=True, ax=ax, color=sns.color_palette("mako", 5)[2])
    ax.set_title(f"Distribution of {feat}" + (" (active traders only)" if plot_df is not fe else ""))
    st.pyplot(fig)

# ----------------------------------------------------------------------------
# PAGE 6 — Feature Scaling
# ----------------------------------------------------------------------------
elif page == PAGES[5]:
    st.header("6. Feature Scaling")
    explain(
        "log1p transform + StandardScaler",
        r"""
K-Means measures distance between users using **Euclidean distance**. If one feature (e.g.
`total_volume`, ranging into the millions) is on a much bigger numeric scale than another (e.g.
`withdrawal_count`, 0-16), it will completely dominate the distance calculation regardless of
its actual business importance.

**Step 1 — log1p transform** (for skewed count/money columns only):
$$x' = \ln(1 + x)$$
Compresses extreme values (whales) while preserving order and staying defined at $x=0$.

**Step 2 — StandardScaler** (z-score, applied to every clustering feature):
$$z = \frac{x - \mu}{\sigma}$$
Centers each feature at mean 0 with standard deviation 1, so every feature contributes roughly
equally to distance calculations.
        """,
    )
    feat = st.selectbox(
        "Compare raw vs. scaled:",
        [c for c in CLUSTER_FEATURES],
        index=CLUSTER_FEATURES.index("total_volume"),
    )
    idx = CLUSTER_FEATURES.index(feat)
    col1, col2 = st.columns(2)
    with col1:
        fig, ax = plt.subplots(figsize=(6, 4.5))
        sns.boxplot(y=fe[feat], ax=ax, color="#66C2A5")
        ax.set_title(f"Raw — {feat}")
        st.pyplot(fig)
    with col2:
        fig, ax = plt.subplots(figsize=(6, 4.5))
        sns.boxplot(y=X_scaled[:, idx], ax=ax, color="#FC8D62")
        ax.axhline(0, color="black", linestyle="--", linewidth=0.8)
        ax.set_title(f"Scaled — {feat} (mean≈0, std≈1)")
        st.pyplot(fig)

# ----------------------------------------------------------------------------
# PAGE 7 — Optimal K
# ----------------------------------------------------------------------------
elif page == PAGES[6]:
    st.header("7. Finding the Optimal Number of Clusters (K)")

    explain(
        "the Elbow Method",
        r"""
K-Means minimizes **inertia** (a.k.a. Within-Cluster Sum of Squares, WCSS) — the total squared
distance from every point to its assigned cluster's centroid:

$$\text{Inertia} = \sum_{j=1}^{K}\sum_{x_i \in C_j} \lVert x_i - \mu_j \rVert^2$$

Inertia always decreases as K increases (more clusters = tighter fits), so we can't just pick the
K with lowest inertia — we'd end up with one cluster per user. Instead we plot inertia against K
and look for the **"elbow"**: the point where adding another cluster stops meaningfully reducing
inertia. That point is a good trade-off between model simplicity and fit quality.
        """,
    )
    explain(
        "the Silhouette Score",
        r"""
For each point $i$, let:
- $a(i)$ = average distance to other points in its **own** cluster (cohesion)
- $b(i)$ = average distance to points in the **nearest other** cluster (separation)

$$s(i) = \frac{b(i) - a(i)}{\max(a(i), b(i))}, \qquad s(i) \in [-1, 1]$$

Averaged over all points, this tells us how well-separated and internally consistent the clusters
are. **Higher is better.** Values near 0 mean clusters overlap; negative values mean many points
are probably in the wrong cluster.
        """,
    )

    k_min, k_max = st.slider("K range to test", 2, 12, (2, 10))
    with st.spinner("Training K-Means for each K in range..."):
        k_range, inertias, sil_scores = compute_elbow_silhouette(X_scaled, k_min, k_max)

    col1, col2 = st.columns(2)
    with col1:
        fig, ax = plt.subplots(figsize=(6, 4.5))
        ax.plot(k_range, inertias, marker="o", color="#2C7FB8")
        ax.set_title("Elbow Method")
        ax.set_xlabel("K")
        ax.set_ylabel("Inertia (WCSS)")
        st.pyplot(fig)
    with col2:
        fig, ax = plt.subplots(figsize=(6, 4.5))
        ax.plot(k_range, sil_scores, marker="o", color="#D95F02")
        ax.set_title("Silhouette Score")
        ax.set_xlabel("K")
        ax.set_ylabel("Avg. Silhouette Score")
        st.pyplot(fig)

    best_k = k_range[int(np.argmax(sil_scores))]
    st.success(f"Highest silhouette score is at **K = {best_k}** ({max(sil_scores):.3f}).")
    st.session_state["chosen_k"] = st.slider(
        "Choose K to use for the final model (defaults to the silhouette-best K):",
        k_min, k_max, best_k,
    )

# ----------------------------------------------------------------------------
# PAGE 8 — K-Means Clustering
# ----------------------------------------------------------------------------
elif page == PAGES[7]:
    st.header("8. K-Means Clustering")
    explain(
        "the K-Means algorithm",
        r"""
K-Means partitions users into $K$ groups by iterating:

1. **Initialize** $K$ centroids (this app uses `n_init=10`: run the whole process 10 times with
   different random starting centroids and keep the best result — this avoids getting stuck in a
   bad local optimum).
2. **Assign** every user to their nearest centroid (by Euclidean distance).
3. **Update** each centroid to the mean of the users assigned to it.
4. **Repeat** steps 2-3 until assignments stop changing.

The algorithm converges to a **local** minimum of the inertia formula shown on the previous page
— which is exactly why we test multiple K values and multiple random initializations rather than
trusting a single run.
        """,
    )
    k = st.session_state.get("chosen_k", 4)
    k = st.number_input("Number of clusters (K)", min_value=2, max_value=15, value=int(k))
    with st.spinner(f"Training K-Means with K={k}..."):
        kmeans_final, labels = train_kmeans(X_scaled, int(k))
    fe_clustered = fe.copy()
    fe_clustered["cluster"] = labels
    st.session_state["fe_clustered"] = fe_clustered
    st.session_state["kmeans_final"] = kmeans_final

    st.success(f"Trained K-Means with K={k}. Cluster sizes:")
    st.bar_chart(fe_clustered["cluster"].value_counts().sort_index())

# ----------------------------------------------------------------------------
# PAGE 9 — Cluster Analysis & Visuals
# ----------------------------------------------------------------------------
elif page == PAGES[8]:
    st.header("9. Cluster Analysis & Visualizations")
    if "fe_clustered" not in st.session_state:
        st.warning("Go to page 8 (K-Means Clustering) first to train the model.")
        st.stop()
    fe_c = st.session_state["fe_clustered"]

    cluster_summary = fe_c.groupby("cluster").agg(
        num_users=("user_id", "count"),
        avg_account_age=("account_age_days", "mean"),
        avg_trades=("total_trades", "mean"),
        avg_trading_volume=("total_volume", "mean"),
        avg_deposits=("total_deposit", "mean"),
        avg_withdrawals=("total_withdrawal", "mean"),
        avg_wallet_balance=("wallet_balance", "mean"),
        avg_days_since_last_trade=("days_since_last_trade", "mean"),
    ).round(2)
    cluster_summary["pct_of_users"] = (cluster_summary["num_users"] / len(fe_c) * 100).round(1)
    st.dataframe(cluster_summary)
    st.session_state["cluster_summary"] = cluster_summary.reset_index()

    tabs = st.tabs(["PCA Scatter", "Cluster Sizes", "Feature Comparison", "Heatmap", "Radar Chart", "Pairwise Scatter"])

    with tabs[0]:
        explain(
            "PCA (Principal Component Analysis)",
            r"""
Our clustering uses 13 features — impossible to plot directly. PCA finds the 2 directions
(linear combinations of the original features) that capture the **most variance** in the data,
so we can visualize high-dimensional cluster separation on a normal 2D scatter plot.
Mathematically, PCA finds the eigenvectors of the feature covariance matrix with the largest
eigenvalues. It's used here purely for **visualization** — the actual clustering was done on all
13 scaled features, not just these 2 components.
            """,
        )
        pca = PCA(n_components=2, random_state=42)
        coords = pca.fit_transform(X_scaled)
        plot_df = fe_c.copy()
        plot_df["pca_1"], plot_df["pca_2"] = coords[:, 0], coords[:, 1]
        fig, ax = plt.subplots(figsize=(8, 6))
        sns.scatterplot(data=plot_df, x="pca_1", y="pca_2", hue="cluster", palette=CLUSTER_PALETTE, s=35, alpha=0.7, ax=ax)
        ax.set_title(f"PCA Projection (explains {pca.explained_variance_ratio_.sum()*100:.1f}% of variance)")
        st.pyplot(fig)

    with tabs[1]:
        fig, ax = plt.subplots(figsize=(7, 5))
        counts = fe_c["cluster"].value_counts().sort_index()
        ax.bar(counts.index.astype(str), counts.values, color=sns.color_palette(CLUSTER_PALETTE, len(counts)))
        ax.set_title("Users per Cluster")
        st.pyplot(fig)

    with tabs[2]:
        compare_feat = st.selectbox(
            "Feature", ["wallet_balance", "total_deposit", "total_withdrawal", "total_volume", "total_trades", "account_age_days"]
        )
        fig, ax = plt.subplots(figsize=(8, 5))
        sns.boxplot(data=fe_c, x="cluster", y=compare_feat, palette=CLUSTER_PALETTE, ax=ax)
        ax.set_title(f"{compare_feat} by Cluster")
        st.pyplot(fig)

    with tabs[3]:
        hm_features = ["account_age_days", "total_trades", "total_volume", "trading_days", "total_deposit", "total_withdrawal", "wallet_balance", "days_since_last_trade"]
        means = fe_c.groupby("cluster")[hm_features].mean()
        means_norm = (means - means.min()) / (means.max() - means.min())
        fig, ax = plt.subplots(figsize=(10, max(3, len(means) * 0.8)))
        sns.heatmap(means_norm, annot=means.round(1), fmt="g", cmap="YlGnBu", ax=ax)
        ax.set_title("Cluster Profile Heatmap")
        st.pyplot(fig)

    with tabs[4]:
        radar_features = ["total_trades", "total_volume", "total_deposit", "wallet_balance", "account_age_days"]
        radar_data = fe_c.groupby("cluster")[radar_features].mean()
        radar_norm = (radar_data - radar_data.min()) / (radar_data.max() - radar_data.min() + 1e-9)
        categories = [c.replace("_", " ").title() for c in radar_features]
        N = len(categories)
        angles = [n / float(N) * 2 * pi for n in range(N)] + [0]
        fig, ax = plt.subplots(figsize=(7, 7), subplot_kw=dict(polar=True))
        colors = sns.color_palette(CLUSTER_PALETTE, len(radar_norm))
        for i, (cid, row) in enumerate(radar_norm.iterrows()):
            values = row.tolist() + [row.tolist()[0]]
            ax.plot(angles, values, linewidth=2, label=f"Cluster {cid}", color=colors[i])
            ax.fill(angles, values, alpha=0.1, color=colors[i])
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(categories)
        ax.set_yticklabels([])
        ax.legend(loc="upper right", bbox_to_anchor=(1.3, 1.1))
        st.pyplot(fig)

    with tabs[5]:
        combo = st.selectbox("Feature pair", ["Deposit vs Wallet Balance", "Trades vs Volume", "Deposit vs Withdrawal"])
        pairs = {
            "Deposit vs Wallet Balance": ("total_deposit", "wallet_balance"),
            "Trades vs Volume": ("total_trades", "total_volume"),
            "Deposit vs Withdrawal": ("total_deposit", "total_withdrawal"),
        }
        x_col, y_col = pairs[combo]
        fig, ax = plt.subplots(figsize=(8, 6))
        sns.scatterplot(data=fe_c, x=x_col, y=y_col, hue="cluster", palette=CLUSTER_PALETTE, s=30, alpha=0.7, ax=ax)
        ax.set_xscale("symlog")
        ax.set_yscale("symlog")
        ax.set_title(f"{x_col} vs {y_col} (symlog scale)")
        st.pyplot(fig)

# ----------------------------------------------------------------------------
# PAGE 10 — Business Insights
# ----------------------------------------------------------------------------
elif page == PAGES[9]:
    st.header("10. Business Insights")
    if "cluster_summary" not in st.session_state:
        st.warning("Visit page 9 first to generate the cluster summary.")
        st.stop()
    cs = st.session_state["cluster_summary"]
    st.markdown(
        "Rather than hard-coding cluster names (which breaks the moment K or the data changes), "
        "use the numbers below to label each cluster yourself:"
    )
    for _, row in cs.iterrows():
        with st.container(border=True):
            st.markdown(f"**Cluster {int(row['cluster'])}** — {row['num_users']:,} users ({row['pct_of_users']}% of base)")
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Avg wallet balance", f"{row['avg_wallet_balance']:,.0f}")
            c2.metric("Avg trades", f"{row['avg_trades']:,.1f}")
            c3.metric("Avg deposits", f"{row['avg_deposits']:,.0f}")
            c4.metric("Avg days since last trade", f"{row['avg_days_since_last_trade']:,.0f}")
    st.info(
        "**Labeling tips:** highest wallet balance + trades → *Power Traders / VIPs*. "
        "`days_since_last_trade` ≈ `account_age` + near-zero deposits → *Dormant / Never Activated*. "
        "High deposits but low trades → *Funded but Not Trading Yet*. "
        "High withdrawals vs. deposits → *At-Risk / Churning*."
    )

# ----------------------------------------------------------------------------
# PAGE 11 — RFM Scoring
# ----------------------------------------------------------------------------
elif page == PAGES[10]:
    st.header("11. RFM Scoring")
    explain(
        "RFM (Recency, Frequency, Monetary) scoring",
        r"""
RFM is a classic, highly interpretable segmentation model — no clustering algorithm required,
which makes it especially reliable with a **small number of active users**, unlike K-Means:

- **Recency (R):** how recently did the user trade? ($\downarrow$ days since last trade = better)
- **Frequency (F):** how often do they trade? (total trades)
- **Monetary (M):** how much have they deposited? (total deposit)

Each dimension is split into 5 quantile buckets (1 = worst, 5 = best) using
`pandas.qcut`, so scores are always relative to *this* user base regardless of raw scale.
The three scores are summed into an `RFM_score` from 3 (worst) to 15 (best), then mapped to a
business segment.
        """,
    )
    rfm = fe.copy()
    rfm["R"] = pd.qcut(rfm["days_since_last_trade"].rank(method="first"), 5, labels=[5, 4, 3, 2, 1]).astype(int)
    rfm["F"] = pd.qcut(rfm["total_trades"].rank(method="first"), 5, labels=[1, 2, 3, 4, 5]).astype(int)
    rfm["M"] = pd.qcut(rfm["total_deposit"].rank(method="first"), 5, labels=[1, 2, 3, 4, 5]).astype(int)
    rfm["RFM_score"] = rfm["R"] + rfm["F"] + rfm["M"]

    def rfm_segment(row):
        if row["total_trades"] == 0 and row["total_deposit"] == 0:
            return "Never Activated"
        if row["RFM_score"] >= 12:
            return "Champions / VIP"
        if row["RFM_score"] >= 9:
            return "Loyal / Engaged"
        if row["R"] <= 2 and row["F"] >= 3:
            return "At Risk (was active, now quiet)"
        return "Low Engagement"

    rfm["rfm_segment"] = rfm.apply(rfm_segment, axis=1)
    st.session_state["rfm"] = rfm
    counts = rfm["rfm_segment"].value_counts()
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(counts.index, counts.values, color=sns.color_palette("crest", len(counts)))
    ax.set_title("Users by RFM Segment")
    st.pyplot(fig)
    st.dataframe(rfm[["user_id", "R", "F", "M", "RFM_score", "rfm_segment"]].head(20))

# ----------------------------------------------------------------------------
# PAGE 12 — Activation Funnel
# ----------------------------------------------------------------------------
elif page == PAGES[11]:
    st.header("12. Activation Funnel")
    explain(
        "the activation funnel",
        r"""
A funnel simply counts how many users pass each sequential milestone:

$$\text{Signed Up} \rightarrow \text{Made a Deposit} \rightarrow \text{Placed a Trade} \rightarrow \text{Active in Last 30 Days}$$

No model needed — but for a just-launched platform, this is arguably the single most important
chart in the whole app: it shows exactly where users drop off, which matters more right now than
fine-grained clustering.
        """,
    )
    funnel_stages = {
        "Signed Up": len(fe),
        "Made a Deposit": int((fe["total_deposit"] > 0).sum()),
        "Placed a Trade": int((fe["total_trades"] > 0).sum()),
        "Active in Last 30 Days": int((fe["days_since_last_trade"] <= 30).sum()),
    }
    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.bar(funnel_stages.keys(), funnel_stages.values(), color=sns.color_palette("flare", 4))
    for bar, v in zip(bars, funnel_stages.values()):
        pct = v / len(fe) * 100
        ax.text(bar.get_x() + bar.get_width() / 2, v, f"{v:,}\n({pct:.1f}%)", ha="center", va="bottom")
    ax.set_title("User Activation Funnel")
    plt.xticks(rotation=10)
    st.pyplot(fig)

# ----------------------------------------------------------------------------
# PAGE 13 — Anomaly Detection
# ----------------------------------------------------------------------------
elif page == PAGES[12]:
    st.header("13. Anomaly / Fraud-Risk Detection")
    explain(
        "Isolation Forest",
        r"""
Isolation Forest detects anomalies with a clever trick: it builds random decision trees that
repeatedly split the data on random features/thresholds. **Anomalous points get isolated
(separated into their own leaf) in fewer splits** than normal points, because they sit far from
the dense "normal" region.

Formally, the anomaly score is based on average path length $h(x)$ across all trees:
$$s(x, n) = 2^{-\frac{E[h(x)]}{c(n)}}$$
where $c(n)$ normalizes for sample size. Scores near 1 = likely anomaly; near 0.5 = normal.

**Why it matters here:** unusual combinations of trade count, trade size, and deposit/withdrawal
patterns can indicate wash trading, bot activity, or fraud — worth a compliance review on a new
crypto platform, though flagged ≠ guilty.
        """,
    )
    contamination = st.slider("Expected anomaly rate (contamination)", 0.01, 0.10, 0.02, 0.01)
    anomaly_features = ["total_trades", "total_volume", "avg_trade_size", "trading_days", "total_deposit", "deposit_count", "total_withdrawal", "withdrawal_count"]
    iso = IsolationForest(n_estimators=200, contamination=contamination, random_state=42)
    fe_anom = fe.copy()
    fe_anom["anomaly_flag"] = iso.fit_predict(fe_anom[anomaly_features])
    fe_anom["anomaly_score"] = iso.decision_function(fe_anom[anomaly_features])
    st.session_state["fe_anom"] = fe_anom

    n_flagged = (fe_anom["anomaly_flag"] == -1).sum()
    st.metric("Users flagged", f"{n_flagged:,}", f"{n_flagged/len(fe_anom)*100:.2f}% of users")

    fig, ax = plt.subplots(figsize=(9, 4.5))
    sns.histplot(fe_anom["anomaly_score"], bins=50, kde=True, color="#B2182B", ax=ax)
    ax.axvline(0, color="black", linestyle="--")
    ax.set_title("Anomaly Score Distribution (lower = more anomalous)")
    st.pyplot(fig)

    st.dataframe(
        fe_anom[fe_anom["anomaly_flag"] == -1]
        .sort_values("anomaly_score")[["user_id", "total_trades", "total_volume", "avg_trade_size", "total_deposit", "total_withdrawal", "wallet_balance", "anomaly_score"]]
        .head(20)
    )

# ----------------------------------------------------------------------------
# PAGE 14 — Active-Trader Sub-Clustering
# ----------------------------------------------------------------------------
elif page == PAGES[13]:
    st.header("14. Active-Trader Sub-Clustering")
    explain(
        "why we re-cluster active traders separately",
        r"""
With most users at zero activity, a single K-Means pass on everyone mostly just rediscovers
"active vs. dormant." Re-running K-Means on **only** the users who have traded at least once
removes that dominant split and can reveal finer-grained trading personas (e.g. frequent small
trades vs. infrequent large trades) among your real user base. Same log1p + StandardScaler +
elbow/silhouette logic as before, just on a filtered subset.
        """,
    )
    active_traders = fe[fe["has_traded"] == 1].copy()
    st.write(f"Active traders: **{len(active_traders)}** ({len(active_traders)/len(fe)*100:.1f}% of all users)")

    if len(active_traders) < 20:
        st.warning("Not enough active traders yet for a stable sub-clustering model (need 20+, ideally 50-100+).")
    else:
        active_features = ["total_trades", "total_volume", "trading_days", "avg_trade_size", "total_deposit", "total_withdrawal", "wallet_balance", "days_since_last_trade"]
        X_active = active_traders[active_features].copy()
        for col in ["total_trades", "total_volume", "avg_trade_size", "total_deposit", "total_withdrawal", "wallet_balance"]:
            X_active[col] = np.log1p(X_active[col].clip(lower=0))
        X_active_scaled = StandardScaler().fit_transform(X_active)

        k_active = st.slider("K for active-trader sub-clusters", 2, min(8, len(active_traders) - 1), 3)
        km_active = KMeans(n_clusters=k_active, random_state=42, n_init=10)
        active_traders["active_cluster"] = km_active.fit_predict(X_active_scaled)

        coords = PCA(n_components=2, random_state=42).fit_transform(X_active_scaled)
        active_traders["pca_1"], active_traders["pca_2"] = coords[:, 0], coords[:, 1]
        fig, ax = plt.subplots(figsize=(8, 6))
        sns.scatterplot(data=active_traders, x="pca_1", y="pca_2", hue="active_cluster", palette=CLUSTER_PALETTE, s=60, alpha=0.8, ax=ax)
        ax.set_title(f"Active-Trader Sub-Clusters (K={k_active}, n={len(active_traders)})")
        st.pyplot(fig)

        st.dataframe(
            active_traders.groupby("active_cluster").agg(
                num_users=("user_id", "count"),
                avg_trades=("total_trades", "mean"),
                avg_volume=("total_volume", "mean"),
                avg_trade_size=("avg_trade_size", "mean"),
                avg_wallet_balance=("wallet_balance", "mean"),
            ).round(2)
        )
        st.session_state["active_traders"] = active_traders
        st.caption("⚠️ With this few active traders, treat sub-clusters as directional, not definitive — re-run monthly as the base grows.")

# ----------------------------------------------------------------------------
# PAGE 15 — Signup Cohort Trend
# ----------------------------------------------------------------------------
elif page == PAGES[14]:
    st.header("15. Signup Cohort Trend")
    explain(
        "cohort trend analysis",
        r"""
Groups users by the **week they signed up**, then tracks two things per cohort:
$$\text{signups per week}, \qquad \text{activation rate} = \frac{\text{activated users}}{\text{signups}} \times 100\%$$
A rising signup line with a *falling* activation-rate line is an early warning that growth is
outpacing onboarding/product-market fit — cheaper to catch now than after scaling further.
        """,
    )
    cohort = fe.copy()
    cohort["signup_week"] = pd.to_datetime(cohort["account_created_date"]).dt.to_period("W").dt.start_time
    trend = cohort.groupby("signup_week").agg(signups=("user_id", "count"), activated=("has_traded", "sum")).reset_index()
    trend["activation_rate_pct"] = (trend["activated"] / trend["signups"] * 100).round(1)

    fig, ax1 = plt.subplots(figsize=(11, 5))
    ax1.bar(trend["signup_week"], trend["signups"], color="#8DA0CB", label="Weekly Signups")
    ax1.set_ylabel("Signups", color="#4C5FA6")
    ax1.tick_params(axis="x", rotation=45)
    ax2 = ax1.twinx()
    ax2.plot(trend["signup_week"], trend["activation_rate_pct"], color="#D95F02", marker="o", linewidth=2)
    ax2.set_ylabel("Activation Rate (%)", color="#D95F02")
    ax1.set_title("Weekly Signups vs. Activation Rate")
    st.pyplot(fig)
    st.dataframe(trend)

# ----------------------------------------------------------------------------
# PAGE 16 — Export
# ----------------------------------------------------------------------------
elif page == PAGES[15]:
    st.header("16. Export")
    st.markdown("Download the artifacts generated as you visited each page above.")

    if "fe_clustered" in st.session_state:
        fe_c = st.session_state["fe_clustered"]
        st.download_button("⬇️ processed_dataset.csv", fe_c.to_csv(index=False).encode(), "processed_dataset.csv", "text/csv")
        st.download_button(
            "⬇️ user_segments.csv",
            fe_c[["user_id", "uid", "cluster"]].to_csv(index=False).encode(),
            "user_segments.csv", "text/csv",
        )
        if "cluster_summary" in st.session_state:
            st.download_button(
                "⬇️ cluster_summary.csv",
                st.session_state["cluster_summary"].to_csv(index=False).encode(),
                "cluster_summary.csv", "text/csv",
            )
        buf = io.BytesIO()
        joblib.dump(st.session_state["kmeans_final"], buf)
        st.download_button("⬇️ kmeans_model.pkl", buf.getvalue(), "kmeans_model.pkl")
        buf2 = io.BytesIO()
        joblib.dump(scaler, buf2)
        st.download_button("⬇️ scaler.pkl", buf2.getvalue(), "scaler.pkl")
    else:
        st.info("Visit page 8 (K-Means Clustering) first to generate the model and downloadable files.")

    if "rfm" in st.session_state:
        st.download_button(
            "⬇️ rfm_segments.csv",
            st.session_state["rfm"].to_csv(index=False).encode(),
            "rfm_segments.csv", "text/csv",
        )
    if "fe_anom" in st.session_state:
        st.download_button(
            "⬇️ anomaly_flags.csv",
            st.session_state["fe_anom"].to_csv(index=False).encode(),
            "anomaly_flags.csv", "text/csv",
        )
    if "active_traders" in st.session_state:
        st.download_button(
            "⬇️ active_trader_segments.csv",
            st.session_state["active_traders"].to_csv(index=False).encode(),
            "active_trader_segments.csv", "text/csv",
        )
