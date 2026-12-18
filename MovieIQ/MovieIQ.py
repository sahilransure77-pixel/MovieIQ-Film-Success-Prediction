"""
MovieIQ – Predictive Analytics on Film Success
================================================
A production-grade Machine Learning & Statistical Analytics application built
with Streamlit, Pandas, NumPy, SciPy, Scikit-learn, Matplotlib, and Seaborn.

Run locally:
    pip install -r requirements.txt
    streamlit run MovieIQ.py
"""

from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from scipy import stats
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

# ---------------------------------------------------------------------------
# Path & Theme Constants
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "movies.csv"
ASSETS_DIR = BASE_DIR / "assets"
LOGO_PATH = ASSETS_DIR / "movieiq_logo.svg"
MODELS_DIR = BASE_DIR / "models"
MODEL_BUNDLE_PATH = MODELS_DIR / "random_forest_movieiq.joblib"

REQUIRED_COLUMNS = [
    "budget",
    "revenue",
    "popularity",
    "runtime",
    "vote_average",
    "title",
    "genres",
]

PALETTE = {
    "bg": "#0B0F19",
    "surface": "#111827",
    "surface_alt": "#1E293B",
    "border": "#1F2937",
    "text": "#F8FAFC",
    "muted": "#94A3B8",
    "amber": "#F59E0B",
    "success": "#10B981",
    "danger": "#EF4444",
    "blue": "#3B82F6",
}


# ---------------------------------------------------------------------------
# 1. UI Configuration & Styling
# ---------------------------------------------------------------------------
def configure_page() -> None:
    """Configure Streamlit page settings and Matplotlib dark theme defaults."""
    st.set_page_config(
        page_title="MovieIQ – Predictive Analytics on Film Success",
        page_icon="🎬",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    plt.rcParams.update(
        {
            "figure.facecolor": PALETTE["surface"],
            "axes.facecolor": PALETTE["surface"],
            "axes.edgecolor": "#334155",
            "axes.labelcolor": PALETTE["text"],
            "axes.titlecolor": PALETTE["text"],
            "xtick.color": PALETTE["muted"],
            "ytick.color": PALETTE["muted"],
            "text.color": PALETTE["text"],
            "grid.color": "#1E293B",
            "grid.alpha": 0.85,
            "legend.facecolor": PALETTE["bg"],
            "legend.edgecolor": "#334155",
            "font.size": 10,
        }
    )


def inject_dark_theme_css() -> None:
    """Apply cohesive dark premium CSS styling across containers and metrics."""
    st.markdown(
        f"""
        <style>
            .stApp {{
                background-color: {PALETTE["bg"]};
                color: {PALETTE["text"]};
            }}
            section[data-testid="stSidebar"] {{
                background-color: {PALETTE["surface"]};
                border-right: 1px solid {PALETTE["border"]};
            }}
            div[data-testid="stMetric"] {{
                background-color: {PALETTE["surface"]};
                border: 1px solid {PALETTE["border"]};
                border-radius: 10px;
                padding: 16px 18px;
            }}
            div[data-testid="stMetricLabel"] > div {{
                color: {PALETTE["muted"]};
                font-size: 0.82rem;
                font-weight: 500;
            }}
            div[data-testid="stMetricValue"] > div {{
                color: {PALETTE["text"]};
                font-variant-numeric: tabular-nums;
                font-weight: 700;
            }}
            .movieiq-card {{
                background-color: {PALETTE["surface"]};
                border: 1px solid {PALETTE["border"]};
                border-radius: 10px;
                padding: 20px;
                margin-bottom: 16px;
            }}
            .movieiq-verdict-success {{
                background-color: rgba(16, 185, 129, 0.12);
                border: 1px solid rgba(16, 185, 129, 0.45);
                border-radius: 10px;
                padding: 22px;
            }}
            .movieiq-verdict-fail {{
                background-color: rgba(239, 68, 68, 0.12);
                border: 1px solid rgba(239, 68, 68, 0.45);
                border-radius: 10px;
                padding: 22px;
            }}
            .movieiq-section-sub {{
                color: {PALETTE["muted"]};
                font-size: 0.95rem;
                margin-top: -6px;
                margin-bottom: 18px;
            }}
            div.stButton > button {{
                background-color: {PALETTE["amber"]};
                color: #0B0F19;
                font-weight: 600;
                border: none;
                border-radius: 8px;
                padding: 0.55rem 1.25rem;
            }}
            div.stButton > button:hover {{
                background-color: #D97706;
                color: #0B0F19;
            }}
        </style>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# 2. Data Loading, Cleaning & Feature Engineering
# ---------------------------------------------------------------------------
def parse_genres(raw_value: Any) -> List[str]:
    """
    Parse genres from multiple common formats:
    - Comma-separated string: 'Action, Adventure, Drama'
    - Pipe-separated string:  'Action|Adventure|Drama'
    - TMDB JSON/Python list:  '[{"id": 28, "name": "Action"}]' or "['Action', 'Drama']"
    """
    if pd.isna(raw_value):
        return []
    text = str(raw_value).strip()
    if not text or text.lower() in {"nan", "none", "[]"}:
        return []

    if text.startswith("[") and text.endswith("]"):
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            try:
                parsed = ast.literal_eval(text)
            except (ValueError, SyntaxError):
                parsed = None

        if isinstance(parsed, list):
            extracted: List[str] = []
            for item in parsed:
                if isinstance(item, dict) and "name" in item:
                    extracted.append(str(item["name"]).strip())
                elif isinstance(item, str) and item.strip():
                    extracted.append(item.strip())
            if extracted:
                return list(dict.fromkeys(extracted))

    delimiter = "|" if "|" in text else ","
    genres = [part.strip() for part in text.split(delimiter) if part.strip()]
    return list(dict.fromkeys(genres))


def validate_columns(df: pd.DataFrame) -> Tuple[bool, List[str]]:
    """Verify that all required columns are present in the dataset."""
    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    return len(missing) == 0, missing


@st.cache_data(show_spinner=False)
def load_raw_dataset(file_path: Path, uploaded_bytes: Optional[bytes] = None) -> pd.DataFrame:
    """Load dataset from uploaded CSV bytes or default local data/movies.csv path."""
    if uploaded_bytes is not None:
        from io import BytesIO

        return pd.read_csv(BytesIO(uploaded_bytes))

    if not file_path.exists():
        raise FileNotFoundError(
            f"Dataset not found at '{file_path}'. Place movies.csv inside MovieIQ/data/ or upload one in the sidebar."
        )
    return pd.read_csv(file_path)


@st.cache_data(show_spinner=False)
def clean_and_engineer_features(raw_df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Clean raw movie records and engineer features without introducing target leakage.

    Steps:
    1. Coerce numeric types safely.
    2. Track & remove missing core fields (title, budget, revenue).
    3. Impute missing runtime, vote_average, and popularity using column medians.
    4. Remove records with zero or negative budget/revenue.
    5. Parse genres into lists, extract primary_genre and genre_count.
    6. Create binary target: success = 1 if revenue > budget else 0.
    """
    df = raw_df.copy()
    raw_count = len(df)

    # Standardize numeric columns
    numeric_cols = ["budget", "revenue", "popularity", "runtime", "vote_average"]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    missing_before = df[REQUIRED_COLUMNS].isna().sum().to_dict()

    # Drop rows missing essential identification or financial outcome columns
    df = df.dropna(subset=["title", "budget", "revenue"]).copy()
    after_core_dropna = len(df)

    # Remove zero or negative budget/revenue rows
    zero_financial_count = int(((df["budget"] <= 0) | (df["revenue"] <= 0)).sum())
    df = df[(df["budget"] > 0) & (df["revenue"] > 0)].copy()

    # Impute remaining numeric pre-release columns using median
    imputed_counts: Dict[str, int] = {}
    for col in ["runtime", "vote_average", "popularity"]:
        n_miss = int(df[col].isna().sum())
        imputed_counts[col] = n_miss
        if n_miss > 0:
            df[col] = df[col].fillna(df[col].median())

    # Parse genres cleanly
    df["genre_list"] = df["genres"].apply(parse_genres)
    missing_genre_count = int((df["genre_list"].str.len() == 0).sum())
    df.loc[df["genre_list"].str.len() == 0, "genre_list"] = pd.Series(
        [["Unknown"]] * missing_genre_count, index=df.index[df["genre_list"].str.len() == 0]
    )
    df["genres_clean"] = df["genre_list"].apply(lambda g: ", ".join(g))
    df["primary_genre"] = df["genre_list"].apply(lambda g: g[0])
    df["genre_count"] = df["genre_list"].apply(len)

    # Feature engineering (financial ratios kept strictly for EDA, excluded from ML X)
    df["budget_millions"] = df["budget"] / 1_000_000.0
    df["revenue_millions"] = df["revenue"] / 1_000_000.0
    df["log_budget"] = np.log1p(df["budget"])
    df["profit_millions"] = (df["revenue"] - df["budget"]) / 1_000_000.0
    df["roi_pct"] = ((df["revenue"] - df["budget"]) / df["budget"]) * 100.0

    # Target creation: Success = 1 if Revenue > Budget else 0
    df["success"] = (df["revenue"] > df["budget"]).astype(int)
    df["outcome_label"] = df["success"].map({1: "Successful", 0: "Unsuccessful"})

    df = df.reset_index(drop=True)

    prep_summary = {
        "raw_rows": raw_count,
        "dropped_missing_core": raw_count - after_core_dropna,
        "removed_zero_budget_or_revenue": zero_financial_count,
        "imputed_numeric_values": imputed_counts,
        "filled_missing_genres": missing_genre_count,
        "clean_rows": len(df),
        "missing_before": missing_before,
        "success_count": int(df["success"].sum()),
        "unsuccessful_count": int((df["success"] == 0).sum()),
        "success_rate_pct": float(df["success"].mean() * 100.0) if len(df) else 0.0,
    }
    return df, prep_summary


def get_unique_genres(df: pd.DataFrame) -> List[str]:
    """Return sorted list of unique genres across the cleaned dataset."""
    genres_set = set()
    for g_list in df["genre_list"]:
        for g in g_list:
            if g != "Unknown":
                genres_set.add(g)
    return sorted(genres_set)


# ---------------------------------------------------------------------------
# 3. Statistical Testing Module (T-Test & Chi-Square)
# ---------------------------------------------------------------------------
def perform_statistical_tests(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Execute formal hypothesis tests:
    - Independent two-sample Welch's T-Tests comparing Successful vs Unsuccessful films.
    - Chi-Square Tests of Independence for Genre and Vote Tier vs Film Success.
    """
    success_grp = df[df["success"] == 1]
    fail_grp = df[df["success"] == 0]

    t_test_features = [
        ("popularity", "Popularity Score"),
        ("vote_average", "Vote Average"),
        ("runtime", "Runtime (minutes)"),
        ("budget_millions", "Budget ($ Millions)"),
    ]

    t_test_results = []
    for col, label in t_test_features:
        s_vals = success_grp[col].dropna()
        f_vals = fail_grp[col].dropna()
        if len(s_vals) >= 2 and len(f_vals) >= 2:
            t_stat, p_val = stats.ttest_ind(s_vals, f_vals, equal_var=False)
            significant = bool(p_val < 0.05)
            t_test_results.append(
                {
                    "Feature": label,
                    "Mean (Successful)": round(float(s_vals.mean()), 3),
                    "Mean (Unsuccessful)": round(float(f_vals.mean()), 3),
                    "T-Statistic": round(float(t_stat), 4),
                    "P-Value": float(p_val),
                    "Significant (α=0.05)": "Reject H₀ (Significant)" if significant else "Fail to Reject H₀",
                    "is_significant": significant,
                }
            )

    # Chi-Square 1: Primary Genre vs Success (filtering genres with >= 10 films for validity)
    genre_counts = df["primary_genre"].value_counts()
    valid_genres = genre_counts[genre_counts >= 10].index.tolist()
    chi_genre = None
    if len(valid_genres) >= 2:
        sub_df = df[df["primary_genre"].isin(valid_genres)]
        contingency_genre = pd.crosstab(sub_df["primary_genre"], sub_df["success"])
        chi2_g, p_g, dof_g, _ = stats.chi2_contingency(contingency_genre)
        chi_genre = {
            "name": "Primary Genre vs. Box Office Success",
            "h0": "Film success is independent of primary genre.",
            "h1": "Film success rate depends significantly on primary genre.",
            "chi2": float(chi2_g),
            "p_value": float(p_g),
            "dof": int(dof_g),
            "significant": bool(p_g < 0.05),
            "contingency": contingency_genre,
        }

    # Chi-Square 2: Audience Rating Tier (Vote Average >= 6.5 vs < 6.5) vs Success
    vote_tier = np.where(df["vote_average"] >= 6.5, "High Rated (≥ 6.5)", "Standard Rated (< 6.5)")
    contingency_vote = pd.crosstab(vote_tier, df["success"])
    chi_vote = None
    if contingency_vote.shape[0] >= 2 and contingency_vote.shape[1] >= 2:
        chi2_v, p_v, dof_v, _ = stats.chi2_contingency(contingency_vote)
        chi_vote = {
            "name": "Audience Rating Tier (≥ 6.5 vs < 6.5) vs. Success",
            "h0": "Box office success is independent of whether vote average reaches 6.5.",
            "h1": "Movies rated ≥ 6.5 have a significantly different success probability.",
            "chi2": float(chi2_v),
            "p_value": float(p_v),
            "dof": int(dof_v),
            "significant": bool(p_v < 0.05),
            "contingency": contingency_vote,
        }

    return {
        "t_tests": t_test_results,
        "chi_genre": chi_genre,
        "chi_vote": chi_vote,
    }


# ---------------------------------------------------------------------------
# 4. Machine Learning Pipeline (No Data Leakage + Model Persistence)
# ---------------------------------------------------------------------------
def build_feature_matrix(
    df: pd.DataFrame, all_genres: List[str]
) -> Tuple[pd.DataFrame, pd.Series, List[str]]:
    """
    Build strictly pre-release feature matrix X and target vector y.
    Excludes revenue, profit, ROI, and any post-release outcomes to prevent data leakage.
    """
    base_features = df[["budget", "popularity", "runtime", "vote_average", "genre_count"]].copy()
    base_features["log_budget"] = np.log1p(base_features["budget"])

    genre_cols = []
    for genre in all_genres:
        col_name = f"genre_{genre}"
        base_features[col_name] = df["genre_list"].apply(lambda gl, g=genre: 1 if g in gl else 0)
        genre_cols.append(col_name)

    feature_columns = [
        "budget",
        "log_budget",
        "popularity",
        "runtime",
        "vote_average",
        "genre_count",
    ] + genre_cols

    X = base_features[feature_columns]
    y = df["success"].astype(int)
    return X, y, feature_columns


def compute_dataset_signature(df: pd.DataFrame) -> str:
    """Create a deterministic hash signature of the cleaned dataset for cache/model sync."""
    sig_str = f"{len(df)}-{df['budget'].sum():.0f}-{df['revenue'].sum():.0f}-{df['popularity'].sum():.2f}"
    return hashlib.sha256(sig_str.encode("utf-8")).hexdigest()[:16]


@st.cache_resource(show_spinner=False)
def train_or_load_random_forest(df: pd.DataFrame, dataset_sig: str) -> Dict[str, Any]:
    """
    Train a Random Forest Classifier on pre-release features (80/20 stratified split)
    and persist the trained bundle to models/random_forest_movieiq.joblib.
    """
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    all_genres = get_unique_genres(df)
    X, y, feature_columns = build_feature_matrix(df, all_genres)

    # Check if an up-to-date saved model exists for this exact dataset signature
    if MODEL_BUNDLE_PATH.exists():
        try:
            saved_bundle = joblib.load(MODEL_BUNDLE_PATH)
            if saved_bundle.get("dataset_sig") == dataset_sig:
                return saved_bundle
        except Exception:
            pass

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    model = RandomForestClassifier(
        n_estimators=250,
        max_depth=10,
        min_samples_split=6,
        min_samples_leaf=3,
        random_state=42,
        class_weight="balanced",
        n_jobs=-1,
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    accuracy = float(accuracy_score(y_test, y_pred))
    precision = float(precision_score(y_test, y_pred, zero_division=0))
    recall = float(recall_score(y_test, y_pred, zero_division=0))
    f1 = float(f1_score(y_test, y_pred, zero_division=0))
    try:
        roc_auc = float(roc_auc_score(y_test, y_prob))
    except ValueError:
        roc_auc = 0.0

    cm = confusion_matrix(y_test, y_pred)
    report_dict = classification_report(
        y_test, y_pred, target_names=["Unsuccessful", "Successful"], output_dict=True, zero_division=0
    )

    importances = pd.DataFrame(
        {
            "Feature": feature_columns,
            "Importance": model.feature_importances_,
        }
    ).sort_values("Importance", ascending=False)

    bundle = {
        "dataset_sig": dataset_sig,
        "model": model,
        "feature_columns": feature_columns,
        "genres": all_genres,
        "train_size": len(X_train),
        "test_size": len(X_test),
        "metrics": {
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "roc_auc": roc_auc,
        },
        "confusion_matrix": cm,
        "classification_report": report_dict,
        "feature_importances": importances,
    }

    joblib.dump(bundle, MODEL_BUNDLE_PATH)
    return bundle


def predict_movie_outcome(
    bundle: Dict[str, Any],
    budget: float,
    popularity: float,
    runtime: float,
    vote_average: float,
    selected_genres: List[str],
) -> Tuple[int, float, float]:
    """Run real inference using the trained RandomForestClassifier."""
    feature_columns: List[str] = bundle["feature_columns"]
    model: RandomForestClassifier = bundle["model"]

    row_data: Dict[str, float] = {col: 0.0 for col in feature_columns}
    row_data["budget"] = float(budget)
    row_data["log_budget"] = float(np.log1p(budget))
    row_data["popularity"] = float(popularity)
    row_data["runtime"] = float(runtime)
    row_data["vote_average"] = float(vote_average)
    row_data["genre_count"] = float(max(1, len(selected_genres)))

    for g in selected_genres:
        col_key = f"genre_{g}"
        if col_key in row_data:
            row_data[col_key] = 1.0

    input_df = pd.DataFrame([row_data])[feature_columns]
    probs = model.predict_proba(input_df)[0]
    pred_class = int(model.predict(input_df)[0])
    prob_fail = float(probs[0])
    prob_success = float(probs[1])
    return pred_class, prob_success, prob_fail


# ---------------------------------------------------------------------------
# 5. Dashboard Page Renderers
# ---------------------------------------------------------------------------
def render_kpi_and_overview(filtered_df: pd.DataFrame, prep_summary: Dict[str, Any]) -> None:
    """Render Executive KPIs, Data Cleaning Audit, and Summary Statistics."""
    st.subheader("Executive Overview & Data Preparation")
    st.markdown(
        '<p class="movieiq-section-sub">Filtered dataset health, box office return metrics, and pre-modeling audit.</p>',
        unsafe_allow_html=True,
    )

    if filtered_df.empty:
        st.warning("No movies match your current Genre and Minimum Vote Average filters. Broaden your sidebar filters.")
        return

    c1, c2, c3, c4 = st.columns(4)
    hit_rate = filtered_df["success"].mean() * 100.0
    median_budget = filtered_df["budget_millions"].median()
    median_rev = filtered_df["revenue_millions"].median()
    avg_vote = filtered_df["vote_average"].mean()

    c1.metric("Filtered Movies", f"{len(filtered_df):,}", f"{filtered_df['success'].sum():,} Hits")
    c2.metric("Box Office Hit Rate", f"{hit_rate:.1f}%", "Revenue > Budget")
    c3.metric("Median Budget / Revenue", f"${median_budget:.1f}M", f"${median_rev:.1f}M Rev")
    c4.metric("Mean Vote Average", f"{avg_vote:.2f} / 10", f"Median Pop: {filtered_df['popularity'].median():.1f}")

    st.markdown("---")
    col_left, col_right = st.columns([1.15, 1.85], gap="large")

    with col_left:
        st.markdown("#### Data Preparation Audit")
        audit_df = pd.DataFrame(
            [
                ("Raw Rows Loaded", prep_summary["raw_rows"]),
                ("Dropped (Missing Core Fields)", prep_summary["dropped_missing_core"]),
                ("Removed (Zero Budget or Revenue)", prep_summary["removed_zero_budget_or_revenue"]),
                ("Imputed Runtime Values", prep_summary["imputed_numeric_values"].get("runtime", 0)),
                ("Imputed Vote Average Values", prep_summary["imputed_numeric_values"].get("vote_average", 0)),
                ("Clean Analytic Dataset", prep_summary["clean_rows"]),
            ],
            columns=["Pipeline Stage", "Record Count"],
        )
        st.dataframe(audit_df, use_container_width=True, hide_index=True)

    with col_right:
        st.markdown("#### Summary Statistics (Filtered Sample)")
        desc_cols = ["budget_millions", "revenue_millions", "popularity", "runtime", "vote_average", "roi_pct"]
        summary_stats = filtered_df[desc_cols].describe().T[["count", "mean", "std", "min", "50%", "max"]]
        summary_stats.columns = ["Count", "Mean", "Std Dev", "Min", "Median", "Max"]
        summary_stats.index = [
            "Budget ($M)",
            "Revenue ($M)",
            "Popularity",
            "Runtime (min)",
            "Vote Average",
            "ROI (%)",
        ]
        st.dataframe(summary_stats.style.format("{:.2f}"), use_container_width=True)

    st.markdown("#### Sample Cleaned Records")
    display_cols = [
        "title",
        "genres_clean",
        "budget_millions",
        "revenue_millions",
        "popularity",
        "runtime",
        "vote_average",
        "outcome_label",
    ]
    sample_view = filtered_df[display_cols].head(15).copy()
    sample_view.columns = [
        "Title",
        "Genres",
        "Budget ($M)",
        "Revenue ($M)",
        "Popularity",
        "Runtime",
        "Vote Avg",
        "Outcome",
    ]
    st.dataframe(
        sample_view.style.format(
            {"Budget ($M)": "${:.2f}", "Revenue ($M)": "${:.2f}", "Popularity": "{:.1f}", "Vote Avg": "{:.1f}"}
        ),
        use_container_width=True,
        hide_index=True,
    )


def render_eda_section(filtered_df: pd.DataFrame) -> None:
    """Render all 7 Exploratory Data Analysis visualizations."""
    st.subheader("Exploratory Data Analysis")
    st.markdown(
        '<p class="movieiq-section-sub">Visual exploration of financial outcomes, genre dynamics, and audience engagement signals.</p>',
        unsafe_allow_html=True,
    )

    if len(filtered_df) < 5:
        st.warning("At least 5 filtered movies are needed to render meaningful EDA distributions.")
        return

    # Row 1: Budget vs Revenue Scatter + Most Common Genres
    col1, col2 = st.columns(2, gap="large")

    with col1:
        fig, ax = plt.subplots(figsize=(7, 4.8))
        sns.scatterplot(
            data=filtered_df,
            x="budget_millions",
            y="revenue_millions",
            hue="outcome_label",
            palette={"Successful": PALETTE["success"], "Unsuccessful": PALETTE["danger"]},
            alpha=0.78,
            s=48,
            edgecolor="none",
            ax=ax,
        )
        max_axis = max(filtered_df["budget_millions"].max(), filtered_df["revenue_millions"].max()) * 1.05
        lims = [0, max_axis]
        ax.plot(lims, lims, "--", color=PALETTE["amber"], linewidth=1.4, label="Break-Even (Rev = Budget)")
        ax.set_title("Budget vs. Revenue ($ Millions)", fontweight="bold", pad=12)
        ax.set_xlabel("Production Budget ($M)")
        ax.set_ylabel("Box Office Revenue ($M)")
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend(frameon=True)
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    with col2:
        exploded = filtered_df.explode("genre_list")
        exploded = exploded[exploded["genre_list"] != "Unknown"]
        genre_counts = exploded["genre_list"].value_counts().head(12)

        fig, ax = plt.subplots(figsize=(7, 4.8))
        sns.barplot(
            x=genre_counts.values,
            y=genre_counts.index,
            color=PALETTE["blue"],
            ax=ax,
        )
        ax.set_title("Most Common Movie Genres", fontweight="bold", pad=12)
        ax.set_xlabel("Number of Films")
        ax.set_ylabel("")
        ax.grid(True, axis="x", linestyle="--", alpha=0.4)
        for idx, val in enumerate(genre_counts.values):
            ax.text(val + max(genre_counts.values) * 0.015, idx, f"{val}", va="center", fontsize=9)
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    # Row 2: Genre-wise Success Rate + Popularity vs Success
    col3, col4 = st.columns(2, gap="large")

    with col3:
        genre_perf = (
            exploded.groupby("genre_list")
            .agg(total=("success", "count"), hit_rate=("success", "mean"))
            .query("total >= 5")
            .sort_values("hit_rate", ascending=True)
        )
        genre_perf["hit_rate_pct"] = genre_perf["hit_rate"] * 100.0

        fig, ax = plt.subplots(figsize=(7, 4.8))
        colors = [
            PALETTE["success"] if rate >= 55 else PALETTE["amber"] if rate >= 45 else PALETTE["danger"]
            for rate in genre_perf["hit_rate_pct"]
        ]
        ax.barh(genre_perf.index, genre_perf["hit_rate_pct"], color=colors)
        ax.axvline(50, color=PALETTE["muted"], linestyle="--", linewidth=1, label="50% Benchmark")
        ax.set_xlim(0, 100)
        ax.set_title("Genre-Wise Success Rate (%)", fontweight="bold", pad=12)
        ax.set_xlabel("Success Rate (%)")
        ax.grid(True, axis="x", linestyle="--", alpha=0.4)
        for idx, (rate, cnt) in enumerate(zip(genre_perf["hit_rate_pct"], genre_perf["total"])):
            ax.text(rate + 1.5, idx, f"{rate:.1f}% (n={cnt})", va="center", fontsize=8.5)
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    with col4:
        fig, ax = plt.subplots(figsize=(7, 4.8))
        sns.boxplot(
            data=filtered_df,
            x="outcome_label",
            y="popularity",
            hue="outcome_label",
            palette={"Successful": PALETTE["success"], "Unsuccessful": PALETTE["danger"]},
            legend=False,
            width=0.5,
            ax=ax,
        )
        ax.set_title("Popularity vs. Film Success", fontweight="bold", pad=12)
        ax.set_xlabel("")
        ax.set_ylabel("Popularity Score")
        ax.grid(True, axis="y", linestyle="--", alpha=0.4)
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    # Row 3: Runtime vs Success + Vote Average vs Success
    col5, col6 = st.columns(2, gap="large")

    with col5:
        fig, ax = plt.subplots(figsize=(7, 4.6))
        sns.boxplot(
            data=filtered_df,
            x="outcome_label",
            y="runtime",
            hue="outcome_label",
            palette={"Successful": PALETTE["success"], "Unsuccessful": PALETTE["danger"]},
            legend=False,
            width=0.5,
            ax=ax,
        )
        ax.set_title("Runtime vs. Film Success", fontweight="bold", pad=12)
        ax.set_xlabel("")
        ax.set_ylabel("Runtime (minutes)")
        ax.grid(True, axis="y", linestyle="--", alpha=0.4)
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    with col6:
        fig, ax = plt.subplots(figsize=(7, 4.6))
        sns.boxplot(
            data=filtered_df,
            x="outcome_label",
            y="vote_average",
            hue="outcome_label",
            palette={"Successful": PALETTE["success"], "Unsuccessful": PALETTE["danger"]},
            legend=False,
            width=0.5,
            ax=ax,
        )
        ax.set_title("Vote Average vs. Film Success", fontweight="bold", pad=12)
        ax.set_xlabel("")
        ax.set_ylabel("Vote Average (1–10)")
        ax.grid(True, axis="y", linestyle="--", alpha=0.4)
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    # Row 4: Correlation Heatmap
    st.markdown("#### Feature Correlation Matrix")
    corr_cols = ["budget_millions", "revenue_millions", "popularity", "runtime", "vote_average", "genre_count", "success"]
    corr_labels = ["Budget", "Revenue", "Popularity", "Runtime", "Vote Avg", "Genre Count", "Success"]
    corr_matrix = filtered_df[corr_cols].corr()
    corr_matrix.index = corr_labels
    corr_matrix.columns = corr_labels

    fig, ax = plt.subplots(figsize=(9, 5.2))
    sns.heatmap(
        corr_matrix,
        annot=True,
        fmt=".2f",
        cmap="YlGnBu",
        center=0,
        linewidths=0.6,
        linecolor=PALETTE["bg"],
        ax=ax,
    )
    ax.set_title("Pearson Correlation Heatmap", fontweight="bold", pad=12)
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)


def render_statistical_section(filtered_df: pd.DataFrame) -> None:
    """Render Hypothesis Testing (Welch's T-Tests & Chi-Square Tests)."""
    st.subheader("Statistical Hypothesis Testing")
    st.markdown(
        '<p class="movieiq-section-sub">Inferential validation at significance threshold α = 0.05 using SciPy.</p>',
        unsafe_allow_html=True,
    )

    if len(filtered_df) < 20 or filtered_df["success"].nunique() < 2:
        st.warning("Need at least 20 films containing both Successful and Unsuccessful outcomes to run hypothesis tests.")
        return

    results = perform_statistical_tests(filtered_df)

    st.markdown("#### 1. Independent Two-Sample Welch's T-Tests (Successful vs. Unsuccessful)")
    st.caption(
        "Null Hypothesis (H₀): Mean feature value is equal for Successful and Unsuccessful films.  |  "
        "Alternative Hypothesis (H₁): Mean feature value differs significantly between groups."
    )

    t_df = pd.DataFrame(results["t_tests"])
    if not t_df.empty:
        display_t = t_df.drop(columns=["is_significant"]).copy()
        display_t["P-Value"] = display_t["P-Value"].apply(lambda p: f"{p:.4e}" if p < 0.001 else f"{p:.4f}")
        st.dataframe(display_t, use_container_width=True, hide_index=True)

        sig_features = [r["Feature"] for r in results["t_tests"] if r["is_significant"]]
        if sig_features:
            st.success(
                f"Statistical Conclusion: Significant mean differences (p < 0.05) were detected for: "
                f"**{', '.join(sig_features)}**. These signals are strong empirical candidates for predictive modeling."
            )
        else:
            st.info("Statistical Conclusion: None of the tested continuous features reached p < 0.05 on the current filtered slice.")

    st.markdown("---")
    st.markdown("#### 2. Chi-Square Tests of Independence")

    col_a, col_b = st.columns(2, gap="large")
    for container, test_obj in [(col_a, results["chi_genre"]), (col_b, results["chi_vote"])]:
        with container:
            if test_obj is None:
                st.info("Insufficient category counts under the active filters to compute this Chi-Square test.")
                continue
            p_str = f"{test_obj['p_value']:.4e}" if test_obj["p_value"] < 0.001 else f"{test_obj['p_value']:.4f}"
            verdict = "Reject H₀ (Dependent)" if test_obj["significant"] else "Fail to Reject H₀ (Independent)"
            st.markdown(f"**{test_obj['name']}**")
            st.write(f"- **H₀:** {test_obj['h0']}")
            st.write(f"- **H₁:** {test_obj['h1']}")
            st.write(f"- **χ² Statistic:** `{test_obj['chi2']:.4f}`  |  **DoF:** `{test_obj['dof']}`  |  **P-Value:** `{p_str}`")
            if test_obj["significant"]:
                st.success(f"Verdict (α=0.05): **{verdict}**")
            else:
                st.warning(f"Verdict (α=0.05): **{verdict}**")
            cont_display = test_obj["contingency"].rename(columns={0: "Unsuccessful", 1: "Successful"})
            st.dataframe(cont_display, use_container_width=True)


def render_ml_section(bundle: Dict[str, Any]) -> None:
    """Render Random Forest Classifier Evaluation, Confusion Matrix, and Feature Importance."""
    st.subheader("Random Forest Classifier Performance")
    st.markdown(
        '<p class="movieiq-section-sub">Trained strictly on pre-release features (no revenue or ROI leakage) and persisted to models/random_forest_movieiq.joblib.</p>',
        unsafe_allow_html=True,
    )

    m = bundle["metrics"]
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Accuracy", f"{m['accuracy'] * 100:.1f}%", f"{bundle['test_size']} test films")
    c2.metric("Precision", f"{m['precision'] * 100:.1f}%")
    c3.metric("Recall", f"{m['recall'] * 100:.1f}%")
    c4.metric("F1 Score", f"{m['f1'] * 100:.1f}%")
    c5.metric("ROC AUC", f"{m['roc_auc']:.3f}")

    st.info(
        f"**Leakage Protection Verified:** Model trained on {bundle['train_size']} films using "
        f"{len(bundle['feature_columns'])} pre-release features (`budget`, `log_budget`, `popularity`, "
        f"`runtime`, `vote_average`, `genre_count`, and one-hot genre indicators). `revenue` and `ROI` are excluded."
    )

    col_left, col_right = st.columns([1, 1.35], gap="large")

    with col_left:
        st.markdown("#### Confusion Matrix (Holdout Test Set)")
        cm = bundle["confusion_matrix"]
        fig, ax = plt.subplots(figsize=(5.5, 4.6))
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            xticklabels=["Pred: Unsuccessful", "Pred: Successful"],
            yticklabels=["Actual: Unsuccessful", "Actual: Successful"],
            ax=ax,
        )
        ax.set_title("Confusion Matrix", fontweight="bold", pad=10)
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    with col_right:
        st.markdown("#### Top Feature Importances")
        top_imp = bundle["feature_importances"].head(12).sort_values("Importance", ascending=True)
        clean_names = [name.replace("genre_", "Genre: ").replace("_", " ").title() for name in top_imp["Feature"]]

        fig, ax = plt.subplots(figsize=(7, 4.6))
        ax.barh(clean_names, top_imp["Importance"] * 100.0, color=PALETTE["amber"])
        ax.set_title("Random Forest Feature Importance (%)", fontweight="bold", pad=10)
        ax.set_xlabel("Relative Importance (%)")
        ax.grid(True, axis="x", linestyle="--", alpha=0.4)
        for idx, val in enumerate(top_imp["Importance"] * 100.0):
            ax.text(val + 0.3, idx, f"{val:.1f}%", va="center", fontsize=8.5)
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    st.markdown("#### Classification Report")
    rep_df = pd.DataFrame(bundle["classification_report"]).T
    st.dataframe(rep_df.style.format("{:.3f}"), use_container_width=True)


def render_prediction_section(bundle: Dict[str, Any], clean_df: pd.DataFrame) -> None:
    """Render Interactive Movie Success Prediction Form with Live Model Inference."""
    st.subheader("Movie Box Office Success Predictor")
    st.markdown(
        '<p class="movieiq-section-sub">Enter pre-release film parameters to generate a live probability forecast from the trained Random Forest model.</p>',
        unsafe_allow_html=True,
    )

    available_genres: List[str] = bundle["genres"]

    with st.form("movieiq_prediction_form"):
        col1, col2 = st.columns(2, gap="large")
        with col1:
            budget_millions = st.slider(
                "Production Budget ($ Millions)",
                min_value=1.0,
                max_value=300.0,
                value=45.0,
                step=1.0,
            )
            popularity = st.slider(
                "Pre-Release Popularity Index",
                min_value=1.0,
                max_value=200.0,
                value=48.0,
                step=0.5,
            )
            runtime = st.slider(
                "Runtime (Minutes)",
                min_value=60,
                max_value=220,
                value=118,
                step=1,
            )

        with col2:
            vote_average = st.slider(
                "Expected / Early Vote Average (1.0 – 10.0)",
                min_value=1.0,
                max_value=10.0,
                value=6.9,
                step=0.1,
            )
            selected_genres = st.multiselect(
                "Genre(s)",
                options=available_genres,
                default=[available_genres[0]] if available_genres else [],
                help="Select one or more genres matching the film profile.",
            )

        submitted = st.form_submit_button("Predict Film Success")

    genres_to_use = selected_genres if selected_genres else ([available_genres[0]] if available_genres else [])
    budget_usd = budget_millions * 1_000_000.0

    pred_class, prob_success, prob_fail = predict_movie_outcome(
        bundle=bundle,
        budget=budget_usd,
        popularity=popularity,
        runtime=runtime,
        vote_average=vote_average,
        selected_genres=genres_to_use,
    )

    if submitted or True:
        is_hit = pred_class == 1
        card_class = "movieiq-verdict-success" if is_hit else "movieiq-verdict-fail"
        verdict_title = "Prediction: Successful (Revenue > Budget)" if is_hit else "Prediction: Unsuccessful (Below Break-Even)"
        verdict_color = PALETTE["success"] if is_hit else PALETTE["danger"]

        st.markdown(
            f"""
            <div class="{card_class}">
                <h3 style="margin:0; color:{verdict_color};">{verdict_title}</h3>
                <p style="margin:8px 0 0 0; color:{PALETTE["text"]}; font-size:1.05rem;">
                    Success Probability: <strong>{prob_success * 100:.1f}%</strong>
                    &nbsp;|&nbsp;
                    Unsuccessful Risk: <strong>{prob_fail * 100:.1f}%</strong>
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.progress(min(max(prob_success, 0.0), 1.0))

        # Benchmark comparison against dataset films sharing the primary genre
        primary_g = genres_to_use[0] if genres_to_use else ""
        genre_peers = clean_df[clean_df["genre_list"].apply(lambda gl: primary_g in gl)] if primary_g else clean_df
        if not genre_peers.empty:
            m1, m2, m3 = st.columns(3)
            m1.metric(
                f"{primary_g} Peer Hit Rate",
                f"{genre_peers['success'].mean() * 100:.1f}%",
                f"{len(genre_peers)} films in dataset",
            )
            m2.metric(
                f"{primary_g} Median Budget",
                f"${genre_peers['budget_millions'].median():.1f}M",
                f"Your input: ${budget_millions:.1f}M",
            )
            m3.metric(
                f"{primary_g} Avg Popularity",
                f"{genre_peers['popularity'].mean():.1f}",
                f"Your input: {popularity:.1f}",
            )


# ---------------------------------------------------------------------------
# 6. Application Entry Point
# ---------------------------------------------------------------------------
def main() -> None:
    """Main Streamlit execution flow for MovieIQ."""
    configure_page()
    inject_dark_theme_css()

    # Sidebar Branding & Dataset Handling
    with st.sidebar:
        if LOGO_PATH.exists():
            st.image(str(LOGO_PATH), use_container_width=True)
        else:
            st.title("MovieIQ")

        st.markdown("---")
        page = st.radio(
            "Navigation",
            options=[
                "Overview & Data Prep",
                "Exploratory Data Analysis",
                "Statistical Testing",
                "ML Model Performance",
                "Success Predictor",
            ],
        )

        st.markdown("---")
        st.markdown("**Dataset Source**")
        uploaded_file = st.file_uploader(
            "Upload custom movies.csv (optional)",
            type=["csv"],
            help="Must contain: budget, revenue, popularity, runtime, vote_average, title, genres",
        )

    # Load and validate dataset gracefully
    try:
        raw_df = load_raw_dataset(
            DATA_PATH,
            uploaded_bytes=uploaded_file.getvalue() if uploaded_file is not None else None,
        )
    except FileNotFoundError as exc:
        st.error(str(exc))
        st.info("Use the sidebar file uploader to load a compatible `movies.csv` file.")
        st.stop()
    except Exception as exc:
        st.error(f"Failed to read CSV file: {exc}")
        st.stop()

    is_valid, missing_cols = validate_columns(raw_df)
    if not is_valid:
        st.error(f"Dataset is missing required columns: {', '.join(missing_cols)}")
        st.stop()

    clean_df, prep_summary = clean_and_engineer_features(raw_df)
    if clean_df.empty:
        st.error("After removing zero budget/revenue and invalid rows, no usable records remain.")
        st.stop()

    # Interactive Sidebar Filters
    all_genres = get_unique_genres(clean_df)
    with st.sidebar:
        st.markdown("---")
        st.markdown("**Interactive Filters**")
        selected_genres = st.multiselect(
            "Filter by Genre",
            options=all_genres,
            default=all_genres,
            help="Applies to Overview, EDA, and Statistical Testing views.",
        )
        min_vote = st.slider(
            "Minimum Vote Average",
            min_value=float(np.floor(clean_df["vote_average"].min() * 10) / 10),
            max_value=float(np.ceil(clean_df["vote_average"].max() * 10) / 10),
            value=float(np.floor(clean_df["vote_average"].min() * 10) / 10),
            step=0.1,
        )

    # Apply interactive filters
    if selected_genres:
        genre_mask = clean_df["genre_list"].apply(lambda gl: any(g in selected_genres for g in gl))
    else:
        genre_mask = pd.Series(False, index=clean_df.index)

    filtered_df = clean_df[genre_mask & (clean_df["vote_average"] >= min_vote)].copy()

    # Train or load persisted Random Forest model on full clean dataset
    dataset_sig = compute_dataset_signature(clean_df)
    with st.spinner("Training / loading Random Forest model..."):
        model_bundle = train_or_load_random_forest(clean_df, dataset_sig)

    # Main Page Header
    st.title("MovieIQ – Predictive Analytics on Film Success")

    # Route selected view
    if page == "Overview & Data Prep":
        render_kpi_and_overview(filtered_df, prep_summary)
    elif page == "Exploratory Data Analysis":
        render_eda_section(filtered_df)
    elif page == "Statistical Testing":
        render_statistical_section(filtered_df)
    elif page == "ML Model Performance":
        render_ml_section(model_bundle)
    elif page == "Success Predictor":
        render_prediction_section(model_bundle, clean_df)


if __name__ == "__main__":
    main()
