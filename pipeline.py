"""AniAlert data pipeline: cleaning, feature building, classification, clustering.

This file has no Streamlit code so it can be tested on its own.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    davies_bouldin_score,
    precision_recall_fscore_support,
    silhouette_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

WEATHER_REQUIRED = ["date", "rainfall_mm", "temp_max_c", "temp_min_c", "humidity_pct", "wind_speed_kph"]
HARVEST_REQUIRED = ["season_id", "planting_date", "harvest_date"]
HARVEST_OPTIONAL = ["variety", "area_ha", "loss_pct", "risk_label"]

FEATURES = [
    "total_rain_mm",
    "rainy_days",
    "max_daily_rain_mm",
    "mean_tmax_c",
    "mean_tmin_c",
    "mean_humidity_pct",
    "max_wind_kph",
    "mean_wind_kph",
]
FEATURE_LABELS = {
    "total_rain_mm": "Total rainfall (mm)",
    "rainy_days": "Rainy days",
    "max_daily_rain_mm": "Heaviest daily rain (mm)",
    "mean_tmax_c": "Average max temperature (C)",
    "mean_tmin_c": "Average min temperature (C)",
    "mean_humidity_pct": "Average humidity (%)",
    "max_wind_kph": "Strongest wind (kph)",
    "mean_wind_kph": "Average wind (kph)",
}
RISK_ORDER = ["low", "moderate", "high"]


# ---------------------------------------------------------------- cleaning
def clean_weather(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Validate and clean the daily weather table. Returns (clean_df, report)."""
    df = df.copy()
    df.columns = [c.strip().lower() for c in df.columns]
    missing = [c for c in WEATHER_REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"Weather file is missing columns: {', '.join(missing)}")
    report = {"rows_in": len(df)}
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    report["bad_dates"] = int(df["date"].isna().sum())
    df = df.dropna(subset=["date"])
    for c in WEATHER_REQUIRED[1:]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    before = len(df)
    df = df.drop_duplicates(subset="date", keep="first")
    report["duplicate_dates"] = before - len(df)
    df = df.sort_values("date").reset_index(drop=True)
    report["rows_out"] = len(df)
    return df[WEATHER_REQUIRED], report


def clean_harvest(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Validate and clean the harvest/season table. Returns (clean_df, report)."""
    df = df.copy()
    df.columns = [c.strip().lower() for c in df.columns]
    missing = [c for c in HARVEST_REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"Harvest file is missing columns: {', '.join(missing)}")
    report = {"rows_in": len(df)}
    for c in ["planting_date", "harvest_date"]:
        df[c] = pd.to_datetime(df[c], errors="coerce")
    report["bad_dates"] = int(df["harvest_date"].isna().sum())
    df = df.dropna(subset=["harvest_date"])
    df["season_id"] = df["season_id"].astype(str).str.strip()
    before = len(df)
    df = df.drop_duplicates(subset="season_id", keep="first")
    report["duplicate_seasons"] = before - len(df)
    for c in ["area_ha", "loss_pct"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    if "risk_label" in df.columns:
        df["risk_label"] = df["risk_label"].astype(str).str.strip().str.lower()
        df.loc[~df["risk_label"].isin(RISK_ORDER), "risk_label"] = np.nan
    report["rows_out"] = len(df)
    return df.reset_index(drop=True), report


# ---------------------------------------------------------------- features
def build_season_features(
    weather: pd.DataFrame,
    harvest: pd.DataFrame,
    window_days: int,
    low_max: float,
    moderate_max: float,
    min_coverage: float = 0.7,
) -> tuple[pd.DataFrame, dict]:
    """One row per season: weather summary for the window before harvest + risk label."""
    w = weather.set_index("date")
    rows, skipped = [], []
    for _, s in harvest.iterrows():
        end = s["harvest_date"]
        start = end - pd.Timedelta(days=window_days)
        win = w.loc[(w.index >= start) & (w.index < end)]
        if len(win) < window_days * min_coverage:
            skipped.append(s["season_id"])
            continue
        rain = win["rainfall_mm"]
        rows.append(
            {
                "season_id": s["season_id"],
                "harvest_date": end,
                "total_rain_mm": rain.sum(),
                "rainy_days": int((rain >= 1.0).sum()),
                "max_daily_rain_mm": rain.max(),
                "mean_tmax_c": win["temp_max_c"].mean(),
                "mean_tmin_c": win["temp_min_c"].mean(),
                "mean_humidity_pct": win["humidity_pct"].mean(),
                "max_wind_kph": win["wind_speed_kph"].max(),
                "mean_wind_kph": win["wind_speed_kph"].mean(),
                "days_in_window": len(win),
            }
        )
    feats = pd.DataFrame(rows)
    info = {"skipped_seasons": skipped, "kept": len(feats)}
    if feats.empty:
        return feats, info
    extra = [c for c in ["planting_date", "variety", "area_ha", "loss_pct", "risk_label"] if c in harvest.columns]
    feats = feats.merge(harvest[["season_id"] + extra], on="season_id", how="left")
    feats["risk"] = derive_risk(feats, low_max, moderate_max)
    feats[FEATURES] = feats[FEATURES].apply(lambda col: col.fillna(col.median()))
    return feats, info


def derive_risk(feats: pd.DataFrame, low_max: float, moderate_max: float) -> pd.Series:
    """Use the recorded risk_label if present; otherwise bin loss_pct by thresholds."""
    if "risk_label" in feats.columns and feats["risk_label"].notna().any():
        return feats["risk_label"]
    if "loss_pct" in feats.columns and feats["loss_pct"].notna().any():
        bins = [-np.inf, low_max, moderate_max, np.inf]
        return pd.cut(feats["loss_pct"], bins=bins, labels=RISK_ORDER).astype(object)
    return pd.Series([np.nan] * len(feats), index=feats.index, dtype=object)


# ---------------------------------------------------------------- classification
def get_models() -> dict:
    return {
        "Decision Tree": DecisionTreeClassifier(max_depth=4, class_weight="balanced", random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=42),
        "Naive Bayes": GaussianNB(),
    }


def evaluate_classifiers(feats: pd.DataFrame):
    """Stratified cross-validation of three classifiers.

    Returns (metrics_df, predictions_by_model, n_splits) or (None, None, reason).
    """
    data = feats.dropna(subset=["risk"])
    if data.empty:
        return None, None, "No risk labels found. Provide risk_label or loss_pct in the harvest file."
    y = data["risk"].astype(str)
    counts = y.value_counts()
    if len(counts) < 2:
        return None, None, "Only one risk class is present. At least two classes are needed."
    n_splits = int(min(5, counts.min()))
    if n_splits < 2:
        return None, None, "Each risk class needs at least 2 seasons for cross-validation."
    X = data[FEATURES]
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    rows, preds = [], {}
    for name, model in get_models().items():
        pred = cross_val_predict(model, X, y, cv=cv)
        p, r, f, _ = precision_recall_fscore_support(y, pred, average="macro", zero_division=0)
        rows.append(
            {
                "Model": name,
                "Accuracy": accuracy_score(y, pred),
                "Precision (macro)": p,
                "Recall (macro)": r,
                "F1 (macro)": f,
            }
        )
        preds[name] = pred
    return pd.DataFrame(rows), preds, n_splits


def confusion_table(y_true, y_pred) -> pd.DataFrame:
    labels = [l for l in RISK_ORDER if l in set(y_true) | set(y_pred)]
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    return pd.DataFrame(cm, index=[f"Actual {l}" for l in labels], columns=[f"Predicted {l}" for l in labels])


def fit_model(feats: pd.DataFrame, model_name: str):
    data = feats.dropna(subset=["risk"])
    model = get_models()[model_name]
    model.fit(data[FEATURES], data["risk"].astype(str))
    return model


def feature_importance(feats: pd.DataFrame) -> pd.DataFrame:
    """Random Forest importances (shows association, not cause)."""
    model = fit_model(feats, "Random Forest")
    imp = pd.DataFrame({"feature": FEATURES, "importance": model.feature_importances_})
    imp["label"] = imp["feature"].map(FEATURE_LABELS)
    return imp.sort_values("importance", ascending=False).reset_index(drop=True)


# ---------------------------------------------------------------- clustering
def cluster_scan(feats: pd.DataFrame, k_max: int = 8) -> pd.DataFrame:
    """Inertia and silhouette for k = 2..k_max (elbow + silhouette)."""
    X = StandardScaler().fit_transform(feats[FEATURES])
    rows = []
    for k in range(2, min(k_max, len(feats) - 1) + 1):
        km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(X)
        rows.append({"k": k, "inertia": km.inertia_, "silhouette": silhouette_score(X, km.labels_)})
    return pd.DataFrame(rows)


def run_kmeans(feats: pd.DataFrame, k: int):
    """Returns (labels, silhouette, davies_bouldin, pca_coords)."""
    X = StandardScaler().fit_transform(feats[FEATURES])
    km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(X)
    sil = silhouette_score(X, km.labels_)
    dbi = davies_bouldin_score(X, km.labels_)
    coords = PCA(n_components=2, random_state=42).fit_transform(X)
    return km.labels_, sil, dbi, coords


def cluster_profile(feats: pd.DataFrame, labels) -> pd.DataFrame:
    df = feats[FEATURES].copy()
    df["cluster"] = [f"Cluster {l + 1}" for l in labels]
    prof = df.groupby("cluster").mean().round(2)
    prof.insert(0, "seasons", df.groupby("cluster").size())
    return prof


# ---------------------------------------------------------------- interpretation
def describe_clusters(feats: pd.DataFrame, labels) -> list[str]:
    """Plain-language description: the two features where each cluster differs most."""
    z = (feats[FEATURES] - feats[FEATURES].mean()) / feats[FEATURES].std(ddof=0).replace(0, 1)
    z["cluster"] = labels
    out = []
    for c, grp in z.groupby("cluster"):
        means = grp[FEATURES].mean().sort_values(key=lambda s: s.abs(), ascending=False).head(2)
        parts = [
            f"{'higher' if v > 0 else 'lower'} {FEATURE_LABELS[f][0].lower() + FEATURE_LABELS[f][1:]}"
            for f, v in means.items()
        ]
        out.append(f"Cluster {c + 1} ({len(grp)} seasons): {' and '.join(parts)} than the overall average.")
    return out


def risk_comparison(feats: pd.DataFrame, top_features: list[str]) -> list[str]:
    data = feats.dropna(subset=["risk"])
    out = []
    for f in top_features:
        means = data.groupby("risk")[f].mean()
        text = ", ".join(f"{r}: {means[r]:.1f}" for r in RISK_ORDER if r in means.index)
        out.append(f"{FEATURE_LABELS[f]} by risk level - {text}.")
    return out


# ---------------------------------------------------------------- decision support
DEFAULT_ACTIONS = {
    "low": "Continue regular monitoring and follow the planned harvest schedule.",
    "moderate": "Check the forecast daily, prepare drying and transport, and consider harvesting mature fields early.",
    "high": "Prioritize harvest of mature fields, secure drying space, and alert farmers and the barangay office.",
}
PRIORITY = {"low": "Routine", "moderate": "Watch", "high": "Urgent"}
