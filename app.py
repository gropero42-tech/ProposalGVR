"""AniAlert: data mining-based decision support dashboard for pre-harvest risk.

Run with:  streamlit run app.py
"""
import io
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

import pipeline as p
from demo_data import make_demo

st.set_page_config(page_title="AniAlert", page_icon="🌾", layout="wide")

RISK_COLORS = {"low": "#4c8c4a", "moderate": "#d9a21b", "high": "#b5382c"}

# ------------------------------------------------------------------ sidebar: data
st.sidebar.title("AniAlert")
st.sidebar.caption("Pre-harvest risk dashboard for rice farmers, Barangay Libertad")

st.sidebar.subheader("1. Load data")
weather_file = st.sidebar.file_uploader("Daily weather (CSV)", type="csv")
harvest_file = st.sidebar.file_uploader("Season and harvest records (CSV)", type="csv")
use_demo = st.sidebar.checkbox("Use synthetic demo data (prototype only)", value=True)
st.sidebar.caption("Optional: upload your own CSVs, or put weather.csv and harvest.csv in the data folder.")

st.sidebar.subheader("2. Settings")
window_days = st.sidebar.slider("Weather window before harvest (days)", 7, 30, 14)
st.sidebar.caption("Risk levels come from risk_label if provided; otherwise from loss_pct using these cut-offs.")
low_max = st.sidebar.number_input("Low risk: loss up to (%)", min_value=0.0, value=5.0, step=1.0)
moderate_max = st.sidebar.number_input("Moderate risk: loss up to (%)", min_value=0.0, value=15.0, step=1.0)
st.sidebar.caption("Agree on these cut-offs with the Municipal Agriculture Office and document them in the proposal.")

# ------------------------------------------------------------------ load
using_demo = False
if weather_file is not None and harvest_file is not None:
    raw_w, raw_h = pd.read_csv(weather_file), pd.read_csv(harvest_file)
elif (Path(__file__).parent / "data" / "weather.csv").exists() and (Path(__file__).parent / "data" / "harvest.csv").exists():
    raw_w = pd.read_csv(Path(__file__).parent / "data" / "weather.csv")
    raw_h = pd.read_csv(Path(__file__).parent / "data" / "harvest.csv")
elif use_demo:
    raw_w, raw_h = make_demo()
    using_demo = True
else:
    st.title("AniAlert")
    st.write(
        "Upload two CSV files in the sidebar to begin: daily weather, and one row per cropping season "
        "with the planting and harvest dates and the recorded loss or risk label."
    )
    st.write("Column names and an example layout are in README.md and the templates folder.")
    st.info("Tick the demo box in the sidebar to see the screens with random demo data.")
    st.stop()

try:
    weather, w_report = p.clean_weather(raw_w)
    harvest, h_report = p.clean_harvest(raw_h)
except ValueError as e:
    st.error(str(e))
    st.stop()

feats, f_info = p.build_season_features(weather, harvest, window_days, low_max, moderate_max)
if feats.empty:
    st.error(
        "No season has enough weather data in its window. Check that the weather dates cover the "
        "harvest dates, or reduce the window length."
    )
    st.stop()

if using_demo:
    st.warning("SYNTHETIC DEMO DATA. Random values for testing the screens only. Do not report these results.")
has_labels = feats["risk"].notna().any()

st.title("AniAlert: Pre-Harvest Risk Dashboard")
tabs = st.tabs(
    [
        "1. Data Exploration",
        "2. Data Mining Analysis",
        "3. Interactive Visualization",
        "4. Interpretation and Insights",
        "5. Decision Support",
        "6. Reporting",
    ]
)

# Shared computations (small data, fast)
metrics, preds, cv_info = (None, None, "No risk labels in the data.")
importance = None
if has_labels:
    metrics, preds, cv_info = p.evaluate_classifiers(feats)
    if metrics is not None:
        importance = p.feature_importance(feats)
best_model = metrics.sort_values("F1 (macro)", ascending=False).iloc[0]["Model"] if metrics is not None else None

# ------------------------------------------------------------------ 1. Data Exploration
with tabs[0]:
    st.subheader("Dataset overview")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Weather days", f"{len(weather):,}")
    c2.metric("Seasons in file", len(harvest))
    c3.metric("Seasons analysed", len(feats))
    c4.metric("Weather range", f"{weather['date'].min():%b %Y} to {weather['date'].max():%b %Y}")
    if f_info["skipped_seasons"]:
        st.warning("Seasons skipped for too little weather data in the window: " + ", ".join(f_info["skipped_seasons"]))
    st.caption(
        f"Cleaning: {w_report['bad_dates']} weather rows with bad dates, {w_report['duplicate_dates']} duplicate dates, "
        f"{h_report['bad_dates']} season rows with bad harvest dates, {h_report['duplicate_seasons']} duplicate seasons removed."
    )

    st.subheader("Summary statistics")
    st.dataframe(weather.drop(columns="date").describe().round(2))

    st.subheader("Trends")
    monthly = weather.set_index("date").resample("MS")["rainfall_mm"].sum().reset_index()
    st.plotly_chart(
        px.bar(monthly, x="date", y="rainfall_mm", labels={"rainfall_mm": "Monthly rainfall (mm)", "date": ""}),
        
    )

    st.subheader("Distributions")
    var = st.selectbox("Weather variable", p.WEATHER_REQUIRED[1:], key="dist_var")
    st.plotly_chart(px.histogram(weather, x=var, nbins=40))

    st.subheader("Missing values")
    w_miss = weather.iloc[:, 1:].isna().sum()
    h_cols = [c for c in harvest.columns if c != "season_id"]
    h_miss = harvest[h_cols].isna().sum()
    miss = pd.DataFrame(
        {
            "file": ["weather"] * len(w_miss) + ["harvest"] * len(h_miss),
            "column": list(w_miss.index) + list(h_miss.index),
            "missing": list(w_miss.values) + list(h_miss.values),
            "percent": [round(100 * v / len(weather), 1) for v in w_miss.values]
            + [round(100 * v / len(harvest), 1) for v in h_miss.values],
        }
    )
    st.dataframe(miss, hide_index=True)
    st.caption("Missing weather values are not filled. Missing season features are filled with the median.")

# ------------------------------------------------------------------ 2. Data Mining Analysis
with tabs[1]:
    st.subheader("Classification: pre-harvest risk level")
    if metrics is None:
        st.warning(cv_info)
    else:
        st.caption(
            f"{cv_info}-fold stratified cross-validation on {int(feats['risk'].notna().sum())} labelled seasons. "
            "With few seasons these scores are unstable. Report them as they are."
        )
        st.dataframe(
            metrics.style.format({c: "{:.2f}" for c in metrics.columns if c != "Model"}),
            
            hide_index=True,
        )
        model_choice = st.selectbox("Show confusion matrix for", list(preds), index=list(preds).index(best_model))
        labelled = feats.dropna(subset=["risk"])
        cm = p.confusion_table(labelled["risk"].astype(str), preds[model_choice])
        st.plotly_chart(px.imshow(cm, text_auto=True, color_continuous_scale="Greens"))
        st.markdown("**Factors the Random Forest relied on most** (association, not proof of cause)")
        st.plotly_chart(
            px.bar(importance.sort_values("importance"), x="importance", y="label", orientation="h", labels={"label": ""}),
            
        )

    st.subheader("Clustering: weather patterns before harvest")
    if len(feats) < 4:
        st.warning("At least 4 seasons are needed for clustering.")
        cl_labels = None
    else:
        scan = p.cluster_scan(feats)
        s1, s2 = st.columns(2)
        s1.plotly_chart(px.line(scan, x="k", y="inertia", markers=True, title="Elbow method"))
        s2.plotly_chart(px.line(scan, x="k", y="silhouette", markers=True, title="Silhouette by k"))
        k = st.slider("Number of clusters (k)", 2, int(scan["k"].max()), min(3, int(scan["k"].max())))
        cl_labels, sil, dbi, coords = p.run_kmeans(feats, k)
        m1, m2 = st.columns(2)
        m1.metric("Silhouette score (higher is better)", f"{sil:.2f}")
        m2.metric("Davies-Bouldin index (lower is better)", f"{dbi:.2f}")
        plot_df = pd.DataFrame(
            {"PC1": coords[:, 0], "PC2": coords[:, 1], "cluster": [f"Cluster {l + 1}" for l in cl_labels], "season": feats["season_id"]}
        )
        st.plotly_chart(px.scatter(plot_df, x="PC1", y="PC2", color="cluster", hover_name="season"))

# ------------------------------------------------------------------ 3. Interactive Visualization
with tabs[2]:
    st.subheader("Filters")
    f1, f2 = st.columns(2)
    dmin, dmax = weather["date"].min().date(), weather["date"].max().date()
    date_range = f1.date_input("Date range", (dmin, dmax), min_value=dmin, max_value=dmax)
    variable = f2.selectbox("Weather variable", p.WEATHER_REQUIRED[1:], key="viz_var")
    view = feats.copy()
    if "variety" in view.columns and view["variety"].notna().any():
        varieties = st.multiselect("Rice variety", sorted(view["variety"].dropna().unique()), default=sorted(view["variety"].dropna().unique()))
        view = view[view["variety"].isin(varieties)]
    if isinstance(date_range, tuple) and len(date_range) == 2:
        wv = weather[(weather["date"].dt.date >= date_range[0]) & (weather["date"].dt.date <= date_range[1])]
    else:
        wv = weather
    st.plotly_chart(px.line(wv, x="date", y=variable, title=f"{variable} over time"))

    st.subheader("Compare seasons")
    chosen = st.multiselect("Seasons", list(view["season_id"]), default=list(view["season_id"])[:4])
    if chosen:
        feat_pick = st.selectbox("Measure", p.FEATURES, format_func=lambda f: p.FEATURE_LABELS[f])
        comp = view[view["season_id"].isin(chosen)]
        st.plotly_chart(
            px.bar(comp, x="season_id", y=feat_pick, color="risk" if has_labels else None, color_discrete_map=RISK_COLORS, labels={feat_pick: p.FEATURE_LABELS[feat_pick]}),
            
        )

    st.subheader("Drill down: one season")
    if len(view):
        sid = st.selectbox("Season", list(view["season_id"]), key="drill_season")
        row = feats[feats["season_id"] == sid].iloc[0]
        end = row["harvest_date"]
        win = weather[(weather["date"] >= end - pd.Timedelta(days=window_days)) & (weather["date"] < end)]
        d1, d2 = st.columns(2)
        d1.plotly_chart(px.bar(win, x="date", y="rainfall_mm", title="Daily rainfall before harvest"))
        d2.plotly_chart(px.line(win, x="date", y=["temp_max_c", "temp_min_c"], title="Temperature before harvest"))
        st.caption(f"Recorded risk: {row['risk'] if pd.notna(row['risk']) else 'not recorded'}")

# ------------------------------------------------------------------ 4. Interpretation and Insights
with tabs[3]:
    st.subheader("What the results suggest")
    st.caption("These are patterns in past data. They show association, not cause.")
    if importance is not None:
        top = list(importance["feature"].head(3))
        st.markdown("**Weather factors most associated with risk level**")
        for line in p.risk_comparison(feats, top):
            st.write("- " + line)
        st.write(
            f"- Best-performing classifier in cross-validation: **{best_model}** "
            f"(macro F1 {metrics.set_index('Model').loc[best_model, 'F1 (macro)']:.2f})."
        )
    else:
        st.info("Classification insights need labelled seasons with at least two risk classes.")
    if cl_labels is not None:
        st.markdown("**Weather clusters**")
        for line in p.describe_clusters(feats, cl_labels):
            st.write("- " + line)
        st.dataframe(p.cluster_profile(feats, cl_labels))
        if has_labels:
            tab = pd.crosstab([f"Cluster {l + 1}" for l in cl_labels], feats["risk"])
            st.markdown("**Risk levels within each cluster (number of seasons)**")
            st.dataframe(tab)

# ------------------------------------------------------------------ 5. Decision Support
with tabs[4]:
    st.subheader("Risk check for an upcoming harvest")
    if metrics is None:
        st.warning("Decision support needs a trained model. " + str(cv_info))
        recommended_text = None
    else:
        st.caption(
            "Enter the weather for the window before the planned harvest (observed so far, or an official forecast). "
            f"The model used is {best_model}."
        )
        cols = st.columns(4)
        inputs = {}
        for i, f in enumerate(p.FEATURES):
            med = float(feats[f].median())
            inputs[f] = cols[i % 4].number_input(p.FEATURE_LABELS[f], value=round(med, 1), key=f"in_{f}")
        model = p.fit_model(feats, best_model)
        x = pd.DataFrame([inputs])[p.FEATURES]
        pred = str(model.predict(x)[0])
        proba = dict(zip(model.classes_, model.predict_proba(x)[0]))
        a, b = st.columns([1, 2])
        a.metric("Priority", p.PRIORITY[pred])
        a.markdown(f"**Predicted risk: :{'green' if pred == 'low' else 'orange' if pred == 'moderate' else 'red'}[{pred}]**")
        b.plotly_chart(
            px.bar(x=list(proba.keys()), y=list(proba.values()), labels={"x": "Risk level", "y": "Probability"}, range_y=[0, 1]),
            
        )
        st.markdown("**Recommended management action**")
        st.caption("Default wording below is a placeholder. Validate and edit it with the Municipal Agriculture Office.")
        actions = {lvl: st.text_input(f"Action for {lvl} risk", value=p.DEFAULT_ACTIONS[lvl], key=f"act_{lvl}") for lvl in p.RISK_ORDER}
        recommended_text = actions[pred]
        st.success(recommended_text)
        st.markdown("**Optional SMS advisory (preview only, nothing is sent)**")
        st.code(f"AniAlert: {pred.upper()} pre-harvest weather risk. {recommended_text}")

    st.subheader("Past seasons by priority")
    if has_labels:
        rank = feats.dropna(subset=["risk"]).copy()
        rank["priority"] = rank["risk"].map(p.PRIORITY)
        rank["order"] = rank["risk"].map({r: i for i, r in enumerate(reversed(p.RISK_ORDER))})
        rank = rank.sort_values(["order", "total_rain_mm"], ascending=[True, False])
        st.dataframe(rank[["season_id", "priority", "risk", "total_rain_mm", "rainy_days", "max_wind_kph"]], hide_index=True)

# ------------------------------------------------------------------ 6. Reporting
with tabs[5]:
    st.subheader("Downloadable reports")
    out = feats.copy()
    if metrics is not None:
        model_full = p.fit_model(feats, best_model)
        out["model_prediction"] = model_full.predict(out[p.FEATURES])
    st.download_button("Season features and predictions (CSV)", out.to_csv(index=False).encode("utf-8"), "anialert_season_features.csv", "text/csv")
    if metrics is not None:
        st.download_button("Model evaluation (CSV)", metrics.round(3).to_csv(index=False).encode("utf-8"), "anialert_model_evaluation.csv", "text/csv")

    buf = io.StringIO()
    buf.write("# AniAlert Analysis Summary\n\n")
    if using_demo:
        buf.write("**SYNTHETIC DEMO DATA - not real results.**\n\n")
    buf.write(f"- Weather days: {len(weather)} ({weather['date'].min():%Y-%m-%d} to {weather['date'].max():%Y-%m-%d})\n")
    buf.write(f"- Seasons analysed: {len(feats)} (window: {window_days} days before harvest)\n")
    buf.write(f"- Risk cut-offs when loss_pct is used: low up to {low_max}%, moderate up to {moderate_max}%\n\n")
    if metrics is not None:
        buf.write("## Classification (cross-validated)\n\n```\n" + metrics.round(2).to_string(index=False) + "\n```\n\n")
        buf.write(f"Best model by macro F1: {best_model}\n\n## Weather factors most associated with risk\n\n")
        for line in p.risk_comparison(feats, list(importance["feature"].head(3))):
            buf.write(f"- {line}\n")
    if cl_labels is not None:
        buf.write("\n## Weather clusters\n\n")
        for line in p.describe_clusters(feats, cl_labels):
            buf.write(f"- {line}\n")
    buf.write("\n## Limits\n\nResults show associations in past data, not causes. They depend on the size and quality of the records and do not replace official PAGASA forecasts or warnings.\n")
    st.download_button("Summary report (Markdown)", buf.getvalue().encode("utf-8"), "anialert_summary.md", "text/markdown")
    st.text_area("Report preview", buf.getvalue(), height=300)
