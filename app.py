"""Economic Stability Index (ESI) dashboard.

Run locally:  streamlit run app.py
Expects "Cleaned Data for Training ALL.csv" next to this file (tab- or comma-separated,
one row per country and year), or lets you upload it from the sidebar.
The older World Bank wide format (Country Name, Series Name, one column per year) also works.
"""
import glob
import os
import re

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, silhouette_score)
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import MinMaxScaler
from sklearn.tree import DecisionTreeClassifier

st.set_page_config(page_title="Economic Stability Index", page_icon="📊", layout="wide")



def find_default_csv():
    """First CSV next to app.py that looks like the project data (spaces or underscores in the name)."""
    here = os.path.dirname(os.path.abspath(__file__))
    for pattern in ("Cleaned*Training*ALL*.csv", "Cleaned*Training*.csv"):
        found = sorted(glob.glob(os.path.join(here, pattern)))
        if found:
            return found[0]
    return None


DEFAULT_CSV = find_default_csv()

# Short display name -> series name in the World Bank file
SERIES = {
    "GDP growth": "GDP growth (annual %)",
    "Inflation": "Inflation, consumer prices (annual %)",
    "Unemployment": "Unemployment, total (% of total labor force) (modeled ILO estimate)",
    "Real interest rate": "Real interest rate (%)",
    "Trade": "Trade (% of GDP)",
    "Broad money": "Broad money (% of GDP)",
}
VOLATILITY = {"GDP volatility": "GDP growth", "Inflation volatility": "Inflation"}
# Same feature order as the notebook, so the dashboard reproduces its results exactly
FEATS = ["GDP growth", "Trade", "Broad money", "Real interest rate", "Unemployment", "Inflation",
         "GDP volatility", "Inflation volatility"]

# Signed weights from the project's ESI formula
WEIGHTS = {
    "GDP growth": 0.30, "Inflation": -0.20, "Unemployment": -0.15,
    "Real interest rate": -0.10, "Trade": 0.10, "Broad money": 0.05,
    "GDP volatility": -0.05, "Inflation volatility": -0.05,
}
CATS = ["Unstable", "Moderately Stable", "Stable"]
COLORS = {"Unstable": "#d64545", "Moderately Stable": "#e6a23c", "Stable": "#2e9e6b"}
CRISES = [(2008, 2009, "Global Financial Crisis"), (2020, 2020, "COVID-19")]


# ----------------------------------------------------------------------------
# Data pipeline (mirrors the notebook)
# ----------------------------------------------------------------------------
@st.cache_data(show_spinner="Loading data…")
def read_default_csv(path):
    return pd.read_csv(path, sep=None, engine="python")  # detects tab or comma


def from_wide(raw: pd.DataFrame) -> pd.DataFrame:
    """World Bank wide format -> country-year table with short column names."""
    year_cols = [c for c in raw.columns if re.match(r"^\s*(19|20)\d{2}", str(c))]
    long = raw.melt(id_vars=["Country Name", "Series Name"], value_vars=year_cols,
                    var_name="Year", value_name="Value")
    long["Year"] = long["Year"].astype(str).str.extract(r"((?:19|20)\d{2})")[0].astype(int)
    long["Value"] = pd.to_numeric(long["Value"], errors="coerce")
    panel = long.pivot_table(index=["Country Name", "Year"], columns="Series Name",
                             values="Value").reset_index()
    missing = [v for v in SERIES.values() if v not in panel.columns]
    if missing:
        raise ValueError(f"Missing series in file: {missing}")
    return panel.rename(columns={v: k for k, v in SERIES.items()})


def from_table(raw: pd.DataFrame) -> pd.DataFrame:
    """Already one row per country-year (columns: Country Name, year, one column per indicator)."""
    year_col = next((c for c in raw.columns if str(c).lower() == "year"), None)
    if year_col is None or "Country Name" not in raw.columns:
        raise ValueError("Expected columns 'Country Name' and 'year'.")
    panel = raw.rename(columns={year_col: "Year", **{v: k for k, v in SERIES.items()}})
    missing = [k for k in SERIES if k not in panel.columns]
    if missing:
        raise ValueError(f"Missing indicator columns: {missing}")
    panel["Year"] = pd.to_numeric(panel["Year"], errors="coerce")
    panel = panel.dropna(subset=["Year"]).copy()
    panel["Year"] = panel["Year"].astype(int)
    for c in SERIES:
        panel[c] = pd.to_numeric(panel[c], errors="coerce")
    return panel.drop_duplicates(["Country Name", "Year"])


@st.cache_data(show_spinner="Preparing data…")
def prepare(raw: pd.DataFrame) -> pd.DataFrame:
    """Country-year panel: interpolate gaps within each country and compute volatility features."""
    raw = raw.copy()
    raw.columns = [str(c).strip() for c in raw.columns]
    panel = from_wide(raw) if "Series Name" in raw.columns else from_table(raw)
    panel = panel.sort_values(["Country Name", "Year"]).reset_index(drop=True)

    base = list(SERIES)
    # Fill gaps inside each country only (never across countries)
    panel[base] = panel.groupby("Country Name")[base].transform(
        lambda s: s.interpolate(method="linear", limit_direction="both"))
    panel[base] = panel[base].fillna(panel[base].median())  # indicator missing for a whole country

    g = panel.groupby("Country Name")
    for name, col in VOLATILITY.items():
        panel[name] = g[col].transform(lambda s: s.rolling(3, min_periods=1).std()).fillna(0)
    return panel[["Country Name", "Year"] + FEATS]


@st.cache_data(show_spinner="Building index…")
def build_index(panel: pd.DataFrame, train_end: int, strict: bool, weights: tuple):
    """Scale, compute ESI, create categories and the next-year target.

    strict=True fits the scaler and the tercile cut-offs on training years only
    (no future information leaks into the test years).
    weights are the signed ESI weights, in FEATS order.
    """
    df = panel.copy()
    fit_idx = df.index[df["Year"] <= train_end] if strict else df.index
    scaler = MinMaxScaler().fit(df.loc[fit_idx, FEATS])
    scaled = pd.DataFrame(scaler.transform(df[FEATS]), columns=FEATS, index=df.index)

    w = pd.Series(dict(zip(FEATS, weights)))[FEATS]
    contrib = scaled * w
    df["ESI"] = contrib.sum(axis=1)

    lo, hi = np.quantile(df.loc[fit_idx, "ESI"], [1 / 3, 2 / 3])
    df["Category"] = pd.cut(df["ESI"], [-np.inf, lo, hi, np.inf], labels=CATS).astype(str)
    df["Next Category"] = df.groupby("Country Name")["Category"].shift(-1)
    return df, scaled, contrib, scaler, (float(lo), float(hi))


def make_models():
    return {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Decision Tree": DecisionTreeClassifier(max_depth=6, random_state=42),
        "Naive Bayes": GaussianNB(),
        "Random Forest": RandomForestClassifier(n_estimators=200, max_depth=8, random_state=42),
    }


@st.cache_data(show_spinner="Training models…")
def run_models(X_tr, y_tr, X_te, y_te):
    out = {}
    for name, model in make_models().items():
        model.fit(X_tr, y_tr)
        pred = model.predict(X_te)
        rep = classification_report(y_te, pred, labels=CATS, output_dict=True, zero_division=0)
        out[name] = dict(
            model=model,
            accuracy=accuracy_score(y_te, pred),
            f1=rep["weighted avg"]["f1-score"],
            report=pd.DataFrame(rep).T,
            cm=confusion_matrix(y_te, pred, labels=CATS),
        )
    return out


@st.cache_data(show_spinner="Training forecasting model…")
def final_forest(X, y):
    return make_models()["Random Forest"].fit(X, y)


@st.cache_data(show_spinner="Clustering…")
def cluster(scaled: pd.DataFrame, k: int):
    km = KMeans(n_clusters=k, random_state=42, n_init=10).fit(scaled)
    sil = silhouette_score(scaled, km.labels_, sample_size=min(3000, len(scaled)), random_state=42)
    xy = PCA(n_components=2, random_state=42).fit_transform(scaled)
    return km.labels_, sil, xy


def category_of(esi, cuts):
    return CATS[0] if esi <= cuts[0] else CATS[1] if esi <= cuts[1] else CATS[2]


# ----------------------------------------------------------------------------
# Sidebar
# ----------------------------------------------------------------------------
st.sidebar.title("📊 ESI Dashboard")
upload = st.sidebar.file_uploader("Upload data (optional)", type="csv",
                                  help="One row per country and year, with the six indicator columns. "
                                       "Tab- or comma-separated.")
if upload is not None:
    raw = pd.read_csv(upload, sep=None, engine="python")
elif DEFAULT_CSV is not None:
    raw = read_default_csv(DEFAULT_CSV)
else:
    st.title("Economic Stability Index")
    st.warning("Place **Cleaned Data for Training ALL.csv** next to `app.py`, or upload it from the sidebar.")
    st.stop()

try:
    panel = prepare(raw)
except Exception as e:  # noqa: BLE001
    st.error(f"Could not read the dataset: {e}")
    st.stop()

y0, y1 = int(panel["Year"].min()), int(panel["Year"].max())
default_end = 2018 if y0 + 3 <= 2018 <= y1 - 2 else max(y0 + 3, y1 - 6)

page = st.sidebar.radio("Page", ["Overview", "Country explorer", "Rankings & crises",
                                 "Model performance", "Country backtest", "Forecast & what-if",
                                 "Clusters", "Methodology"])
st.sidebar.markdown("**Settings**")
train_end = st.sidebar.slider("Last training year", y0 + 3, y1 - 2, default_end,
                              help="Years after this are used for testing.")
strict = st.sidebar.toggle("Leakage-free scaling & cut-offs", value=True,
                           help="On: scaler and tercile cut-offs are fitted on training years only. "
                                "Off: fitted on all years (as in the original notebook).")



def reset_weights():
    for f in FEATS:
        st.session_state[f"w_{f}"] = WEIGHTS[f]


with st.sidebar.expander("ESI weights"):
    st.caption("Signed weights: positive raises the index, negative lowers it. "
               "Every page and model updates when you change them.")
    for f in FEATS:
        st.slider(f, -0.50, 0.50, WEIGHTS[f], 0.01, key=f"w_{f}")
    st.button("Reset to project weights", on_click=reset_weights)
active_w = {f: round(float(st.session_state[f"w_{f}"]), 4) for f in FEATS}
custom_w = any(abs(active_w[f] - WEIGHTS[f]) > 1e-6 for f in FEATS)
if custom_w:
    st.sidebar.warning("Custom weights are active.")

df, scaled, contrib, scaler, cuts = build_index(panel, train_end, strict,
                                                tuple(active_w[f] for f in FEATS))
labeled = df["Next Category"].notna()
tr = labeled & (df["Year"] <= train_end)
te = labeled & (df["Year"] > train_end)

st.sidebar.caption(f"{df['Country Name'].nunique()} countries · {y0}–{y1} · {len(df):,} country-years")


def get_results():
    """Train the four classifiers on the training years (cached). Stops the page if data is insufficient."""
    if te.sum() == 0 or tr.sum() == 0 or df.loc[tr, "Next Category"].nunique() < 2:
        st.warning("Not enough data in the training or test period. Adjust the training year in the sidebar.")
        st.stop()
    return run_models(scaled[tr], df.loc[tr, "Next Category"], scaled[te], df.loc[te, "Next Category"])


def style_cat(fig):
    fig.update_layout(margin=dict(l=10, r=10, t=40, b=10), legend_title_text="")
    return fig


# ----------------------------------------------------------------------------
# Pages
# ----------------------------------------------------------------------------
if page == "Overview":
    st.title("Economic Stability Index")
    st.caption("Eight macroeconomic indicators combined into one score, grouped into three stability "
               "categories, and used to forecast next year's category.")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Countries", df["Country Name"].nunique())
    c2.metric("Years", f"{y0}–{y1}")
    c3.metric("Training / test rows", f"{tr.sum():,} / {te.sum():,}")
    c4.metric("Tercile cut-offs", f"{cuts[0]:.3f} · {cuts[1]:.3f}")

    yr = st.slider("Year", y0, y1, y1)
    d = df[df["Year"] == yr]
    left, right = st.columns([2, 1])
    fig = px.choropleth(d, locations="Country Name", locationmode="country names", color="ESI",
                        hover_name="Country Name", hover_data={"Category": True, "ESI": ":.3f"},
                        color_continuous_scale="RdYlGn", title=f"ESI by country, {yr}")
    fig.update_layout(margin=dict(l=0, r=0, t=40, b=0), coloraxis_colorbar_title="ESI")
    left.plotly_chart(fig, width="stretch")
    counts = d["Category"].value_counts().reindex(CATS).fillna(0).reset_index()
    counts.columns = ["Category", "Countries"]
    fig = px.bar(counts, x="Category", y="Countries", color="Category", color_discrete_map=COLORS,
                 title=f"Categories in {yr}")
    right.plotly_chart(style_cat(fig).update_layout(showlegend=False), width="stretch")
    st.caption("Map matches World Bank country names to the map's names; a few territories may not appear.")

    avg = df.groupby("Year")["ESI"].mean().reset_index()
    st.plotly_chart(style_cat(px.line(avg, x="Year", y="ESI", markers=True, title="Average ESI across all countries")),
                    width="stretch")

elif page == "Country explorer":
    st.title("Country explorer")
    countries = sorted(df["Country Name"].unique())
    default = ["Pakistan"] if "Pakistan" in countries else countries[:1]
    chosen = st.multiselect("Countries", countries, default=default)
    if not chosen:
        st.info("Pick at least one country.")
        st.stop()

    d = df[df["Country Name"].isin(chosen)]
    a, b = st.columns(2)
    a.plotly_chart(style_cat(px.line(d, x="Year", y="ESI", color="Country Name", markers=True,
                                     title="ESI over time")), width="stretch")
    ind = b.selectbox("Indicator", FEATS)
    b.plotly_chart(style_cat(px.line(d, x="Year", y=ind, color="Country Name", markers=True,
                                     title=f"{ind} over time")), width="stretch")

    st.subheader("What drives the score?")
    one = st.selectbox("Country", chosen)
    dd = df[df["Country Name"] == one]
    c = contrib.loc[dd.index].copy()
    c["Year"] = dd["Year"].values
    long = c.melt(id_vars="Year", var_name="Component", value_name="Contribution")
    fig = px.bar(long, x="Year", y="Contribution", color="Component",
                 title=f"{one}: weighted contribution of each indicator to ESI")
    fig.add_trace(go.Scatter(x=dd["Year"], y=dd["ESI"], mode="lines+markers", name="ESI",
                             line=dict(color="black", width=2)))
    st.plotly_chart(style_cat(fig), width="stretch")
    st.caption("Bars above zero raise the index, bars below zero lower it. Contributions are scaled values × signed weights.")

    with st.expander("Data table"):
        st.dataframe(d[["Country Name", "Year"] + FEATS + ["ESI", "Category"]].round(3), width="stretch")

elif page == "Rankings & crises":
    st.title("Rankings & crisis periods")
    r1, r2 = st.columns([1, 2])
    span = r1.slider("Years to average", y0, y1, (y0, y1))
    max_n = max(4, df["Country Name"].nunique() // 2)
    n = r1.slider("Countries shown", 3, max_n, min(10, max_n))
    sub = df[df["Year"].between(*span)]
    rank = sub.groupby("Country Name")["ESI"].mean().sort_values(ascending=False)
    top = rank.head(n).reset_index().assign(Group="Most stable")
    bottom = rank.tail(n).reset_index().assign(Group="Least stable")
    both = pd.concat([top, bottom])
    fig = px.bar(both, x="ESI", y="Country Name", color="Group", orientation="h",
                 color_discrete_map={"Most stable": COLORS["Stable"], "Least stable": COLORS["Unstable"]},
                 title=f"Average ESI, {span[0]}–{span[1]}")
    fig.update_yaxes(categoryorder="total ascending")
    r2.plotly_chart(style_cat(fig), width="stretch")

    st.subheader("Global stability through the crises")
    extra = st.multiselect("Compare with countries", sorted(df["Country Name"].unique()),
                           default=["Pakistan"] if "Pakistan" in set(df["Country Name"]) else [])
    glob = df.groupby("Year")["ESI"].mean().reset_index().assign(Series="Global average")
    pieces = [glob] + [df[df["Country Name"] == c][["Year", "ESI"]].assign(Series=c) for c in extra]
    fig = px.line(pd.concat(pieces), x="Year", y="ESI", color="Series", markers=True)
    for s, e, label in CRISES:
        if s <= y1 and e >= y0:
            fig.add_vrect(x0=s - 0.5, x1=e + 0.5, fillcolor="grey", opacity=0.15, line_width=0,
                          annotation_text=label, annotation_position="top left")
    st.plotly_chart(style_cat(fig), width="stretch")

    with st.expander("Full ranking & download"):
        full = rank.reset_index()
        full.insert(0, "Rank", range(1, len(full) + 1))
        st.dataframe(full.round(4), width="stretch", hide_index=True)
        st.download_button("Download processed dataset (CSV)", df.to_csv(index=False).encode(),
                           "esi_output.csv", "text/csv")

elif page == "Model performance":
    st.title("Model performance")
    st.caption(f"Trained on {y0}–{train_end}, tested on {train_end + 1}–{y1}. "
               "Task: predict next year's stability category from this year's indicators.")
    res = get_results()
    y_tr, y_te = df.loc[tr, "Next Category"], df.loc[te, "Next Category"]

    rows = [{"Model": k, "Accuracy": v["accuracy"], "Weighted F1": v["f1"]} for k, v in res.items()]
    persist = df.loc[te, "Category"]
    rows.append({"Model": "Baseline: same category as this year", "Accuracy": accuracy_score(y_te, persist), "Weighted F1": np.nan})
    rows.append({"Model": "Baseline: most common class", "Accuracy": float((y_te == y_tr.mode()[0]).mean()), "Weighted F1": np.nan})
    table = pd.DataFrame(rows)

    a, b = st.columns([1, 1])
    a.dataframe(table.style.format({"Accuracy": "{:.3f}", "Weighted F1": "{:.3f}"}, na_rep="–"),
                width="stretch", hide_index=True)
    fig = px.bar(table, x="Accuracy", y="Model", orientation="h", title="Test accuracy")
    fig.update_xaxes(range=[0, 1])
    b.plotly_chart(style_cat(fig), width="stretch")
    st.info("Categories are built from ESI, and ESI is a fixed formula of the same indicators the models see. "
            "Compare each model with the *same category as this year* baseline: a model only adds value if it beats it.")

    pick = st.selectbox("Inspect a model", list(res))
    c1, c2 = st.columns(2)
    c1.markdown("**Classification report**")
    c1.dataframe(res[pick]["report"].round(3), width="stretch")
    fig = px.imshow(res[pick]["cm"], x=CATS, y=CATS, text_auto=True, color_continuous_scale="Blues",
                    labels=dict(x="Predicted", y="Actual", color="Count"), title="Confusion matrix")
    c2.plotly_chart(style_cat(fig), width="stretch")

    rf = res["Random Forest"]["model"]
    imp = pd.DataFrame({"Feature": FEATS, "Importance": rf.feature_importances_}).sort_values("Importance")
    st.plotly_chart(style_cat(px.bar(imp, x="Importance", y="Feature", orientation="h",
                                     title="Random Forest feature importance")), width="stretch")
    st.caption("Importance shows what the model relies on, not what causes stability.")

elif page == "Country backtest":
    st.title("Country backtest")
    st.caption("For each year, the category the model predicted a year earlier versus what actually happened.")
    res = get_results()
    countries = sorted(df["Country Name"].unique())
    c1, c2 = st.columns(2)
    country = c1.selectbox("Country", countries,
                           index=countries.index("Pakistan") if "Pakistan" in countries else 0)
    mname = c2.selectbox("Model", list(res), index=list(res).index("Random Forest"))
    model = res[mname]["model"]

    d = df[(df["Country Name"] == country) & labeled].copy()
    if d.empty:
        st.info("No labelled years for this country.")
        st.stop()
    d["Predicted"] = model.predict(scaled.loc[d.index])
    d["Actual"] = d["Next Category"]
    d["Target year"] = d["Year"] + 1
    d["Period"] = np.where(d["Year"] > train_end, "Test (unseen)", "Training (in-sample)")
    d["Correct"] = d["Predicted"] == d["Actual"]
    t = d[d["Period"] == "Test (unseen)"]

    m1, m2 = st.columns(2)
    m1.metric("Test-period accuracy", f"{t['Correct'].mean():.0%}" if len(t) else "–",
              help="Only years the model never saw during training.")
    m2.metric("Years predicted correctly (test)", f"{int(t['Correct'].sum())} / {len(t)}")

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=d["Target year"], y=d["Actual"], mode="lines+markers", name="Actual",
                             line=dict(color="black", width=2)))
    fig.add_trace(go.Scatter(x=d["Target year"], y=d["Predicted"], mode="markers",
                             name="Predicted (green = correct, red = wrong)",
                             marker=dict(symbol="x", size=12, line=dict(width=2),
                                         color=d["Correct"].map({True: COLORS["Stable"], False: COLORS["Unstable"]}))))
    fig.add_vline(x=train_end + 1.5, line_dash="dash", line_color="grey",
                  annotation_text="test period", annotation_position="top right")
    fig.update_yaxes(categoryorder="array", categoryarray=CATS)
    fig.update_layout(title=f"{country}: actual vs predicted stability category", xaxis_title="Year predicted")
    st.plotly_chart(style_cat(fig), width="stretch")
    st.caption("Points left of the dashed line were part of the model's training data, so they flatter the model. "
               "Judge it on the test period.")

    show = d[["Target year", "Period", "Actual", "Predicted", "Correct"]].reset_index(drop=True)
    st.dataframe(show, width="stretch", hide_index=True)
    st.download_button("Download backtest (CSV)", show.to_csv(index=False).encode(),
                       f"backtest_{country}.csv", "text/csv")

elif page == "Forecast & what-if":
    st.title("Forecast & what-if")
    if df.loc[labeled, "Next Category"].nunique() < 2:
        st.warning("Not enough labelled data to train a forecasting model.")
        st.stop()
    rf = final_forest(scaled[labeled], df.loc[labeled, "Next Category"])
    tab1, tab2 = st.tabs(["Latest forecast", "What-if scenario"])

    with tab1:
        latest = df.loc[df.groupby("Country Name")["Year"].idxmax()]
        proba = pd.DataFrame(rf.predict_proba(scaled.loc[latest.index]), columns=rf.classes_, index=latest.index)
        out = pd.DataFrame({
            "Country": latest["Country Name"], "Last year": latest["Year"], "ESI": latest["ESI"].round(3),
            "Current category": latest["Category"],
            "Forecast (next year)": proba.idxmax(axis=1), "Confidence": proba.max(axis=1).round(2),
        }).sort_values("ESI", ascending=False)
        pick = st.multiselect("Filter forecast", CATS, default=CATS)
        out = out[out["Forecast (next year)"].isin(pick)]
        st.dataframe(out, width="stretch", hide_index=True)
        st.download_button("Download forecast (CSV)", out.to_csv(index=False).encode(),
                           "esi_forecast.csv", "text/csv")
        fc = out["Forecast (next year)"].value_counts().reindex(CATS).fillna(0).reset_index()
        fc.columns = ["Category", "Countries"]
        st.plotly_chart(style_cat(px.bar(fc, x="Category", y="Countries", color="Category",
                                         color_discrete_map=COLORS, title="Forecast categories")
                                  .update_layout(showlegend=False)), width="stretch")
        st.caption("Random Forest trained on all labelled years. A forecast is a statistical estimate, not a guarantee.")

    with tab2:
        st.write("Set this year's indicators to see the resulting index and next year's predicted category.")
        cols = st.columns(2)
        vals = {}
        for i, f in enumerate(FEATS):
            lo, hi = df[f].quantile([0.01, 0.99])
            if hi <= lo:
                hi = lo + 1.0
            vals[f] = cols[i % 2].slider(f, float(lo), float(hi), float(df[f].median()))
        x = pd.DataFrame([vals])[FEATS]
        xs = pd.DataFrame(scaler.transform(x), columns=FEATS)
        esi = float((xs.iloc[0] * pd.Series(active_w)[FEATS]).sum())
        p = pd.Series(rf.predict_proba(xs)[0], index=rf.classes_).reindex(CATS).fillna(0)
        m1, m2, m3 = st.columns(3)
        m1.metric("ESI", f"{esi:.3f}")
        m2.metric("Current category", category_of(esi, cuts))
        m3.metric("Predicted next year", p.idxmax())
        fig = px.bar(p.reset_index().rename(columns={"index": "Category", 0: "Probability"}),
                     x="Category", y="Probability", color="Category", color_discrete_map=COLORS,
                     title="Predicted probability of next year's category")
        fig.update_yaxes(range=[0, 1])
        st.plotly_chart(style_cat(fig).update_layout(showlegend=False), width="stretch")

elif page == "Clusters":
    st.title("Clusters of similar economies")
    st.caption("Unsupervised K-Means on the scaled indicators (no stability labels used).")
    k = st.slider("Number of clusters", 2, 8, 5)
    labels, sil, xy = cluster(scaled, k)
    st.metric("Silhouette score", f"{sil:.3f}", help="Closer to 1 = better separated clusters.")
    plot = df[["Country Name", "Year", "ESI", "Category"]].copy()
    plot["Cluster"] = labels.astype(str)
    plot["PC1"], plot["PC2"] = xy[:, 0], xy[:, 1]
    fig = px.scatter(plot, x="PC1", y="PC2", color="Cluster", hover_data=["Country Name", "Year", "ESI"],
                     opacity=0.7, title="Country-years projected to 2D (PCA)")
    st.plotly_chart(style_cat(fig), width="stretch")

    prof = df[FEATS + ["ESI"]].assign(Cluster=labels).groupby("Cluster").mean().round(2)
    prof.insert(0, "Country-years", pd.Series(labels).value_counts().sort_index())
    st.markdown("**Cluster profiles (average raw values)**")
    st.dataframe(prof, width="stretch")

else:  # Methodology
    st.title("Methodology")
    st.caption("Project by Musa Khan · Problem Solving With Data Science")

    st.markdown(f"""
**Goal.** Combine several macroeconomic indicators into one comparable score, the Economic Stability Index (ESI),
group country-years into three stability categories, and forecast each country's category for the following year.

**Data.** Annual country-level indicators, {y0}–{y1} ({df["Country Name"].nunique()} countries, {len(df):,} country-years),
(World Bank indicators).
""")

    st.subheader("1. Pipeline")
    st.markdown(f"""
1. **Reshape** the wide table (one column per year) into one row per country and year.
2. **Fill gaps** by linear interpolation within each country; leading and trailing gaps take the nearest value.
3. **Engineer volatility**: 3-year rolling standard deviation of GDP growth and of inflation.
4. **Scale** every indicator to 0–1 (Min-Max). With *leakage-free* on, the scaling range comes from years up to {train_end} only.
5. **Compute ESI** as a signed weighted sum of the scaled values.
6. **Categorise** with terciles of ESI: bottom third *Unstable*, middle *Moderately Stable*, top third *Stable*.
   Current cut-offs: {cuts[0]:.3f} and {cuts[1]:.3f}.
7. **Create the target**: the category of the *next* year, within each country.
8. **Split by time**: train on {y0}–{train_end}, test on {train_end + 1}–{y1}.
""")

    st.subheader("2. The index")
    st.latex(r"ESI = \sum_{i} w_i \cdot x_i^{scaled}")
    meaning = {
        "GDP growth": "Economic performance", "Inflation": "Price stability",
        "Unemployment": "Labour-market conditions", "Real interest rate": "Real borrowing and saving conditions",
        "Trade": "Openness to international trade (% of GDP)", "Broad money": "Monetary depth (% of GDP)",
        "GDP volatility": "Fluctuation in growth", "Inflation volatility": "Fluctuation in prices",
    }
    wt = pd.DataFrame({"Indicator": FEATS, "Measures": [meaning[f] for f in FEATS],
                       "Project weight": [WEIGHTS[f] for f in FEATS],
                       "Active weight": [active_w[f] for f in FEATS]})
    st.dataframe(wt, width="stretch", hide_index=True)
    st.caption("Positive weights raise the index, negative weights lower it. Change the active weights in the sidebar "
               "to see how sensitive the rankings and categories are to these choices.")

    st.subheader("3. Models and evaluation")
    st.markdown("""
Four supervised classifiers predict next year's category: **Logistic Regression** (baseline), **Decision Tree**
(max depth 6), **Gaussian Naive Bayes** and **Random Forest** (200 trees, depth 8). They are scored with accuracy,
precision, recall, F1 and a confusion matrix, and compared with a simple baseline that predicts no change.
**K-Means** groups similar country-years without using the labels, and the silhouette score measures how well separated they are.
""")

    st.subheader("4. Limitations")
    st.markdown("""
- Categories are **relative**: they describe a country compared with the rest of the dataset, not an absolute standard.
- The weights are a modelling choice, not estimated from data. Treat the index as a transparent summary, not an official rating.
- Categories come from a formula of the same indicators the models use, so high accuracy partly reflects learning that formula.
- Feature importance and correlations describe patterns, not causes.
- Any missing values are filled by interpolation within each country, which is an estimate rather than observed data.
- The last year in the data has no next year, so it is used for the forecast but not for training or testing.
""")
