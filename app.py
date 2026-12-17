"""Economic Stability Index (ESI) dashboard.

Run locally:  streamlit run app.py
Expects "Cleaned Data for Training ALL.csv" next to this file (tab- or comma-separated,
one row per country and year), or lets you upload it from the sidebar.
The older World Bank wide format (Country Name, Series Name, one column per year) also works.

"Add a country" in the sidebar takes a file with only the new country's rows. By default every
model is retrained with it; "Score only" rates it with the existing scaling, cut-offs and models.
Uploads last for the browser session. To keep them, download the combined CSV from the
"New country" page and replace the project CSV in the repository with it.
"""
import glob
import html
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
from sklearn.inspection import permutation_importance
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import MinMaxScaler
from sklearn.tree import DecisionTreeClassifier

st.set_page_config(page_title="Economic Stability Index", page_icon="📊", layout="wide")
px.defaults.color_discrete_sequence = ["#1f7a8c", "#e6a23c", "#7b5ea7", "#d64545", "#2e9e6b", "#3b82c4", "#e07a9b", "#6c757d"]

st.markdown("""
<style>
.block-container {padding-top: 1.5rem;}
.hero {background: linear-gradient(120deg, #0f4c5c 0%, #2a7f9e 55%, #4cb5a0 100%); border-radius: 16px;
       padding: 1.3rem 1.7rem; margin: 0 0 1.2rem 0; box-shadow: 0 4px 14px rgba(15,76,92,.25);}
.hero-title {font-size: 2rem; font-weight: 700; color: #ffffff; line-height: 1.2;}
.hero-sub {color: rgba(255,255,255,.92); font-size: 1rem; margin-top: .35rem;}
[data-testid="stMetric"] {background: rgba(127,127,127,.07); border: 1px solid rgba(127,127,127,.18);
       border-left: 5px solid #1f7a8c; border-radius: 12px; padding: .7rem 1rem;}
[data-testid="stColumn"]:nth-child(2) [data-testid="stMetric"], [data-testid="column"]:nth-child(2) [data-testid="stMetric"] {border-left-color: #3b82c4;}
[data-testid="stColumn"]:nth-child(3) [data-testid="stMetric"], [data-testid="column"]:nth-child(3) [data-testid="stMetric"] {border-left-color: #e6a23c;}
[data-testid="stColumn"]:nth-child(4) [data-testid="stMetric"], [data-testid="column"]:nth-child(4) [data-testid="stMetric"] {border-left-color: #7b5ea7;}
.catcard {border-left: 6px solid; border-radius: 10px; padding: .6rem .9rem; background: rgba(127,127,127,.07);}
.catcard span {opacity: .75; font-size: .9rem;}
div.stButton > button {border-radius: 10px; border: 1px solid rgba(31,122,140,.55); font-weight: 600;}
div.stButton > button:hover {border-color: #1f7a8c; color: #1f7a8c; transform: translateY(-1px);}
</style>
""", unsafe_allow_html=True)


def header(title, subtitle=""):
    st.markdown(f'<div class="hero"><div class="hero-title">{html.escape(title)}</div>'
                f'<div class="hero-sub">{html.escape(subtitle)}</div></div>', unsafe_allow_html=True)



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
def read_table(source):
    """Read a tab- or comma-separated file (path or uploaded file)."""
    if hasattr(source, "read"):
        source.seek(0)
        head = source.readline()
        source.seek(0)
    else:
        with open(source, "rb") as fh:
            head = fh.readline()
    tab = (b"\t" if isinstance(head, bytes) else "\t") in head
    # sep=None can misread tab files here, because the column names themselves contain commas
    return pd.read_csv(source, sep="\t" if tab else None, engine="python")


@st.cache_data(show_spinner="Loading data…")
def read_default_csv(path):
    return read_table(path)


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


def load_panel(raw: pd.DataFrame) -> pd.DataFrame:
    """Either file format -> country-year rows, gaps not yet filled."""
    raw = raw.copy()
    raw.columns = [str(c).strip() for c in raw.columns]
    panel = from_wide(raw) if "Series Name" in raw.columns else from_table(raw)
    panel = panel.dropna(subset=["Country Name"]).copy()
    panel["Country Name"] = panel["Country Name"].astype(str).str.strip()
    return panel[["Country Name", "Year"] + list(SERIES)]


def engineer(panel: pd.DataFrame, fill: pd.Series = None) -> pd.DataFrame:
    """Interpolate gaps within each country and compute volatility features.

    fill: values for an indicator a country never reports (default: medians of this panel).
    """
    panel = panel.sort_values(["Country Name", "Year"]).reset_index(drop=True)

    base = list(SERIES)
    # Fill gaps inside each country only (never across countries)
    panel[base] = panel.groupby("Country Name")[base].transform(
        lambda s: s.interpolate(method="linear", limit_direction="both"))
    # indicator missing for a whole country
    panel[base] = panel[base].fillna(panel[base].median() if fill is None else fill)

    g = panel.groupby("Country Name")
    for name, col in VOLATILITY.items():
        panel[name] = g[col].transform(lambda s: s.rolling(3, min_periods=1).std()).fillna(0)
    return panel[["Country Name", "Year"] + FEATS]


@st.cache_data(show_spinner="Preparing data…")
def prepare(raw: pd.DataFrame) -> pd.DataFrame:
    return engineer(load_panel(raw))


def read_new_countries(files, existing):
    """Read the "Add a country" files. Returns (rows, notes); countries already in the data are skipped."""
    known = {str(c).strip().casefold() for c in existing}
    pieces, notes = [], []
    for f in files:
        try:
            part = load_panel(read_table(f))
        except Exception as e:  # noqa: BLE001
            notes.append(f"{f.name}: could not be read ({e})")
            continue
        for name, rows in part.groupby("Country Name"):
            if name.casefold() in known:
                notes.append(f"{name}: already in the data, so it was skipped.")
            elif rows[list(SERIES)].isna().all().all():
                notes.append(f"{name}: no numeric indicator values, so it was skipped.")
            else:
                known.add(name.casefold())
                pieces.append(rows)
                empty = [c for c in SERIES if rows[c].isna().all()]
                if empty:
                    notes.append(f"{name}: no values for {', '.join(empty)}; "
                                 "the median of the existing data is used instead.")
                if len(rows) < 3:
                    notes.append(f"{name}: only {len(rows)} year(s), so its volatility and forecast are weak.")
    new = pd.concat(pieces, ignore_index=True) if pieces else None
    return new, notes


def combined_csv(base_raw: pd.DataFrame, new_panel: pd.DataFrame) -> bytes:
    """Project file plus the new rows, comma-separated, ready to replace the CSV in the repository."""
    base = base_raw.copy()
    base.columns = [str(c).strip() for c in base.columns]
    year_col = next(c for c in base.columns if c.lower() == "year")
    names = {k: (v if v in base.columns else k) for k, v in SERIES.items()}
    rows = new_panel.rename(columns={"Year": year_col, **names})
    out = pd.concat([base, rows.reindex(columns=base.columns)], ignore_index=True)
    return out.to_csv(index=False).encode()


@st.cache_data(show_spinner="Building index…")
def build_index(panel: pd.DataFrame, train_end: int, strict: bool, weights: tuple, reference: tuple):
    """Scale, compute ESI, create categories and the next-year target.

    strict=True fits the scaler and the tercile cut-offs on training years only
    (no future information leaks into the test years).
    weights are the signed ESI weights, in FEATS order.
    reference marks the rows allowed to set the scaling range and cut-offs.
    """
    df = panel.copy()
    ref = np.array(reference, dtype=bool)
    fit_idx = df.index[ref & (df["Year"] <= train_end).to_numpy()] if strict else df.index[ref]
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


@st.cache_data(show_spinner="Measuring test-year importance…")
def perm_importance(_model, X_te, y_te, key):
    """Accuracy drop when each feature is shuffled on the unseen test years (key only controls caching)."""
    r = permutation_importance(_model, X_te, y_te, n_repeats=10, random_state=42, scoring="accuracy")
    return r.importances_mean


@st.cache_data(show_spinner="Training forecasting model…")
def final_forest(X, y):
    return make_models()["Random Forest"].fit(X, y)


@st.cache_data(show_spinner="Clustering…")
def cluster(scaled: pd.DataFrame, k: int, reference: tuple):
    fit = scaled[np.array(reference, dtype=bool)]
    km = KMeans(n_clusters=k, random_state=42, n_init=10).fit(fit)
    sil = silhouette_score(fit, km.labels_, sample_size=min(3000, len(fit)), random_state=42)
    pca = PCA(n_components=2, random_state=42).fit(fit)
    return km.predict(scaled), sil, pca.transform(scaled)


def category_of(esi, cuts):
    return CATS[0] if esi <= cuts[0] else CATS[1] if esi <= cuts[1] else CATS[2]


# ----------------------------------------------------------------------------
# Sidebar
# ----------------------------------------------------------------------------
st.sidebar.title("📊 ESI Dashboard")
upload = st.sidebar.file_uploader("Replace the whole dataset (optional)", type="csv",
                                  help="One row per country and year, with the six indicator columns. "
                                       "Tab- or comma-separated.")
if upload is not None:
    raw = read_table(upload)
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

by0, by1 = int(panel["Year"].min()), int(panel["Year"].max())  # years of the existing data
default_end = 2018 if by0 + 3 <= 2018 <= by1 - 2 else max(by0 + 3, by1 - 6)

st.sidebar.markdown("**Add a country**")
new_files = st.sidebar.file_uploader("New country data (CSV)", type="csv", accept_multiple_files=True,
                                     help="Only the new country's rows: Country Name, year and the six indicators.")
template = pd.DataFrame(columns=["Country Name", "Country Code", "year"] + list(SERIES.values()))
st.sidebar.download_button("Download blank template", template.to_csv(index=False).encode(),
                           "new_country_template.csv", "text/csv")
score_only = st.sidebar.toggle("Score only (don't retrain)", value=False,
                               help="Off: the new country is used for scaling, cut-offs and model training. "
                                    "On: it is rated with the existing ones and other countries' results stay the same.")

base_panel, new_panel, new_countries = panel, None, []
if new_files:
    new_rows, notes = read_new_countries(new_files, base_panel["Country Name"].unique())
    for note in notes:
        st.sidebar.warning(note)
    if new_rows is not None:
        medians = base_panel[list(SERIES)].median()
        new_panel = engineer(new_rows, fill=medians)
        new_countries = sorted(new_panel["Country Name"].unique())
        if score_only:
            panel = pd.concat([base_panel, new_panel], ignore_index=True)
        else:  # same processing as if the rows were already in the project CSV
            panel = engineer(pd.concat([load_panel(raw), new_rows], ignore_index=True))
            new_panel = panel[panel["Country Name"].isin(new_countries)]
        st.sidebar.success(f"Added: {', '.join(new_countries)} "
                           f"({'scored only' if score_only else 'used for training'})")
y0, y1 = int(panel["Year"].min()), int(panel["Year"].max())
# Rows that may influence scaling, cut-offs, models and global averages
is_ref = ~panel["Country Name"].isin(new_countries) if score_only else pd.Series(True, index=panel.index)

PAGES = {
    "🏠 Overview": "Overview", "🌍 Country explorer": "Country explorer",
    "📋 Country report card": "Country report card", "🏆 Rankings & crises": "Rankings & crises",
    "🤖 Model performance": "Model performance", "🔁 Country backtest": "Country backtest",
    "🔮 Forecast & what-if": "Forecast & what-if", "🧩 Clusters": "Clusters", "📘 Methodology": "Methodology",
}
if new_countries:
    PAGES["🆕 New country"] = "New country"
elif st.session_state.get("page_choice") == "🆕 New country":
    st.session_state["page_choice"] = "🏠 Overview"


def go_to(label):
    st.session_state["page_choice"] = label


page = PAGES[st.sidebar.radio("Page", list(PAGES), key="page_choice")]
st.sidebar.markdown("**Settings**")
train_end = st.sidebar.slider("Last training year", by0 + 3, by1 - 2, default_end,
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
                                                tuple(active_w[f] for f in FEATS), tuple(is_ref))
ref = df[is_ref]
labeled = df["Next Category"].notna() & is_ref
tr = labeled & (df["Year"] <= train_end)
te = labeled & (df["Year"] > train_end)

st.sidebar.caption(f"{df['Country Name'].nunique()} countries · {y0}–{y1} · {len(df):,} country-years")
st.sidebar.divider()
st.sidebar.caption("Built by Musa Khan · Problem Solving With Data Science")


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
    header("Economic Stability Index",
           "Eight macroeconomic indicators combined into one score, grouped into three stability "
           "categories, and used to forecast next year's category.")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Countries", df["Country Name"].nunique())
    c2.metric("Years", f"{y0}–{y1}")
    c3.metric("Training / test rows", f"{tr.sum():,} / {te.sum():,}")
    c4.metric("Tercile cut-offs", f"{cuts[0]:.3f} · {cuts[1]:.3f}")

    st.markdown("##### Jump to")
    nav = st.columns(4)
    for col, (text, target) in zip(nav, [("🌍 Explore a country", "🌍 Country explorer"),
                                         ("📋 Open a report card", "📋 Country report card"),
                                         ("🤖 See model results", "🤖 Model performance"),
                                         ("🔮 Try the what-if tool", "🔮 Forecast & what-if")]):
        col.button(text, on_click=go_to, args=(target,), width="stretch", key="nav_" + target)

    legend = st.columns(3)
    rules = {"Unstable": f"ESI ≤ {cuts[0]:.3f}", "Moderately Stable": f"{cuts[0]:.3f} < ESI ≤ {cuts[1]:.3f}",
             "Stable": f"ESI > {cuts[1]:.3f}"}
    for col, cat in zip(legend, CATS):
        col.markdown(f'<div class="catcard" style="border-color:{COLORS[cat]}"><b>{cat}</b><br>'
                     f'<span>{rules[cat]}</span></div>', unsafe_allow_html=True)
    st.write("")

    yr = st.slider("Year", y0, y1, y1)
    view = st.segmented_control("Colour the map by", ["ESI score", "Stability category"],
                                default="ESI score") or "ESI score"
    d = df[df["Year"] == yr]
    prev = df[df["Year"] == yr - 1]
    ref_now, ref_prev = ref[ref["Year"] == yr], ref[ref["Year"] == yr - 1]
    if d.empty:
        st.info("No data for that year.")
        st.stop()

    best, worst = d.loc[d["ESI"].idxmax()], d.loc[d["ESI"].idxmin()]
    k1, k2, k3, k4 = st.columns(4)
    k1.metric(f"Average ESI, {yr}", f"{ref_now['ESI'].mean():.3f}",
              f"{ref_now['ESI'].mean() - ref_prev['ESI'].mean():+.3f} vs {yr - 1}" if len(ref_prev) else None)
    k2.metric("Most stable", best["Country Name"], f"ESI {best['ESI']:.2f}", delta_arrow="off")
    k3.metric("Least stable", worst["Country Name"], f"ESI {worst['ESI']:.2f}", delta_color="inverse", delta_arrow="off")
    k4.metric("Rated Stable", f"{(d['Category'] == 'Stable').sum()} of {len(d)}")

    left, right = st.columns([2, 1])
    if view == "ESI score":
        fig = px.choropleth(d, locations="Country Name", locationmode="country names", color="ESI",
                            hover_name="Country Name", hover_data={"Category": True, "ESI": ":.3f"},
                            color_continuous_scale="RdYlGn", title=f"ESI by country, {yr}")
        fig.update_layout(coloraxis_colorbar_title="ESI")
    else:
        fig = px.choropleth(d, locations="Country Name", locationmode="country names", color="Category",
                            hover_name="Country Name", hover_data={"ESI": ":.3f"},
                            color_discrete_map=COLORS, category_orders={"Category": CATS},
                            title=f"Stability category by country, {yr}")
    fig.update_layout(margin=dict(l=0, r=0, t=40, b=0))
    left.plotly_chart(fig, width="stretch")
    counts = d["Category"].value_counts().reindex(CATS).fillna(0).reset_index()
    counts.columns = ["Category", "Countries"]
    fig = px.bar(counts, x="Category", y="Countries", color="Category", color_discrete_map=COLORS,
                 title=f"Categories in {yr}")
    right.plotly_chart(style_cat(fig).update_layout(showlegend=False), width="stretch")
    st.caption("Map matches World Bank country names to the map's names; a few territories may not appear.")

    st.subheader("Biggest movers")
    if len(prev):
        chg = (d.set_index("Country Name")["ESI"] - prev.set_index("Country Name")["ESI"]).dropna().sort_values()
        up = chg.tail(5)[::-1].reset_index()
        down = chg.head(5).reset_index()
        up.columns = down.columns = ["Country", "Change in ESI"]
        m1, m2 = st.columns(2)
        f_up = px.bar(up, x="Change in ESI", y="Country", orientation="h", title=f"Biggest improvements, {yr - 1} → {yr}",
                      color_discrete_sequence=[COLORS["Stable"]])
        f_down = px.bar(down, x="Change in ESI", y="Country", orientation="h", title=f"Biggest declines, {yr - 1} → {yr}",
                        color_discrete_sequence=[COLORS["Unstable"]])
        f_up.update_yaxes(autorange="reversed")
        m1.plotly_chart(style_cat(f_up), width="stretch")
        m2.plotly_chart(style_cat(f_down), width="stretch")
    else:
        st.info("Pick a later year to see how countries moved.")

    avg = ref.groupby("Year")["ESI"].mean().reset_index()
    fig = style_cat(px.line(avg, x="Year", y="ESI", markers=True, title="Average ESI across all countries"))
    for s0, e0, label in CRISES:
        if s0 <= y1 and e0 >= y0:
            fig.add_vrect(x0=s0 - 0.5, x1=e0 + 0.5, fillcolor="grey", opacity=0.15, line_width=0,
                          annotation_text=label, annotation_position="top left")
    st.plotly_chart(fig, width="stretch")

elif page == "Country explorer":
    header("Country explorer", "Compare economies over time and see what drives each score.")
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

elif page == "Country report card":
    header("Country report card", "One economy at a glance: where it stands, what drives it and what comes next.")
    countries = sorted(df["Country Name"].unique())
    r1, r2, r3 = st.columns(3)
    country = r1.selectbox("Country", countries,
                           index=countries.index(new_countries[0]) if new_countries else 0)
    other = r2.selectbox("Compare with (optional)", ["None"] + [c for c in countries if c != country])
    yr = r3.slider("Year", y0, y1, y1)

    d = df[df["Country Name"] == country]
    row = d[d["Year"] == yr]
    if row.empty:
        st.info("No data for this country in that year.")
        st.stop()
    row = row.iloc[0]
    year_df = df[df["Year"] == yr]
    rank = int((year_df["ESI"] > row["ESI"]).sum()) + 1
    past = d[d["Year"] == max(y0, yr - 5)]
    change = float(row["ESI"] - past["ESI"].iloc[0]) if len(past) else None

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("ESI", f"{row['ESI']:.3f}", f"{change:+.3f} vs 5 years earlier" if change is not None else None)
    k2.metric("Rank", f"{rank} of {len(year_df)}")
    k3.metric("Category", row["Category"])
    k4.metric("Years rated Stable", f"{(d['Category'] == 'Stable').sum()} of {len(d)}")

    left, right = st.columns(2)
    theta = FEATS + [FEATS[0]]
    peers = year_df[is_ref.loc[year_df.index]]
    med = scaled.loc[peers.index, FEATS].median().tolist()
    mine = scaled.loc[row.name, FEATS].tolist()
    radar = go.Figure()
    radar.add_trace(go.Scatterpolar(r=med + [med[0]], theta=theta, name="Global median", fill="toself",
                                    line=dict(color="#9aa5b1", dash="dot"), opacity=0.35))
    radar.add_trace(go.Scatterpolar(r=mine + [mine[0]], theta=theta, name=country, fill="toself",
                                    line=dict(color="#1f7a8c"), opacity=0.7))
    if other != "None":
        orow = df[(df["Country Name"] == other) & (df["Year"] == yr)]
        if len(orow):
            ov = scaled.loc[orow.index[0], FEATS].tolist()
            radar.add_trace(go.Scatterpolar(r=ov + [ov[0]], theta=theta, name=other, fill="toself",
                                            line=dict(color="#e6a23c"), opacity=0.55))
    radar.update_layout(polar=dict(radialaxis=dict(range=[0, 1])), title=f"Indicator profile, {yr} (scaled 0–1)")
    left.plotly_chart(style_cat(radar), width="stretch")

    cb = contrib.loc[row.name, FEATS].sort_values().reset_index()
    cb.columns = ["Indicator", "Contribution"]
    cb["Effect"] = np.where(cb["Contribution"] >= 0, "Raises ESI", "Lowers ESI")
    fig = px.bar(cb, x="Contribution", y="Indicator", orientation="h", color="Effect",
                 color_discrete_map={"Raises ESI": COLORS["Stable"], "Lowers ESI": COLORS["Unstable"]},
                 title="What lifts and what drags the score")
    right.plotly_chart(style_cat(fig), width="stretch")
    st.caption("Radar: each indicator scaled 0–1 across all countries. For indicators with a negative weight "
               "(inflation, unemployment, real interest rate, volatility) a larger value means a weaker position.")

    pieces = [d[["Year", "ESI"]].assign(Series=country)]
    if other != "None":
        pieces.append(df[df["Country Name"] == other][["Year", "ESI"]].assign(Series=other))
    pieces.append(ref.groupby("Year")["ESI"].mean().reset_index().assign(Series="Global average"))
    fig = px.line(pd.concat(pieces), x="Year", y="ESI", color="Series", markers=True, title="ESI over time")
    fig.add_vline(x=yr, line_dash="dash", line_color="grey")
    st.plotly_chart(style_cat(fig), width="stretch")

    last = d[d["Year"] == d["Year"].max()]
    if df.loc[labeled, "Next Category"].nunique() >= 2 and len(last):
        rf = final_forest(scaled[labeled], df.loc[labeled, "Next Category"])
        p = pd.Series(rf.predict_proba(scaled.loc[last.index])[0], index=rf.classes_).reindex(CATS).fillna(0)
        st.subheader(f"Forecast for {int(last['Year'].iloc[0]) + 1}")
        f1, f2 = st.columns([1, 2])
        f1.metric("Predicted category", p.idxmax(), f"{p.max():.0%} confidence", delta_arrow="off", delta_color="off")
        fig = px.bar(p.reset_index().rename(columns={"index": "Category", 0: "Probability"}), x="Category",
                     y="Probability", color="Category", color_discrete_map=COLORS, title="Probability of each category")
        fig.update_yaxes(range=[0, 1])
        f2.plotly_chart(style_cat(fig).update_layout(showlegend=False), width="stretch")

    with st.expander("Raw indicator values"):
        raw_tbl = pd.DataFrame({"Indicator": FEATS, country: row[FEATS].astype(float).round(2).values,
                                "Global median": peers[FEATS].median().round(2).values})
        st.dataframe(raw_tbl, width="stretch", hide_index=True)

elif page == "Rankings & crises":
    header("Rankings & crisis periods", "Who is most and least stable, and how the world moved through 2008 and 2020.")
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
    overall = ref.groupby("Year")["ESI"].mean().reset_index().assign(Series="Global average")
    pieces = [overall] + [df[df["Country Name"] == c][["Year", "ESI"]].assign(Series=c) for c in extra]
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
    header("Model performance", "How well each model predicts next year's stability category.")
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

    pick = st.segmented_control("Inspect a model", list(res), default="Random Forest") or "Random Forest"
    c1, c2 = st.columns(2)
    c1.markdown("**Classification report**")
    c1.dataframe(res[pick]["report"].round(3), width="stretch")
    fig = px.imshow(res[pick]["cm"], x=CATS, y=CATS, text_auto=True, color_continuous_scale="Blues",
                    labels=dict(x="Predicted", y="Actual", color="Count"), title="Confusion matrix")
    c2.plotly_chart(style_cat(fig), width="stretch")

    rf = res["Random Forest"]["model"]
    perm = perm_importance(rf, scaled[te], y_te, (train_end, strict, tuple(active_w.values()), score_only,
                                                   int(pd.util.hash_pandas_object(scaled[tr]).sum())))
    imp = pd.DataFrame({"Feature": FEATS,
                        "Training importance (impurity)": rf.feature_importances_,
                        "Test-year importance (permutation)": perm}).sort_values("Test-year importance (permutation)")
    fig = px.bar(imp.melt("Feature", var_name="Measure", value_name="Importance"), x="Importance", y="Feature",
                 color="Measure", barmode="group", orientation="h", title="Random Forest feature importance",
                 color_discrete_sequence=["#1f7a8c", "#e6a23c"])
    st.plotly_chart(style_cat(fig), width="stretch")
    st.caption("Training importance shows what the forest used while learning. Test-year importance is how much accuracy "
               "drops when a feature is shuffled on years the model never saw; near zero means it adds nothing out of "
               "sample. Importance describes prediction, not causes of stability.")

elif page == "Country backtest":
    header("Country backtest", "Predictions versus reality, country by country.")
    st.caption("For each year, the category the model predicted a year earlier versus what actually happened.")
    res = get_results()
    countries = sorted(df["Country Name"].unique())
    c1, c2 = st.columns(2)
    country = c1.selectbox("Country", countries,
                           index=countries.index("Pakistan") if "Pakistan" in countries else 0)
    mname = c2.selectbox("Model", list(res), index=list(res).index("Random Forest"))
    model = res[mname]["model"]

    d = df[(df["Country Name"] == country) & df["Next Category"].notna()].copy()
    if d.empty:
        st.info("No labelled years for this country.")
        st.stop()
    d["Predicted"] = model.predict(scaled.loc[d.index])
    d["Actual"] = d["Next Category"]
    d["Target year"] = d["Year"] + 1
    unseen = (d["Year"] > train_end) | (score_only and country in new_countries)
    d["Period"] = np.where(unseen, "Test (unseen)", "Training (in-sample)")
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
    if not (score_only and country in new_countries):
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
    header("Forecast & what-if", "Next year's outlook for every country, and a scenario simulator.")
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
        pick = st.pills("Filter forecast", CATS, selection_mode="multi", default=CATS) or []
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
            lo, hi = ref[f].quantile([0.01, 0.99])
            if hi <= lo:
                hi = lo + 1.0
            vals[f] = cols[i % 2].slider(f, float(lo), float(hi), float(ref[f].median()))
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
    header("Clusters of similar economies", "Unsupervised grouping of country-years by their indicators.")
    st.caption("Unsupervised K-Means on the scaled indicators (no stability labels used).")
    k = st.slider("Number of clusters", 2, 8, 5)
    labels, sil, xy = cluster(scaled, k, tuple(is_ref))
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

elif page == "New country":
    header("New country", "How the uploaded data compares with the existing countries.")
    if score_only:
        st.info("**Score only:** rated with the existing scaling, cut-offs and models. "
                "Other countries' scores and categories are unchanged.")
    else:
        st.info(f"**Used for training:** scaling and cut-offs were recalculated and the models retrained. "
                f"Evaluation models learn from years up to {train_end}; later years stay as test data. "
                "The forecasting model learns from every labelled year.")
    country = st.selectbox("Country", new_countries)
    d = df[df["Country Name"] == country]
    last = d.iloc[-1]
    year = int(last["Year"])
    others = df[(df["Year"] == year) & ~df["Country Name"].isin(new_countries)]

    k1, k2, k3, k4 = st.columns(4)
    k1.metric(f"ESI, {year}", f"{last['ESI']:.3f}")
    k2.metric("Category", last["Category"])
    k3.metric("Rank", f"{int((others['ESI'] > last['ESI']).sum()) + 1} of {len(others) + 1}" if len(others) else "–",
              help="Against the existing countries in the same year.")
    if df.loc[labeled, "Next Category"].nunique() >= 2:
        rf = final_forest(scaled[labeled], df.loc[labeled, "Next Category"])
        p = pd.Series(rf.predict_proba(scaled.loc[[d.index[-1]]])[0], index=rf.classes_)
        k4.metric(f"Forecast for {year + 1}", p.idxmax(), f"{p.max():.0%} confidence",
                  delta_arrow="off", delta_color="off")

    lines = pd.concat([d[["Year", "ESI"]].assign(Series=country),
                       ref[~ref["Country Name"].isin(new_countries)].groupby("Year")["ESI"].mean()
                       .reset_index().assign(Series="Existing countries, average")])
    st.plotly_chart(style_cat(px.line(lines, x="Year", y="ESI", color="Series", markers=True,
                                      title="ESI history")), width="stretch")

    outside = [f for f in FEATS if ((scaled.loc[d.index, f] < -1e-9) | (scaled.loc[d.index, f] > 1 + 1e-9)).any()]
    if outside:
        st.warning(f"Outside the range the scaling was fitted on: {', '.join(outside)}. "
                   "Treat the score and forecast with extra caution.")
    st.dataframe(d[["Year"] + FEATS + ["ESI", "Category"]].round(3), width="stretch", hide_index=True)

    if not score_only:
        st.subheader("What changed for the existing countries")
        before = build_index(base_panel, train_end, strict, tuple(active_w[f] for f in FEATS),
                             (True,) * len(base_panel))[0]
        cols = ["Country Name", "Year", "ESI", "Category"]
        both = before[cols].merge(df[cols], on=["Country Name", "Year"], suffixes=(" before", " after"))
        moved = both[both["Category before"] != both["Category after"]]
        m1, m2 = st.columns(2)
        m1.metric("Country-years that changed category", f"{len(moved)} of {len(both)}")
        m2.metric("Largest change in ESI", f"{(both['ESI after'] - both['ESI before']).abs().max():.4f}")
        if len(moved):
            st.dataframe(moved.round(4), width="stretch", hide_index=True)

    st.subheader("Keep this country permanently")
    if upload is None and "Series Name" not in raw.columns:
        st.write("This upload lasts for your session only. Download the combined file, replace the CSV "
                 "in the GitHub repository with it (same file name), and redeploy.")
        file_name = os.path.basename(DEFAULT_CSV)
        st.download_button("Download combined dataset", combined_csv(raw, new_rows), file_name, "text/csv")
    else:
        st.write("The combined download is available when the project's own country-year CSV is loaded.")

else:  # Methodology
    header("Methodology", "How the index, categories and models are built. Project by Musa Khan · Problem Solving With Data Science")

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
