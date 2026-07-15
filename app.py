import os

# Must run before numpy/pandas/sklearn are imported: on constrained cloud
# containers (e.g. Streamlit Community Cloud), the underlying BLAS library
# and joblib's multiprocessing backend can spawn more native threads/workers
# than the container's CPU quota actually allows. That thread oversubscription
# is a known cause of hard segmentation faults in scikit-learn model training
# — a C-level crash that no Python try/except can catch. Pinning these to 1
# keeps everything single-threaded and avoids it.
for _env_var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                  "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_env_var, "1")

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

st.set_page_config(page_title="MENU SIGNAL - Food Business Forecaster", layout="wide", initial_sidebar_state="expanded")

APP_DIR = Path(__file__).parent

ORDER_COLS = {"delivery_date", "day_of_week", "week_number", "meal_name",
              "unit_price_rand", "portions_ordered", "portions_prepped",
              "portions_wasted", "promo_active"}
ENGAGEMENT_COLS = {"post_date", "day_of_week", "week_number", "post_time_slot",
                    "likes", "comments", "shares", "saves", "orders_from_post_24h"}

TIME_SLOTS = ["Early Morning (6-8am)", "Morning (9-11am)", "Midday (12-2pm)",
              "Afternoon (3-5pm)", "Evening (6-8pm)", "Night (9-11pm)"]
DOW_ORDER = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]

# ---------------------------------------------------------------------------
# Theme
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Fredoka:wght@500;600;700&family=Inter:wght@400;500;600&family=IBM+Plex+Mono:wght@400;500&display=swap');

        :root {
            --ink: #1B1512;
            --panel: #251D18;
            --panel-border: #3B2E25;
            --text-primary: #F6EEE4;
            --text-muted: #B7A996;
            --signal: #FF6B4A;
            --basil: #7CB86B;
            --mango: #F2B84B;
        }

        .stApp { background-color: var(--ink); color: var(--text-primary); font-family: 'Inter', sans-serif; }
        .main .block-container { padding-top: 1.5rem; max-width: 1200px; }

        h1, h2, h3 { font-family: 'Fredoka', sans-serif !important; color: var(--text-primary) !important; letter-spacing: -0.01em; }
        h1 { font-weight: 700 !important; }
        h2, h3 { font-weight: 600 !important; }

        [data-testid="stMetricValue"] { font-family: 'IBM Plex Mono', monospace; }
        [data-testid="stSidebar"] { background-color: var(--panel); border-right: 1px solid var(--panel-border); }
        [data-testid="stSidebar"] *:not([data-testid^="stIcon"]) { font-family: 'Inter', sans-serif; }

        .stMetric {
            background-color: var(--panel);
            border: 1px solid var(--panel-border);
            border-top: 3px solid var(--signal);
            padding: 1rem 1.1rem;
            border-radius: 10px;
        }

        [data-testid="stDataFrame"] { font-family: 'IBM Plex Mono', monospace; }

        /* --- Header / signature: simmer pulse mark --- */
        .ms-header { display: flex; align-items: baseline; gap: 0.6rem; margin-bottom: -0.4rem; }
        .ms-pulse-wrap { display: inline-flex; align-items: center; gap: 0.4rem; }
        .ms-pulse {
            width: 9px; height: 9px; border-radius: 50%;
            background: var(--signal);
            box-shadow: 0 0 0 0 rgba(255, 107, 74, 0.6);
            animation: ms-ping 2.2s infinite;
        }
        .ms-live-label {
            font-family: 'IBM Plex Mono', monospace; font-size: 0.72rem; letter-spacing: 0.12em;
            color: var(--signal); text-transform: uppercase;
        }
        @keyframes ms-ping {
            0%   { box-shadow: 0 0 0 0 rgba(255, 107, 74, 0.55); }
            70%  { box-shadow: 0 0 0 7px rgba(255, 107, 74, 0); }
            100% { box-shadow: 0 0 0 0 rgba(255, 107, 74, 0); }
        }
        @media (prefers-reduced-motion: reduce) {
            .ms-pulse { animation: none; }
        }

        /* --- Insight chips --- */
        .ms-legend { display: flex; gap: 0.6rem; flex-wrap: wrap; margin: 0.9rem 0 1.4rem 0; }
        .ms-chip {
            flex: 1 1 220px;
            background: var(--panel);
            border: 1px solid var(--panel-border);
            border-left: 3px solid var(--chip-color, var(--signal));
            border-radius: 8px;
            padding: 0.6rem 0.8rem;
        }
        .ms-chip-name { font-weight: 600; font-size: 0.86rem; color: var(--text-primary); }
        .ms-chip-desc { font-size: 0.76rem; color: var(--text-muted); margin-top: 0.2rem; line-height: 1.3; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="ms-header"><h1 style="margin-bottom:0">🍲 MENU SIGNAL</h1>'
    '<span class="ms-pulse-wrap"><span class="ms-pulse"></span>'
    '<span class="ms-live-label">live models</span></span></div>',
    unsafe_allow_html=True,
)
st.subheader("Weekly Demand, Posting Time & Revenue Forecaster")
st.caption("Three models trained live on this business's own order and Instagram data — not static averages.")
st.markdown(
    '<div class="ms-legend">'
    '<div class="ms-chip" style="--chip-color:#FF6B4A"><div class="ms-chip-name">📦 Demand Forecast</div>'
    '<div class="ms-chip-desc">How many portions of each meal to prep next week.</div></div>'
    '<div class="ms-chip" style="--chip-color:#F2B84B"><div class="ms-chip-name">📱 Best Posting Time</div>'
    '<div class="ms-chip-desc">Which day + time slot historically drives the most orders.</div></div>'
    '<div class="ms-chip" style="--chip-color:#7CB86B"><div class="ms-chip-name">💰 Revenue Forecast</div>'
    '<div class="ms-chip-desc">4-week rolling prediction to plan ingredient spend.</div></div>'
    '</div>',
    unsafe_allow_html=True,
)


def _find_data_file(filename: str) -> Path:
    """Look in data/ first, then fall back to the repo root (handles a
    flat GitHub 'Add files via upload' layout)."""
    for candidate in (APP_DIR / "data" / filename, APP_DIR / filename):
        if candidate.exists():
            return candidate
    return APP_DIR / "data" / filename


ORDERS_CSV = _find_data_file("meal_orders.csv")
ENGAGEMENT_CSV = _find_data_file("engagement_log.csv")


@st.cache_data
def load_bundled(path: Path, required: set, label: str) -> pd.DataFrame:
    if not path.exists():
        st.error(
            f"**{label} file not found:** `{path}`\n\n"
            "Upload your own CSV in the sidebar, or check that this file was "
            "committed and pushed (`git ls-files data/`)."
        )
        return pd.DataFrame(columns=list(required))
    return pd.read_csv(path)


def validate_csv(df: pd.DataFrame, required: set, label: str) -> bool:
    missing = required - set(df.columns)
    if missing:
        st.sidebar.error(f"{label} is missing column(s): {', '.join(sorted(missing))}")
        return False
    return True


def _read_uploaded_csv(uploaded_file):
    """Read an st.file_uploader object safely across script reruns.

    Streamlit reruns the whole script on every interaction, but keeps handing
    back the *same* underlying BytesIO-backed file object rather than a fresh
    one. Once pandas has read it, its position sits at EOF -- the next
    rerun's pd.read_csv() then raises EmptyDataError and crashes the app.
    Seeking back to 0 first fixes that.
    """
    uploaded_file.seek(0)
    try:
        return pd.read_csv(uploaded_file)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


# --- Sidebar: data source ---
st.sidebar.header("Data source")
st.sidebar.caption("Both models below train on this business's own history — upload it, or explore the bundled sample.")
orders_upload = st.sidebar.file_uploader("Meal orders CSV", type="csv", key="orders_upload")
engagement_upload = st.sidebar.file_uploader("Instagram engagement log CSV", type="csv", key="engagement_upload")
with st.sidebar.expander("Expected CSV columns"):
    st.markdown(
        "**Meal orders:** `delivery_date, day_of_week, week_number, meal_name, "
        "unit_price_rand, portions_ordered, portions_prepped, portions_wasted, promo_active`\n\n"
        "**Engagement log:** `post_date, day_of_week, week_number, post_time_slot, "
        "likes, comments, shares, saves, orders_from_post_24h`"
    )

bundled_orders = load_bundled(ORDERS_CSV, ORDER_COLS, "Meal orders")
if orders_upload is not None:
    orders_raw = _read_uploaded_csv(orders_upload)
    if orders_raw.empty:
        st.sidebar.error("Orders CSV appears empty or unreadable — using bundled sample instead.")
        orders_raw = bundled_orders
    elif validate_csv(orders_raw, ORDER_COLS, "Orders CSV"):
        st.sidebar.success(f"Using uploaded order history ({len(orders_raw)} rows).")
    else:
        orders_raw = bundled_orders
else:
    orders_raw = bundled_orders
    if not orders_raw.empty:
        st.sidebar.caption("Using bundled sample order data.")

bundled_engagement = load_bundled(ENGAGEMENT_CSV, ENGAGEMENT_COLS, "Engagement log")
if engagement_upload is not None:
    engagement_raw = _read_uploaded_csv(engagement_upload)
    if engagement_raw.empty:
        st.sidebar.error("Engagement CSV appears empty or unreadable — using bundled sample instead.")
        engagement_raw = bundled_engagement
    elif validate_csv(engagement_raw, ENGAGEMENT_COLS, "Engagement CSV"):
        st.sidebar.success(f"Using uploaded engagement log ({len(engagement_raw)} rows).")
    else:
        engagement_raw = bundled_engagement
else:
    engagement_raw = bundled_engagement
    if not engagement_raw.empty:
        st.sidebar.caption("Using bundled sample engagement data.")

if orders_raw.empty:
    st.warning("No order data available — upload a meal orders CSV in the sidebar.")
    st.stop()

st.sidebar.divider()
st.sidebar.header("Planning settings")
safety_buffer_pct = st.sidebar.slider("Prep safety buffer", 0, 30, 10, help="Extra portions to prep on top of the model's prediction, as a cushion against under-prepping.") / 100
cogs_pct = st.sidebar.slider("Ingredient cost (% of revenue)", 10, 60, 32, help="Used to turn the revenue forecast into a suggested ingredient budget.") / 100

# ---------------------------------------------------------------------------
# Model 1: Weekly demand forecaster (per meal)
# ---------------------------------------------------------------------------

@st.cache_data
def build_weekly_meal_table(orders_df: pd.DataFrame) -> pd.DataFrame:
    df = orders_df.copy()
    df["delivery_date"] = pd.to_datetime(df["delivery_date"])
    weekly = (
        df.groupby(["meal_name", "week_number"])
        .agg(portions_ordered=("portions_ordered", "sum"),
             portions_wasted=("portions_wasted", "sum"),
             portions_prepped=("portions_prepped", "sum"),
             unit_price_rand=("unit_price_rand", "mean"),
             promo_active=("promo_active", "max"),
             month=("delivery_date", lambda s: s.dt.month.mode().iloc[0]))
        .reset_index()
        .sort_values(["meal_name", "week_number"])
    )
    weekly["is_winter"] = weekly["month"].isin([6, 7, 8]).astype(int)
    weekly["lag1"] = weekly.groupby("meal_name")["portions_ordered"].shift(1)
    weekly["lag2"] = weekly.groupby("meal_name")["portions_ordered"].shift(2)
    weekly["roll3"] = weekly.groupby("meal_name")["portions_ordered"].transform(
        lambda s: s.shift(1).rolling(3, min_periods=1).mean()
    )
    return weekly


@st.cache_resource
def train_demand_model(weekly: pd.DataFrame):
    train_df = weekly.dropna(subset=["lag1", "lag2", "roll3"]).copy()
    feature_cols = ["meal_name", "week_number", "is_winter", "promo_active", "lag1", "lag2", "roll3"]
    cat_cols = ["meal_name"]
    X, y = train_df[feature_cols], train_df["portions_ordered"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)

    pre = ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols)], remainder="passthrough")
    pipe = Pipeline([("pre", pre), ("reg", RandomForestRegressor(n_estimators=300, max_depth=6, random_state=42, n_jobs=1))])
    pipe.fit(X_train, y_train)

    test_preds = pipe.predict(X_test)
    metrics = {
        "mae": mean_absolute_error(y_test, test_preds),
        "r2": r2_score(y_test, test_preds) if len(y_test) > 1 else float("nan"),
        "n_train": len(X_train),
        "n_test": len(X_test),
    }

    importances = pipe.named_steps["reg"].feature_importances_
    feat_names = pipe.named_steps["pre"].get_feature_names_out()
    feat_names = [f.replace("cat__", "").replace("remainder__", "") for f in feat_names]
    importance_df = pd.DataFrame({"feature": feat_names, "importance": importances}).sort_values(
        "importance", ascending=False
    ).head(12)

    return pipe, feature_cols, metrics, importance_df


def forecast_next_week_demand(pipe, feature_cols, weekly: pd.DataFrame) -> pd.DataFrame:
    latest_week = weekly["week_number"].max()
    next_week = latest_week + 1
    rows = []
    for meal, g in weekly.groupby("meal_name"):
        g = g.sort_values("week_number")
        last3 = g["portions_ordered"].tail(3)
        rows.append({
            "meal_name": meal,
            "week_number": next_week,
            "is_winter": g["is_winter"].iloc[-1],
            "promo_active": 0,
            "lag1": g["portions_ordered"].iloc[-1],
            "lag2": g["portions_ordered"].iloc[-2] if len(g) > 1 else g["portions_ordered"].iloc[-1],
            "roll3": last3.mean(),
            "last_week_actual": g["portions_ordered"].iloc[-1],
            "unit_price_rand": g["unit_price_rand"].iloc[-1],
        })
    future_df = pd.DataFrame(rows)
    future_df["predicted_portions"] = np.round(pipe.predict(future_df[feature_cols])).astype(int)
    future_df["predicted_portions"] = future_df["predicted_portions"].clip(lower=0)
    return future_df


weekly_meals = build_weekly_meal_table(orders_raw)
if weekly_meals["week_number"].nunique() < 4:
    st.warning("Need at least 4 weeks of order history per meal for a reliable demand forecast. Showing what's available.")

demand_pipe, demand_features, demand_metrics, demand_importance = train_demand_model(weekly_meals)
demand_forecast = forecast_next_week_demand(demand_pipe, demand_features, weekly_meals)
demand_forecast["recommended_prep"] = np.ceil(demand_forecast["predicted_portions"] * (1 + safety_buffer_pct)).astype(int)
demand_forecast["delta_vs_last_week"] = demand_forecast["predicted_portions"] - demand_forecast["last_week_actual"]

# ---------------------------------------------------------------------------
# Model 2: Best posting time predictor
# ---------------------------------------------------------------------------

@st.cache_resource
def train_posting_model(engagement_df: pd.DataFrame):
    df = engagement_df.copy()
    feature_cols = ["day_of_week", "post_time_slot", "week_number"]
    cat_cols = ["day_of_week", "post_time_slot"]
    X, y = df[feature_cols], df["orders_from_post_24h"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)

    pre = ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols)], remainder="passthrough")
    pipe = Pipeline([("pre", pre), ("reg", RandomForestRegressor(n_estimators=300, max_depth=5, random_state=42, n_jobs=1))])
    pipe.fit(X_train, y_train)

    test_preds = pipe.predict(X_test)
    metrics = {
        "mae": mean_absolute_error(y_test, test_preds),
        "r2": r2_score(y_test, test_preds) if len(y_test) > 1 else float("nan"),
        "n_train": len(X_train),
        "n_test": len(X_test),
    }

    importances = pipe.named_steps["reg"].feature_importances_
    feat_names = pipe.named_steps["pre"].get_feature_names_out()
    feat_names = [f.replace("cat__", "").replace("remainder__", "") for f in feat_names]
    importance_df = pd.DataFrame({"feature": feat_names, "importance": importances}).sort_values(
        "importance", ascending=False
    ).head(12)

    latest_week = int(df["week_number"].max())
    return pipe, feature_cols, metrics, importance_df, latest_week


def predict_slot_grid(pipe, feature_cols, latest_week: int) -> pd.DataFrame:
    rows = [{"day_of_week": d, "post_time_slot": s, "week_number": latest_week}
            for d in DOW_ORDER for s in TIME_SLOTS]
    grid = pd.DataFrame(rows)
    grid["predicted_orders"] = pipe.predict(grid[feature_cols])
    return grid


posting_pipe, posting_features, posting_metrics, posting_importance, latest_engagement_week = train_posting_model(engagement_raw)
slot_grid = predict_slot_grid(posting_pipe, posting_features, latest_engagement_week)
best_slot = slot_grid.loc[slot_grid["predicted_orders"].idxmax()]

# ---------------------------------------------------------------------------
# Model 3: 4-week rolling revenue forecaster
# ---------------------------------------------------------------------------

@st.cache_data
def build_weekly_revenue_table(orders_df: pd.DataFrame) -> pd.DataFrame:
    df = orders_df.copy()
    df["revenue"] = df["portions_ordered"] * df["unit_price_rand"]
    df["delivery_date"] = pd.to_datetime(df["delivery_date"])
    weekly = (
        df.groupby("week_number")
        .agg(revenue=("revenue", "sum"),
             promo_active=("promo_active", "max"),
             month=("delivery_date", lambda s: s.dt.month.mode().iloc[0]))
        .reset_index()
        .sort_values("week_number")
    )
    weekly["is_winter"] = weekly["month"].isin([6, 7, 8]).astype(int)
    weekly["lag1"] = weekly["revenue"].shift(1)
    weekly["lag2"] = weekly["revenue"].shift(2)
    weekly["roll3"] = weekly["revenue"].shift(1).rolling(3, min_periods=1).mean()
    return weekly


@st.cache_resource
def train_revenue_model(weekly: pd.DataFrame):
    train_df = weekly.dropna(subset=["lag1", "lag2", "roll3"]).copy()
    feature_cols = ["week_number", "is_winter", "promo_active", "lag1", "lag2", "roll3"]
    X, y = train_df[feature_cols], train_df["revenue"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)

    reg = RandomForestRegressor(n_estimators=400, max_depth=5, random_state=42, n_jobs=1)
    reg.fit(X_train, y_train)

    test_preds = reg.predict(X_test)
    metrics = {
        "mae": mean_absolute_error(y_test, test_preds),
        "r2": r2_score(y_test, test_preds) if len(y_test) > 1 else float("nan"),
        "n_train": len(X_train),
        "n_test": len(X_test),
    }
    importance_df = pd.DataFrame({"feature": feature_cols, "importance": reg.feature_importances_}).sort_values(
        "importance", ascending=False
    )
    return reg, feature_cols, metrics, importance_df


def forecast_revenue(reg, feature_cols, weekly: pd.DataFrame, horizon: int, assume_promo: bool):
    """Iterative multi-step forecast: each predicted week's revenue feeds back
    in as the lag for the next step. Confidence band comes from the spread of
    individual trees in the forest rather than a single point estimate."""
    history = weekly.sort_values("week_number").copy()
    last_week = int(history["week_number"].max())
    winter_flag = int(history["is_winter"].iloc[-1])

    results = []
    lag1, lag2 = history["revenue"].iloc[-1], history["revenue"].iloc[-2]
    roll_window = list(history["revenue"].tail(3))

    for step in range(1, horizon + 1):
        week_number = last_week + step
        roll3 = np.mean(roll_window[-3:])
        row = pd.DataFrame([{
            "week_number": week_number, "is_winter": winter_flag,
            "promo_active": int(assume_promo), "lag1": lag1, "lag2": lag2, "roll3": roll3,
        }])[feature_cols]

        # .values (not the DataFrame) avoids a harmless sklearn UserWarning about
        # feature names when scoring individual trees directly.
        tree_preds = np.array([t.predict(row.values)[0] for t in reg.estimators_])
        point = float(tree_preds.mean())
        low, high = float(np.percentile(tree_preds, 10)), float(np.percentile(tree_preds, 90))

        results.append({"week_number": week_number, "predicted_revenue": point,
                         "low": low, "high": high})

        lag2 = lag1
        lag1 = point
        roll_window.append(point)

    return pd.DataFrame(results)


weekly_revenue = build_weekly_revenue_table(orders_raw)
revenue_reg, revenue_features, revenue_metrics, revenue_importance = train_revenue_model(weekly_revenue)
promo_toggle = st.sidebar.checkbox("Planning a promo in the forecast window?", value=False,
                                    help="Applies the historical promo-week lift to the 4-week forecast.")
revenue_forecast = forecast_revenue(revenue_reg, revenue_features, weekly_revenue, horizon=4, assume_promo=promo_toggle)
revenue_forecast["ingredient_budget"] = revenue_forecast["predicted_revenue"] * cogs_pct

# ---------------------------------------------------------------------------
# Navigation
# ---------------------------------------------------------------------------
st.sidebar.divider()
page = st.sidebar.radio(
    "Go to",
    ["Overview", "Demand Forecast", "Posting Time Predictor", "Revenue Forecast", "Model Performance"],
    label_visibility="collapsed",
    key="page_nav",
)


def render_overview():
    st.header("Overview")

    total_next_week_portions = int(demand_forecast["predicted_portions"].sum())
    last_week_total = int(demand_forecast["last_week_actual"].sum())
    portions_delta = total_next_week_portions - last_week_total

    avg_current_waste_rate = (weekly_meals["portions_wasted"].sum() / weekly_meals["portions_prepped"].sum()) if weekly_meals["portions_prepped"].sum() else 0
    est_rand_saved = avg_current_waste_rate * demand_forecast["predicted_portions"].mul(demand_forecast["unit_price_rand"]).sum()

    next4_revenue = revenue_forecast["predicted_revenue"].sum()

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Next Week Portions to Prep", f"{total_next_week_portions:,}", f"{portions_delta:+d} vs last week")
    with col2:
        st.metric("Est. Waste Avoided", f"R{est_rand_saved:,.0f}",
                   help="Rough estimate: current waste rate × next week's predicted portion value — prepping to a forecast instead of a flat guess trims this.")
    with col3:
        st.metric("Next 4 Weeks Revenue", f"R{next4_revenue:,.0f}")
    with col4:
        st.metric("Best Slot to Post Next", best_slot["post_time_slot"].split(" (")[0], best_slot["day_of_week"],
                   help=f"Predicted ~{best_slot['predicted_orders']:.1f} orders from a post in this slot, based on this account's own history.")

    st.subheader("Next Week's Prep Plan, by Meal")
    fig = px.bar(demand_forecast.sort_values("predicted_portions", ascending=False),
                 x="meal_name", y=["last_week_actual", "predicted_portions"],
                 barmode="group", labels={"value": "Portions", "meal_name": "", "variable": ""},
                 color_discrete_sequence=["#B7A996", "#FF6B4A"])
    fig.update_layout(legend_title_text="")
    st.plotly_chart(fig, width="stretch", key="chart_overview_demand")

    st.subheader("Revenue: History + 4-Week Forecast")
    st.plotly_chart(_revenue_chart(), width="stretch", key="chart_overview_revenue")


def _revenue_chart():
    hist = weekly_revenue[["week_number", "revenue"]].rename(columns={"revenue": "value"})
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=hist["week_number"], y=hist["value"], name="Actual",
                              line=dict(color="#B7A996")))
    fig.add_trace(go.Scatter(x=revenue_forecast["week_number"], y=revenue_forecast["predicted_revenue"],
                              name="Forecast", line=dict(color="#FF6B4A", dash="dash")))
    fig.add_trace(go.Scatter(
        x=pd.concat([revenue_forecast["week_number"], revenue_forecast["week_number"][::-1]]),
        y=pd.concat([revenue_forecast["high"], revenue_forecast["low"][::-1]]),
        fill="toself", fillcolor="rgba(255,107,74,0.15)", line=dict(width=0),
        name="Forecast range", hoverinfo="skip",
    ))
    fig.update_layout(xaxis_title="Week", yaxis_title="Revenue (R)", margin=dict(t=10, l=10, r=10, b=10))
    return fig


def render_demand():
    st.header("Weekly Demand Forecast")
    st.caption("Predicted portions per meal for next week, based on each meal's own trend, recent momentum, "
               "season, and promos — trained live on the order history.")

    display = demand_forecast[["meal_name", "last_week_actual", "predicted_portions", "delta_vs_last_week", "recommended_prep"]].copy()
    display = display.sort_values("predicted_portions", ascending=False).rename(columns={
        "meal_name": "Meal", "last_week_actual": "Last Week (actual)", "predicted_portions": "Next Week (predicted)",
        "delta_vs_last_week": "Change", "recommended_prep": f"Recommended Prep (+{int(safety_buffer_pct*100)}% buffer)",
    })
    st.dataframe(display, width="stretch", hide_index=True, key="table_demand")

    st.subheader("Per-Meal Trend")
    meal_choice = st.selectbox("Meal", sorted(weekly_meals["meal_name"].unique()), key="demand_meal_select")
    hist = weekly_meals[weekly_meals["meal_name"] == meal_choice].sort_values("week_number")
    pred_row = demand_forecast[demand_forecast["meal_name"] == meal_choice].iloc[0]

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=hist["week_number"], y=hist["portions_ordered"], mode="lines+markers",
                              name="Actual", line=dict(color="#B7A996")))
    fig.add_trace(go.Scatter(x=[pred_row["week_number"]], y=[pred_row["predicted_portions"]], mode="markers",
                              name="Predicted", marker=dict(color="#FF6B4A", size=12, symbol="star")))
    fig.update_layout(xaxis_title="Week", yaxis_title="Portions ordered", margin=dict(t=10, l=10, r=10, b=10))
    st.plotly_chart(fig, width="stretch", key="chart_demand_trend")


def render_posting():
    st.header("Best Posting Time Predictor")
    st.caption("Predicted orders generated within 24h of a post, by day and time slot — trained on this "
               "account's own post history, not general Instagram benchmarks.")

    heat = slot_grid.pivot(index="post_time_slot", columns="day_of_week", values="predicted_orders")
    heat = heat.reindex(index=TIME_SLOTS, columns=DOW_ORDER)
    fig = px.imshow(heat, color_continuous_scale=["#251D18", "#F2B84B", "#FF6B4A"],
                     labels=dict(color="Predicted orders"), aspect="auto")
    fig.update_layout(margin=dict(t=10, l=10, r=10, b=10))
    st.plotly_chart(fig, width="stretch", key="chart_posting_heatmap")

    st.subheader("Top 5 Slots to Post")
    top5 = slot_grid.sort_values("predicted_orders", ascending=False).head(5)
    st.dataframe(top5.rename(columns={"day_of_week": "Day", "post_time_slot": "Time Slot",
                                       "predicted_orders": "Predicted Orders"}),
                 width="stretch", hide_index=True, key="table_top_slots")

    st.subheader("Planning a Specific Post?")
    c1, c2 = st.columns(2)
    with c1:
        day_choice = st.selectbox("Day", DOW_ORDER, key="posting_day_select")
    with c2:
        slot_choice = st.selectbox("Time slot", TIME_SLOTS, key="posting_slot_select")
    row = slot_grid[(slot_grid["day_of_week"] == day_choice) & (slot_grid["post_time_slot"] == slot_choice)].iloc[0]
    st.metric(f"Predicted orders — {day_choice}, {slot_choice}", f"{row['predicted_orders']:.1f}")


def render_revenue():
    st.header("4-Week Revenue Forecast")
    st.plotly_chart(_revenue_chart(), width="stretch", key="chart_revenue_main")

    display = revenue_forecast.copy()
    display["week_label"] = "Week " + display["week_number"].astype(str)
    display = display[["week_label", "predicted_revenue", "low", "high", "ingredient_budget"]].rename(columns={
        "week_label": "Week", "predicted_revenue": "Predicted Revenue (R)",
        "low": "Low (R)", "high": "High (R)", "ingredient_budget": f"Suggested Ingredient Budget ({int(cogs_pct*100)}%)",
    })
    for col in display.columns[1:]:
        display[col] = display[col].round(0)
    st.dataframe(display, width="stretch", hide_index=True, key="table_revenue_forecast")

    st.caption("The shaded range comes from the spread of predictions across the model's individual decision "
               "trees (10th-90th percentile) — a rough uncertainty band, not a guarantee.")

    total_budget = revenue_forecast["ingredient_budget"].sum()
    st.metric("Total Ingredient Budget, Next 4 Weeks", f"R{total_budget:,.0f}",
               help=f"{int(cogs_pct*100)}% of forecast revenue — adjust the ingredient-cost slider in the sidebar.")


def render_model_performance():
    st.header("Model Performance")
    st.caption("How each model does on held-out data it wasn't trained on — so you know how much to trust the forecasts.")

    st.subheader("📦 Demand Forecaster")
    m1, m2 = st.columns(2)
    m1.metric("Mean Absolute Error", f"±{demand_metrics['mae']:.1f} portions",
               help=f"Evaluated on {demand_metrics['n_test']} held-out weeks.")
    m2.metric("R²", f"{demand_metrics['r2']:.2f}" if not np.isnan(demand_metrics["r2"]) else "n/a")
    fig1 = px.bar(demand_importance.sort_values("importance"), x="importance", y="feature", orientation="h")
    fig1.update_layout(height=320, margin=dict(t=10, l=10, r=10, b=10))
    st.plotly_chart(fig1, width="stretch", key="chart_demand_importance")

    st.subheader("📱 Posting Time Predictor")
    m3, m4 = st.columns(2)
    m3.metric("Mean Absolute Error", f"±{posting_metrics['mae']:.1f} orders",
               help=f"Evaluated on {posting_metrics['n_test']} held-out posts.")
    m4.metric("R²", f"{posting_metrics['r2']:.2f}" if not np.isnan(posting_metrics["r2"]) else "n/a")
    fig2 = px.bar(posting_importance.sort_values("importance"), x="importance", y="feature", orientation="h")
    fig2.update_layout(height=320, margin=dict(t=10, l=10, r=10, b=10))
    st.plotly_chart(fig2, width="stretch", key="chart_posting_importance")

    st.subheader("💰 Revenue Forecaster")
    m5, m6 = st.columns(2)
    m5.metric("Mean Absolute Error", f"±R{revenue_metrics['mae']:,.0f}",
               help=f"Evaluated on {revenue_metrics['n_test']} held-out weeks.")
    m6.metric("R²", f"{revenue_metrics['r2']:.2f}" if not np.isnan(revenue_metrics["r2"]) else "n/a")
    fig3 = px.bar(revenue_importance.sort_values("importance"), x="importance", y="feature", orientation="h")
    fig3.update_layout(height=320, margin=dict(t=10, l=10, r=10, b=10))
    st.plotly_chart(fig3, width="stretch", key="chart_revenue_importance")

    st.info("All three models are Random Forests trained fresh on whatever data is currently loaded — upload "
            "more weeks of history and performance typically improves, especially for the demand and revenue models.")


PAGE_RENDERERS = {
    "Overview": render_overview,
    "Demand Forecast": render_demand,
    "Posting Time Predictor": render_posting,
    "Revenue Forecast": render_revenue,
    "Model Performance": render_model_performance,
}

# Each page renders inside its own try/except so that an error on one page
# (e.g. from an unusual uploaded CSV) shows as an inline message rather than
# crashing the whole app on the next rerun triggered by switching pages.
try:
    PAGE_RENDERERS[page]()
except Exception as e:
    st.error(
        f"Something went wrong rendering the **{page}** page: `{type(e).__name__}: {e}`\n\n"
        "Try switching to another page and back, or check the uploaded CSV. "
        "If this keeps happening, please share this exact message so it can be fixed."
    )
    with st.expander("Full error details"):
        st.exception(e)

st.sidebar.divider()
st.sidebar.caption("Models: scikit-learn RandomForestRegressor × 3 · trained live, not pre-computed")
