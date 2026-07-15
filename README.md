# MENU SIGNAL — Demand, Posting Time & Revenue Forecaster for Food Businesses

An interactive Streamlit dashboard built for home chefs, meal-prep services, and
small caterers who take orders over Instagram. It trains three real models
live on the business's own order and engagement history — not static
averages — and turns them into three decisions an owner makes every week:

1. **How many portions of each meal to prep** (so they stop over-cooking and
   throwing food away, or under-cooking and turning away orders)
2. **When to post on Instagram** for the best shot at orders, based on their
   own account's history — not generic "best time to post" advice
3. **How much revenue to expect over the next 4 weeks**, so they can plan
   ingredient spend ahead of time instead of reacting week to week

## Why this matters for the client

Food waste and under-prepping are usually the single biggest cost lever for
a small food business — a demand forecast that's even modestly better than
"guess based on last week" pays for itself quickly. The revenue forecast
turns that into a concrete ingredient budget, and the posting-time model
answers the question every home-chef-on-Instagram business asks: *when do I
actually get the most orders from a post?*

## What's under the hood

- **Weekly demand forecaster** — a `RandomForestRegressor` trained per meal
  on lag features (last week, two weeks ago, 3-week rolling average),
  season (SA winter comfort-food lift), and promo activity. Forecasts next
  week's portions per meal, then adds a configurable safety buffer to turn
  that into a prep number.
- **Best posting time predictor** — a second `RandomForestRegressor` trained
  only on day-of-week + time-slot + a follower-growth trend, predicting
  orders generated within 24h of a post. Deliberately excludes likes/
  comments/shares as inputs, since those aren't known *before* you post —
  this predicts scheduling value, not just correlates with engagement.
- **4-week revenue forecaster** — a third `RandomForestRegressor` trained on
  weekly revenue (portions × price), forecast iteratively 4 weeks out with
  each step feeding into the next. The shaded confidence band comes from
  the spread of predictions across the forest's individual trees.

All three train fresh every time the app runs or new data is uploaded —
this is live modeling on the business's own numbers, the same design
principle used in the companion [Churn Signal](https://github.com) dashboard
this project is built alongside.

## Pages

- **Overview** — next week's total prep, estimated waste avoided, 4-week
  revenue total, and the single best slot to post next
- **Demand Forecast** — per-meal table (last week vs. predicted vs.
  recommended prep) plus a per-meal trend chart
- **Posting Time Predictor** — a day × time-slot heatmap of predicted
  orders, a top-5 slot leaderboard, and a "what if I post at X on Y"
  calculator
- **Revenue Forecast** — actual + 4-week-forecast chart with a confidence
  band, and a suggested ingredient budget based on a configurable
  cost-of-goods percentage
- **Model Performance** — MAE/R² and feature importances for all three
  models, so the client can see how much to trust each forecast

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Or with Docker:

```bash
docker compose up --build
```

Open **http://localhost:8501**.

## Using your own data

Upload in the sidebar:
- **Meal orders CSV**: `delivery_date, day_of_week, week_number, meal_name,
  unit_price_rand, portions_ordered, portions_prepped, portions_wasted,
  promo_active` — one row per meal per delivery day.
- **Instagram engagement log CSV**: `post_date, day_of_week, week_number,
  post_time_slot, likes, comments, shares, saves, orders_from_post_24h` —
  one row per post.

If nothing is uploaded, the app falls back to a bundled 16-week sample
dataset (`data/meal_orders.csv`, `data/engagement_log.csv`) so there's
always something to demo.

The **prep safety buffer** and **ingredient cost %** sliders in the sidebar
adjust how the demand and revenue forecasts are translated into concrete
prep and budget numbers — tune these to match the client's actual margins.

## Troubleshooting (Streamlit Community Cloud)

**Dependency install fails:** `requirements.txt` already uses minimum-version
ranges to avoid this. Set the Python version explicitly in "Advanced
settings" at deploy time rather than relying on `runtime.txt`.

**Missing-data message on startup:** confirm the sample CSVs are actually
committed with `git ls-files data/` — if that prints nothing, run
`git add data/ && git commit && git push`.

**Need more history for a reliable forecast:** the demand and revenue models
need lag features (at least 4 weeks per meal / 4 weeks overall) — with less
than that, forecasts fall back to whatever data is available and the
Model Performance page will show a wider error margin.

## Tech stack

- **App/UI:** Streamlit, Plotly
- **Models:** scikit-learn `RandomForestRegressor` × 3, trained live in-app
- **Data:** pandas
- **Deployment:** Docker / docker-compose, plain Python, or Streamlit
  Community Cloud
