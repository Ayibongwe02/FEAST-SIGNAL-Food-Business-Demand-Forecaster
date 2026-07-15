"""Generates two synthetic-but-realistic CSVs for a South African home-chef /
meal-prep business:

- data/meal_orders.csv    : per-meal portions ordered on each of the two
                             weekly delivery days (Tue & Fri), across 16 weeks
- data/engagement_log.csv : Instagram post performance (day/time posted vs
                             likes/comments/shares/orders generated), ~5-6
                             posts/week across the same 16 weeks

Both are built with real structure: a growth trend, weekday/weekend and
winter-comfort-food seasonality, meal-level popularity differences, a couple
of promo weeks, and noise -- so the models trained on them in app.py produce
genuinely different (not degenerate) predictions.
"""
import numpy as np
import pandas as pd

rng = np.random.default_rng(42)

END_DATE = pd.Timestamp("2026-07-12")  # most recent Sunday before "today"
N_WEEKS = 16
START_DATE = END_DATE - pd.Timedelta(weeks=N_WEEKS - 1)
START_DATE = START_DATE - pd.Timedelta(days=START_DATE.weekday())  # snap to that week's Monday

MEALS = [
    ("Chicken Curry & Rice", 85.0, "comfort"),
    ("Beef Stew & Pap", 90.0, "comfort"),
    ("Grilled Chicken & Salad", 80.0, "light"),
    ("Bunny Chow (Lamb)", 95.0, "comfort"),
    ("Vegetable Biryani", 75.0, "light"),
    ("Mac 'n Cheese Bake", 65.0, "comfort"),
]
# base weekly popularity weight per meal (relative demand level)
BASE_POPULARITY = {
    "Chicken Curry & Rice": 46,
    "Beef Stew & Pap": 40,
    "Grilled Chicken & Salad": 30,
    "Bunny Chow (Lamb)": 34,
    "Vegetable Biryani": 24,
    "Mac 'n Cheese Bake": 28,
}

DELIVERY_DOWS = [1, 4]  # Tuesday, Friday (Mon=0)
PROMO_WEEKS = {3, 9, 13}  # weeks with a promo push (0-indexed)

order_rows = []
for w in range(N_WEEKS):
    week_monday = START_DATE + pd.Timedelta(weeks=w)
    growth = 1.0 + 0.018 * w  # ~1.8%/week organic follower->order growth
    # winter (SA June-Aug) mild seasonal lift for comfort food
    winter_lift = 1.12 if week_monday.month in (6, 7, 8) else 1.0
    promo = 1.22 if w in PROMO_WEEKS else 1.0

    for dow in DELIVERY_DOWS:
        delivery_date = week_monday + pd.Timedelta(days=dow)
        weekend_prep_lift = 1.08 if dow == 4 else 1.0  # Friday slightly busier
        for meal_name, price, kind in MEALS:
            base = BASE_POPULARITY[meal_name] / len(DELIVERY_DOWS)
            season = winter_lift if kind == "comfort" else (0.95 if week_monday.month in (6, 7, 8) else 1.0)
            noise = rng.normal(1.0, 0.14)
            portions_ordered = max(0, round(base * growth * season * promo * weekend_prep_lift * noise))

            buffer_pct = rng.uniform(0.05, 0.15)
            portions_prepped = round(portions_ordered * (1 + buffer_pct))
            portions_wasted = max(0, portions_prepped - portions_ordered)

            order_rows.append({
                "delivery_date": delivery_date.date().isoformat(),
                "day_of_week": delivery_date.day_name(),
                "week_number": w + 1,
                "meal_name": meal_name,
                "unit_price_rand": price,
                "portions_ordered": int(portions_ordered),
                "portions_prepped": int(portions_prepped),
                "portions_wasted": int(portions_wasted),
                "promo_active": int(w in PROMO_WEEKS),
            })

orders_df = pd.DataFrame(order_rows)
orders_df.to_csv("data/meal_orders.csv", index=False)

# ---------------------------------------------------------------------------
# Engagement log: 5-6 posts a week, various day/time slots
# ---------------------------------------------------------------------------
TIME_SLOTS = ["Early Morning (6-8am)", "Morning (9-11am)", "Midday (12-2pm)",
              "Afternoon (3-5pm)", "Evening (6-8pm)", "Night (9-11pm)"]

# relative performance multiplier by time slot (evening & midday best -- typical
# food-content engagement windows) and by day (weekend best)
SLOT_MULT = {
    "Early Morning (6-8am)": 0.65, "Morning (9-11am)": 0.85, "Midday (12-2pm)": 1.15,
    "Afternoon (3-5pm)": 0.9, "Evening (6-8pm)": 1.35, "Night (9-11pm)": 0.75,
}
DOW_MULT = {"Monday": 0.85, "Tuesday": 0.95, "Wednesday": 1.0, "Thursday": 1.05,
            "Friday": 1.15, "Saturday": 1.3, "Sunday": 1.2}

engagement_rows = []
for w in range(N_WEEKS):
    week_monday = START_DATE + pd.Timedelta(weeks=w)
    n_posts = rng.integers(5, 7)
    post_days = rng.choice(7, size=n_posts, replace=False)
    growth = 1.0 + 0.02 * w  # follower growth over time
    promo = 1.25 if w in PROMO_WEEKS else 1.0

    for d in post_days:
        post_date = week_monday + pd.Timedelta(days=int(d))
        dow_name = post_date.day_name()
        slot = rng.choice(TIME_SLOTS)
        mult = SLOT_MULT[slot] * DOW_MULT[dow_name] * growth * promo * rng.normal(1.0, 0.18)
        mult = max(0.2, mult)

        likes = max(3, round(rng.normal(60, 12) * mult))
        comments = max(0, round(rng.normal(6, 2) * mult))
        shares = max(0, round(rng.normal(3, 1.5) * mult))
        saves = max(0, round(rng.normal(9, 3) * mult))
        orders_from_post = max(0, round(rng.normal(2.2, 0.9) * mult))

        engagement_rows.append({
            "post_date": post_date.date().isoformat(),
            "day_of_week": dow_name,
            "week_number": w + 1,
            "post_time_slot": slot,
            "likes": int(likes),
            "comments": int(comments),
            "shares": int(shares),
            "saves": int(saves),
            "orders_from_post_24h": int(orders_from_post),
        })

engagement_df = pd.DataFrame(engagement_rows)
engagement_df.to_csv("data/engagement_log.csv", index=False)

print("orders:", orders_df.shape, "engagement:", engagement_df.shape)
print(orders_df.head())
print(engagement_df.head())
