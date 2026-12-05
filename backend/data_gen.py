"""Build a reproducible campus-canteen history.

Orders are the demand we want to predict. Plates served are capped by what the
kitchen actually cooked, so sales alone would hide unmet demand.
"""

from datetime import date, timedelta

import numpy as np
import pandas as pd

from config import DATA_PATH, HISTORY_END, HISTORY_START, MEAL_RATIO, RANDOM_SEED

HOLIDAYS = {
    date(2026, 5, 1),
    date(2026, 8, 15),
    date(2026, 10, 2),
    date(2026, 10, 20),
    date(2026, 11, 8),
    date(2026, 12, 25),
}

EXAM_WINDOWS = (
    (date(2026, 5, 11), date(2026, 5, 22)),
    (date(2026, 11, 9), date(2026, 11, 20)),
)

# Weekday footfall for a mid-sized college canteen. Monday is 0.
DOW_BASE = {0: 920, 1: 990, 2: 1040, 3: 980, 4: 860, 5: 270, 6: 230}

ITEMS = [
    {"item": "Idli", "meal": "Breakfast", "category": "South Indian", "unit_cost": 30, "share": 0.22, "waste_bias": 1.14},
    {"item": "Masala Dosa", "meal": "Breakfast", "category": "South Indian", "unit_cost": 50, "share": 0.18, "waste_bias": 1.20},
    {"item": "Poha", "meal": "Breakfast", "category": "Breakfast", "unit_cost": 35, "share": 0.12, "waste_bias": 1.16},
    {"item": "Medu Vada", "meal": "Breakfast", "category": "South Indian", "unit_cost": 30, "share": 0.10, "waste_bias": 1.30},
    {"item": "Filter Coffee", "meal": "Breakfast", "category": "Beverage", "unit_cost": 20, "share": 0.30, "waste_bias": 1.06},
    {"item": "Tea", "meal": "Breakfast", "category": "Beverage", "unit_cost": 12, "share": 0.34, "waste_bias": 1.08},
    {"item": "Veg Thali", "meal": "Lunch", "category": "Meal", "unit_cost": 90, "share": 0.36, "waste_bias": 1.18},
    {"item": "Chicken Biryani", "meal": "Lunch", "category": "Meal", "unit_cost": 150, "share": 0.16, "waste_bias": 1.34},
    {"item": "Curd Rice", "meal": "Lunch", "category": "South Indian", "unit_cost": 45, "share": 0.12, "waste_bias": 1.24},
    {"item": "Veg Fried Rice", "meal": "Lunch", "category": "Meal", "unit_cost": 80, "share": 0.14, "waste_bias": 1.16},
    {"item": "Paneer Butter Masala", "meal": "Lunch", "category": "Meal", "unit_cost": 120, "share": 0.10, "waste_bias": 1.38},
    {"item": "Chapati Combo", "meal": "Lunch", "category": "Meal", "unit_cost": 70, "share": 0.15, "waste_bias": 1.12},
    {"item": "Samosa", "meal": "Snacks", "category": "Snack", "unit_cost": 20, "share": 0.28, "waste_bias": 1.22},
    {"item": "Veg Puff", "meal": "Snacks", "category": "Snack", "unit_cost": 25, "share": 0.20, "waste_bias": 1.18},
    {"item": "Fruit Bowl", "meal": "Snacks", "category": "Healthy", "unit_cost": 60, "share": 0.11, "waste_bias": 1.46},
    {"item": "Masala Chai", "meal": "Snacks", "category": "Beverage", "unit_cost": 15, "share": 0.42, "waste_bias": 1.07},
]

DOW_BOOST = {
    ("Chicken Biryani", 2): 1.24,
    ("Masala Dosa", 0): 1.16,
    ("Veg Thali", 0): 1.08,
    ("Samosa", 4): 1.18,
    ("Idli", 1): 1.10,
    ("Fruit Bowl", 3): 1.12,
}

COMFORT = {"Poha", "Curd Rice", "Tea", "Masala Chai", "Idli", "Chapati Combo"}
PREMIUM = {"Chicken Biryani", "Paneer Butter Masala", "Fruit Bowl"}


def is_exam_day(d: date) -> bool:
    return any(start <= d <= end for start, end in EXAM_WINDOWS)


def is_holiday(d: date) -> bool:
    return d in HOLIDAYS


def generate(seed: int = RANDOM_SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for ts in pd.date_range(HISTORY_START, HISTORY_END, freq="D"):
        d = ts.date()
        dow = d.weekday()
        holiday = is_holiday(d)
        exam = is_exam_day(d)
        if holiday:
            scale = 0.35
        elif exam:
            scale = 0.74
        else:
            scale = 1.0
        noise = float(np.clip(rng.normal(1, 0.045), 0.85, 1.15))
        day_footfall = max(30, int(round(DOW_BASE[dow] * scale * noise)))
        season = 1 + 0.05 * np.sin(2 * np.pi * ts.dayofyear / 365)

        for spec in ITEMS:
            meal_footfall = max(1, int(round(day_footfall * MEAL_RATIO[spec["meal"]])))
            boost = DOW_BOOST.get((spec["item"], dow), 1.0)
            if exam and spec["item"] in COMFORT:
                boost *= 1.14
            if exam and spec["item"] in PREMIUM:
                boost *= 0.82
            if dow >= 5 and spec["item"] in PREMIUM:
                boost *= 0.78
            item_noise = float(np.clip(rng.normal(1, 0.07), 0.75, 1.28))
            orders = int(round(max(0, meal_footfall * spec["share"] * boost * season * item_noise)))
            prep_mult = spec["waste_bias"] * float(rng.uniform(0.95, 1.12))
            prepared = int(round(max(0, orders * prep_mult)))
            consumed = min(prepared, orders)
            rows.append(
                {
                    "date": d.isoformat(),
                    "day_name": d.strftime("%A"),
                    "day_of_week": dow,
                    "month": d.month,
                    "is_weekend": int(dow >= 5),
                    "is_exam": int(exam),
                    "is_holiday": int(holiday),
                    "day_footfall": day_footfall,
                    "meal": spec["meal"],
                    "meal_footfall": meal_footfall,
                    "item": spec["item"],
                    "category": spec["category"],
                    "unit_cost": spec["unit_cost"],
                    "orders": orders,
                    "prepared_qty": prepared,
                    "consumed_qty": consumed,
                    "wasted_qty": prepared - consumed,
                    "unmet_qty": orders - consumed,
                }
            )
    return pd.DataFrame(rows)


def save_history(df: pd.DataFrame | None = None) -> pd.DataFrame:
    df = generate() if df is None else df
    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(DATA_PATH, index=False)
    return df


def next_service_date(last: date) -> date:
    return last + timedelta(days=1)
