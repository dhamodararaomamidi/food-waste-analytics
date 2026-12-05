"""Analytics and next-day preparation plans on top of the trained forest."""

from datetime import date

import numpy as np
import pandas as pd
from joblib import load

from config import DATA_PATH, MEAL_RATIO, MEALS, MODEL_PATH
from data_gen import is_exam_day, is_holiday

ALLOWED_MEALS = {"All", *MEALS}


def _num(value, places=0):
    number = float(value)
    if places == 0:
        return int(round(number))
    return round(number, places)


class Service:
    def __init__(self, history: pd.DataFrame, artifact: dict):
        self.history = history
        self.artifact = artifact
        self.model = artifact["model"]
        self.features = artifact["features"]

    @classmethod
    def load(cls) -> "Service":
        if not MODEL_PATH.exists() or not DATA_PATH.exists():
            from train import train

            train()
        history = pd.read_csv(DATA_PATH, parse_dates=["date"])
        return cls(history, load(MODEL_PATH))

    def _window(self, days: int, meal: str) -> pd.DataFrame:
        if meal not in ALLOWED_MEALS:
            raise ValueError("meal must be All, Breakfast, Lunch, or Snacks")
        if days < 0 or days > 400:
            raise ValueError("days must be between 0 and 400")
        df = self.history
        if days:
            end = df["date"].max()
            start = end - pd.Timedelta(days=days - 1)
            df = df[df["date"] >= start]
        if meal != "All":
            df = df[df["meal"] == meal]
        return df

    def overview(self, days: int = 30, meal: str = "All") -> dict:
        df = self._window(days, meal)
        prepared = int(df["prepared_qty"].sum())
        consumed = int(df["consumed_qty"].sum())
        wasted = int(df["wasted_qty"].sum())
        orders = int(df["orders"].sum())
        priced = df.assign(waste_cost=df["wasted_qty"] * df["unit_cost"], line_cost=df["prepared_qty"] * df["unit_cost"])
        waste_cost = float(priced["waste_cost"].sum())
        procurement = float(priced["line_cost"].sum())
        by_item = priced.groupby(["item", "meal"], as_index=False).agg(
            consumed=("consumed_qty", "sum"),
            wasted=("wasted_qty", "sum"),
            prepared=("prepared_qty", "sum"),
            waste_cost=("waste_cost", "sum"),
        )
        by_item["wastePct"] = np.where(by_item["prepared"] > 0, 100 * by_item["wasted"] / by_item["prepared"], 0)
        popular = by_item.sort_values("consumed", ascending=False).head(5)
        wasted_top = by_item.sort_values("wasted", ascending=False).head(5)
        span_days = int(df["date"].nunique())
        return {
            "from": df["date"].min().strftime("%Y-%m-%d") if len(df) else None,
            "to": df["date"].max().strftime("%Y-%m-%d") if len(df) else None,
            "spanDays": span_days,
            "prepared": prepared,
            "consumed": consumed,
            "wasted": wasted,
            "orders": orders,
            "unmet": int(df["unmet_qty"].sum()),
            "wastePct": round(100 * wasted / prepared, 1) if prepared else 0,
            "procurementCost": round(procurement, 2),
            "wasteCost": round(waste_cost, 2),
            "avgDailyWasteCost": round(waste_cost / span_days, 2) if span_days else 0,
            "popular": [
                {"item": r.item, "meal": r.meal, "consumed": int(r.consumed)}
                for r in popular.itertuples(index=False)
            ],
            "mostWasted": [
                {
                    "item": r.item,
                    "meal": r.meal,
                    "wasted": int(r.wasted),
                    "wastePct": round(float(r.wastePct), 1),
                    "wasteCost": round(float(r.waste_cost), 2),
                }
                for r in wasted_top.itertuples(index=False)
            ],
        }

    def consumption(self, days: int = 30, meal: str = "All") -> dict:
        df = self._window(days, meal)
        daily = (
            df.groupby("date", as_index=False)[["prepared_qty", "consumed_qty", "wasted_qty", "orders"]]
            .sum()
            .sort_values("date")
        )
        by_item = (
            df.groupby(["item", "meal"], as_index=False)[["consumed_qty", "orders", "prepared_qty"]]
            .sum()
            .sort_values("consumed_qty", ascending=False)
        )
        return {
            "daily": [
                {
                    "date": row.date.strftime("%Y-%m-%d"),
                    "prepared": int(row.prepared_qty),
                    "consumed": int(row.consumed_qty),
                    "wasted": int(row.wasted_qty),
                    "orders": int(row.orders),
                }
                for row in daily.itertuples(index=False)
            ],
            "byItem": [
                {
                    "item": row.item,
                    "meal": row.meal,
                    "consumed": int(row.consumed_qty),
                    "orders": int(row.orders),
                    "prepared": int(row.prepared_qty),
                }
                for row in by_item.itertuples(index=False)
            ],
        }

    def wastage(self, days: int = 30, meal: str = "All") -> dict:
        df = self._window(days, meal)
        items = (
            df.groupby(["item", "meal", "category", "unit_cost"], as_index=False)
            .agg(
                prepared=("prepared_qty", "sum"),
                consumed=("consumed_qty", "sum"),
                wasted=("wasted_qty", "sum"),
                orders=("orders", "sum"),
            )
        )
        items["wasteCost"] = items["wasted"] * items["unit_cost"]
        items["wastePct"] = np.where(items["prepared"] > 0, 100 * items["wasted"] / items["prepared"], 0)
        items = items.sort_values("wasteCost", ascending=False)

        categories = (
            items.groupby("category", as_index=False)
            .agg(wasted=("wasted", "sum"), wasteCost=("wasteCost", "sum"), prepared=("prepared", "sum"))
        )
        categories["wastePct"] = np.where(
            categories["prepared"] > 0, 100 * categories["wasted"] / categories["prepared"], 0
        )
        categories = categories.sort_values("wasteCost", ascending=False)
        return {
            "items": [
                {
                    "item": r.item,
                    "meal": r.meal,
                    "category": r.category,
                    "unitCost": int(r.unit_cost),
                    "prepared": int(r.prepared),
                    "consumed": int(r.consumed),
                    "wasted": int(r.wasted),
                    "orders": int(r.orders),
                    "wastePct": round(float(r.wastePct), 1),
                    "wasteCost": round(float(r.wasteCost), 2),
                }
                for r in items.itertuples(index=False)
            ],
            "byCategory": [
                {
                    "category": r.category,
                    "wasted": int(r.wasted),
                    "wasteCost": round(float(r.wasteCost), 2),
                    "wastePct": round(float(r.wastePct), 1),
                }
                for r in categories.itertuples(index=False)
            ],
        }

    def _estimated_visitors(self, service_day: date) -> int:
        daily = (
            self.history.groupby("date", as_index=False)
            .agg(
                day_footfall=("day_footfall", "first"),
                day_of_week=("day_of_week", "first"),
                is_holiday=("is_holiday", "first"),
            )
            .sort_values("date")
        )
        same = daily[daily["day_of_week"] == service_day.weekday()]
        if not is_holiday(service_day):
            same = same[same["is_holiday"] == 0]
        sample = same.tail(8)
        if sample.empty:
            sample = daily.tail(8)
        return int(round(sample["day_footfall"].mean()))

    def predict(self, meal: str = "All", visitors: int | None = None) -> dict:
        if meal not in ALLOWED_MEALS:
            raise ValueError("meal must be All, Breakfast, Lunch, or Snacks")
        if visitors is not None and not 50 <= visitors <= 5000:
            raise ValueError("visitors must be between 50 and 5000")

        last = self.history["date"].max().date()
        service_day = date.fromordinal(last.toordinal() + 1)
        estimated = self._estimated_visitors(service_day)
        day_footfall = estimated if visitors is None else int(visitors)
        catalog = (
            self.history[["item", "meal", "category", "unit_cost"]]
            .drop_duplicates()
            .sort_values(["meal", "item"])
        )
        if meal != "All":
            catalog = catalog[catalog["meal"] == meal]

        rows = []
        for spec in catalog.itertuples(index=False):
            item_hist = self.history[self.history["item"] == spec.item].sort_values("date")
            lag_1 = float(item_hist.iloc[-1]["orders"])
            lag_day = pd.Timestamp(service_day) - pd.Timedelta(days=7)
            lagged = item_hist[item_hist["date"] == lag_day]
            lag_7 = float(lagged.iloc[0]["orders"]) if len(lagged) else lag_1
            roll_7 = float(item_hist.tail(7)["orders"].mean())
            meal_footfall = max(1, int(round(day_footfall * MEAL_RATIO[spec.meal])))
            vector = {name: 0.0 for name in self.features}
            vector.update(
                {
                    "day_of_week": service_day.weekday(),
                    "month": service_day.month,
                    "is_weekend": int(service_day.weekday() >= 5),
                    "is_exam": int(is_exam_day(service_day)),
                    "is_holiday": int(is_holiday(service_day)),
                    "meal_footfall": meal_footfall,
                    "lag_1": lag_1,
                    "lag_7": lag_7,
                    "roll_7": roll_7,
                    f"item_{spec.item}": 1.0,
                    f"meal_{spec.meal}": 1.0,
                }
            )
            pred = float(self.model.predict(pd.DataFrame([vector])[self.features])[0])
            pred = max(0.0, pred)
            mae = float(self.artifact["item_mae"].get(spec.item, self.artifact["global_mae"]))
            recommended = int(np.ceil(pred + self.artifact["buffer_of_mae"] * mae))
            same_days = item_hist[item_hist["day_of_week"] == service_day.weekday()].tail(8)
            usual_prep = int(round(same_days["prepared_qty"].mean())) if len(same_days) else recommended
            usual_prepared = int(same_days["prepared_qty"].sum())
            usual_wasted = int(same_days["wasted_qty"].sum())
            usual_waste_pct = round(100 * usual_wasted / usual_prepared, 1) if usual_prepared else 0
            leftover_if_usual = max(0, usual_prep - pred)
            leftover_if_rec = max(0, recommended - pred)
            rows.append(
                {
                    "item": spec.item,
                    "meal": spec.meal,
                    "category": spec.category,
                    "unitCost": int(spec.unit_cost),
                    "predictedDemand": round(pred, 1),
                    "recommendedQty": recommended,
                    "buffer": round(recommended - pred, 1),
                    "typicalError": round(mae, 1),
                    "usualPrep": usual_prep,
                    "usualWastePct": usual_waste_pct,
                    "wasteCostIfUsual": round(leftover_if_usual * spec.unit_cost, 2),
                    "wasteCostIfRecommended": round(leftover_if_rec * spec.unit_cost, 2),
                }
            )

        meal_order = {name: index for index, name in enumerate(MEALS)}
        rows.sort(key=lambda row: (meal_order.get(row["meal"], 9), -row["predictedDemand"]))
        usual_cost = sum(row["wasteCostIfUsual"] for row in rows)
        rec_cost = sum(row["wasteCostIfRecommended"] for row in rows)
        return {
            "date": service_day.isoformat(),
            "dayName": service_day.strftime("%A"),
            "estimatedVisitors": estimated,
            "visitors": day_footfall,
            "usingCustomVisitors": visitors is not None,
            "isWeekend": service_day.weekday() >= 5,
            "isHoliday": is_holiday(service_day),
            "isExam": is_exam_day(service_day),
            "items": rows,
            "totals": {
                "predictedDemand": round(sum(row["predictedDemand"] for row in rows), 1),
                "recommendedQty": int(sum(row["recommendedQty"] for row in rows)),
                "usualPrep": int(sum(row["usualPrep"] for row in rows)),
                "wasteCostIfUsual": round(usual_cost, 2),
                "wasteCostIfRecommended": round(rec_cost, 2),
                "savings": round(usual_cost - rec_cost, 2),
            },
        }

    def model_report(self) -> dict:
        return {
            "metrics": self.artifact["metrics"],
            "backtest": self.artifact["backtest"],
            "importance": self.artifact["importance"],
            "bufferOfMae": self.artifact["buffer_of_mae"],
            "charts": [
                "/api/charts/actual_vs_predicted.png",
                "/api/charts/feature_importance.png",
                "/api/charts/residuals.png",
            ],
        }
