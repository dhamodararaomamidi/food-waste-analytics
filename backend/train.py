"""Train a Random Forest to predict plates ordered for each item and day."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import dump
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from config import BUFFER_OF_MAE, DATA_PATH, HOLDOUT_DAYS, MODEL_PATH, OUTPUT_DIR, RANDOM_SEED
from data_gen import save_history

FEATURE_LABELS = {
    "day_of_week": "Day of week",
    "month": "Month",
    "is_weekend": "Weekend",
    "is_exam": "Exam period",
    "is_holiday": "Holiday",
    "meal_footfall": "Meal footfall",
    "lag_1": "Yesterday's demand",
    "lag_7": "Demand 7 days ago",
    "roll_7": "7-day average demand",
}

NUMERIC = [
    "day_of_week",
    "month",
    "is_weekend",
    "is_exam",
    "is_holiday",
    "meal_footfall",
    "lag_1",
    "lag_7",
    "roll_7",
]

INK = "#1c1915"
GREEN = "#1f6b4a"
TERRA = "#c45c26"
PAPER = "#fffdf8"
MEAL_COLORS = {"Breakfast": "#b8881a", "Lunch": "#1f6b4a", "Snacks": "#c45c26"}


def add_lags(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(["item", "date"]).copy()
    grouped = df.groupby("item", group_keys=False)["orders"]
    df["lag_1"] = grouped.shift(1)
    df["lag_7"] = grouped.shift(7)
    df["roll_7"] = grouped.transform(lambda s: s.shift(1).rolling(7, min_periods=7).mean())
    return df.dropna(subset=["lag_1", "lag_7", "roll_7"]).reset_index(drop=True)


def design_matrix(df: pd.DataFrame) -> pd.DataFrame:
    encoded = pd.get_dummies(df[["item", "meal"]], columns=["item", "meal"], dtype=float)
    return pd.concat([df[NUMERIC].astype(float), encoded], axis=1)


def label_feature(name: str) -> str:
    if name in FEATURE_LABELS:
        return FEATURE_LABELS[name]
    if name.startswith("item_"):
        return f"Item: {name.removeprefix('item_')}"
    if name.startswith("meal_"):
        return f"Meal: {name.removeprefix('meal_')}"
    return name


def _style_ax(ax):
    ax.set_facecolor(PAPER)
    ax.tick_params(colors=INK, labelsize=9)
    for spine in ax.spines.values():
        spine.set_color("#e6dfd2")
    ax.grid(axis="y", color="#e6dfd2", linewidth=0.8)
    ax.set_axisbelow(True)


def save_plots(test: pd.DataFrame, importance: list[tuple[str, float]]) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(7.2, 5.4), facecolor=PAPER)
    _style_ax(ax)
    for meal, part in test.groupby("meal"):
        ax.scatter(
            part["orders"],
            part["pred"],
            s=18,
            alpha=0.75,
            label=meal,
            c=MEAL_COLORS.get(meal, INK),
            edgecolors="none",
        )
    hi = float(max(test["orders"].max(), test["pred"].max()) * 1.05)
    ax.plot([0, hi], [0, hi], color=INK, linewidth=1)
    ax.set_xlim(0, hi)
    ax.set_ylim(0, hi)
    ax.set_xlabel("Actual orders")
    ax.set_ylabel("Predicted orders")
    ax.set_title("Held-out days: predicted vs actual demand")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "actual_vs_predicted.png", dpi=140, bbox_inches="tight", facecolor=PAPER)
    plt.close(fig)

    top = importance[:10][::-1]
    fig, ax = plt.subplots(figsize=(7.2, 5.2), facecolor=PAPER)
    _style_ax(ax)
    ax.barh([label_feature(n) for n, _ in top], [v for _, v in top], color=GREEN)
    ax.set_xlabel("Importance")
    ax.set_title("What the forest uses most")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "feature_importance.png", dpi=140, bbox_inches="tight", facecolor=PAPER)
    plt.close(fig)

    residual = test["pred"] - test["orders"]
    fig, ax = plt.subplots(figsize=(7.2, 4.6), facecolor=PAPER)
    _style_ax(ax)
    ax.hist(residual, bins=28, color=TERRA, edgecolor=PAPER)
    ax.axvline(0, color=INK, linewidth=1)
    ax.set_xlabel("Predicted minus actual orders")
    ax.set_ylabel("Item-days")
    ax.set_title("Forecast residuals on held-out days")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "residuals.png", dpi=140, bbox_inches="tight", facecolor=PAPER)
    plt.close(fig)


def train() -> dict:
    history = save_history()
    history["date"] = pd.to_datetime(history["date"])
    framed = add_lags(history)
    features = design_matrix(framed)
    target = framed["orders"].astype(float)

    dates = sorted(framed["date"].unique())
    holdout = set(dates[-HOLDOUT_DAYS:])
    test_mask = framed["date"].isin(holdout)
    X_train, X_test = features.loc[~test_mask], features.loc[test_mask]
    y_train, y_test = target.loc[~test_mask], target.loc[test_mask]

    model = RandomForestRegressor(
        n_estimators=300,
        max_depth=16,
        min_samples_leaf=2,
        random_state=RANDOM_SEED,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)
    pred = model.predict(X_test)

    mae = float(mean_absolute_error(y_test, pred))
    rmse = float(np.sqrt(mean_squared_error(y_test, pred)))
    r2 = float(r2_score(y_test, pred))

    test = framed.loc[test_mask].copy()
    test["pred"] = pred
    test["abs_err"] = (test["orders"] - test["pred"]).abs()
    item_mae = {item: float(val) for item, val in test.groupby("item")["abs_err"].mean().items()}
    test["item_mae"] = test["item"].map(item_mae)
    test["recommended"] = np.ceil(test["pred"] + BUFFER_OF_MAE * test["item_mae"]).clip(lower=0).astype(int)
    test["rec_waste"] = (test["recommended"] - test["orders"]).clip(lower=0)
    test["rec_unmet"] = (test["orders"] - test["recommended"]).clip(lower=0)

    hist_waste_cost = float((test["wasted_qty"] * test["unit_cost"]).sum())
    rec_waste_cost = float((test["rec_waste"] * test["unit_cost"]).sum())
    hist_prepared = int(test["prepared_qty"].sum())
    rec_prepared = int(test["recommended"].sum())
    savings = hist_waste_cost - rec_waste_cost

    importance = sorted(
        zip(features.columns, model.feature_importances_.tolist()),
        key=lambda pair: pair[1],
        reverse=True,
    )
    save_plots(test, importance)

    artifact = {
        "model": model,
        "features": list(features.columns),
        "buffer_of_mae": BUFFER_OF_MAE,
        "item_mae": item_mae,
        "global_mae": mae,
        "metrics": {
            "mae": round(mae, 2),
            "rmse": round(rmse, 2),
            "r2": round(r2, 3),
            "trainRows": int((~test_mask).sum()),
            "testRows": int(test_mask.sum()),
            "testFrom": pd.Timestamp(min(holdout)).strftime("%Y-%m-%d"),
            "testTo": pd.Timestamp(max(holdout)).strftime("%Y-%m-%d"),
            "algorithm": "RandomForestRegressor",
        },
        "backtest": {
            "from": pd.Timestamp(min(holdout)).strftime("%Y-%m-%d"),
            "to": pd.Timestamp(max(holdout)).strftime("%Y-%m-%d"),
            "historicalWasteCost": round(hist_waste_cost, 2),
            "recommendedWasteCost": round(rec_waste_cost, 2),
            "savings": round(savings, 2),
            "savingsPct": round(100 * savings / hist_waste_cost, 1) if hist_waste_cost else 0,
            "historicalWastePct": round(100 * test["wasted_qty"].sum() / hist_prepared, 1),
            "recommendedWastePct": round(100 * test["rec_waste"].sum() / rec_prepared, 1) if rec_prepared else 0,
            "historicalUnmet": int(test["unmet_qty"].sum()),
            "recommendedUnmet": int(test["rec_unmet"].sum()),
            "historicalWasted": int(test["wasted_qty"].sum()),
            "recommendedWasted": int(test["rec_waste"].sum()),
        },
        "importance": [
            {"feature": name, "label": label_feature(name), "importance": round(float(score), 4)}
            for name, score in importance[:12]
        ],
    }
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    dump(artifact, MODEL_PATH)

    print(f"History rows: {len(history):,}  |  saved {DATA_PATH}")
    print(f"Train rows: {artifact['metrics']['trainRows']:,}  Test rows: {artifact['metrics']['testRows']:,}")
    print(f"MAE {mae:.2f} plates   RMSE {rmse:.2f}   R2 {r2:.3f}")
    print(
        "Held-out waste cost "
        f"Rs {hist_waste_cost:,.0f} -> Rs {rec_waste_cost:,.0f} "
        f"({artifact['backtest']['savingsPct']}% lower)"
    )
    print(
        f"Wasted plates {artifact['backtest']['historicalWasted']:,} -> "
        f"{artifact['backtest']['recommendedWasted']:,}   "
        f"Unmet {artifact['backtest']['historicalUnmet']:,} -> "
        f"{artifact['backtest']['recommendedUnmet']:,}"
    )
    return artifact


if __name__ == "__main__":
    train()
