from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "food_history.csv"
MODEL_PATH = ROOT / "models" / "demand_model.joblib"
OUTPUT_DIR = ROOT / "outputs"

# Extra plates on top of the forecast, as a fraction of that item's typical error.
BUFFER_OF_MAE = 0.5

MEAL_RATIO = {"Breakfast": 0.62, "Lunch": 1.0, "Snacks": 0.48}
MEALS = ("Breakfast", "Lunch", "Snacks")

HISTORY_START = "2026-04-10"
HISTORY_END = "2026-12-04"
HOLDOUT_DAYS = 28
RANDOM_SEED = 42
