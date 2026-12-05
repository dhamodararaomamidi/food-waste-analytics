# PlateWise

Campus canteen analytics that learns how much food is actually ordered, then recommends how many plates to cook tomorrow.

The history is a reproducible synthetic canteen (10 Apr 2026 – 4 Dec 2026) so the project runs without a private dataset. Replace `backend/data/food_history.csv` and run `python train.py` again to use real records with the same columns.

## What it shows

- Consumption: plates prepared, served, and ordered
- Wastage: waste percent and waste cost by item and category
- Next-day demand from a Random Forest regressor
- A preparation quantity per item (forecast plus half of that item's typical error)
- Held-out cost comparison: historical cooking versus the recommendation

## Run

From `backend`, with Anaconda Python or any Python 3.11+:

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python train.py
.\.venv\Scripts\python -m uvicorn main:app --port 8000
```

From `frontend`:

```powershell
npm install
npm run dev
```

Open http://127.0.0.1:5173. The dev server proxies `/api` to port 8000.

## Model

Target is `orders` (plates people wanted), not plates served. Served quantity is capped by what the kitchen cooked, so it understates demand on stockout days.

Features: day of week, month, weekend, exam period, holiday, meal footfall, yesterday's demand, demand seven days ago, a 7-day average, and the item and meal.

The last 28 days are held out. Recommendation for an item is `ceil(prediction + 0.5 * item MAE)`.
