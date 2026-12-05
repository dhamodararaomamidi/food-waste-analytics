from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

from config import OUTPUT_DIR
from service import Service

app = FastAPI(title="PlateWise Food Waste API", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

svc = Service.load()
CHARTS = {
    "actual_vs_predicted.png",
    "feature_importance.png",
    "residuals.png",
}


def _call(fn, **kwargs):
    try:
        return fn(**kwargs)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/health")
def health():
    return {"status": "ok", "lastDate": svc.history["date"].max().strftime("%Y-%m-%d")}


@app.get("/api/overview")
def overview(days: int = 30, meal: str = "All"):
    return _call(svc.overview, days=days, meal=meal)


@app.get("/api/consumption")
def consumption(days: int = 30, meal: str = "All"):
    return _call(svc.consumption, days=days, meal=meal)


@app.get("/api/wastage")
def wastage(days: int = 30, meal: str = "All"):
    return _call(svc.wastage, days=days, meal=meal)


@app.get("/api/predict")
def predict(meal: str = "All", visitors: int | None = None):
    return _call(svc.predict, meal=meal, visitors=visitors)


@app.get("/api/model")
def model():
    return svc.model_report()


@app.get("/api/charts/{name}")
def chart(name: str):
    if name not in CHARTS:
        raise HTTPException(status_code=404, detail="Chart not found")
    path = OUTPUT_DIR / name
    if not path.exists():
        raise HTTPException(status_code=404, detail="Chart has not been generated")
    return FileResponse(path, media_type="image/png")
