"""
FastAPI backend for Customer Churn Prediction dashboard.
Uses Scikit-learn saved models and project data pipeline.
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from src.data_loader import DATA_DIR, PROJECT_ROOT, get_data_file
from src.eda import run_eda
from src.feature_engineering import feature_engineering
from src.preprocessing import preprocess_data

APP_DIR = Path(__file__).resolve().parent
FRONTEND_DIR = APP_DIR.parent / "frontend"
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
EDA_DIR = OUTPUTS_DIR / "eda"
EVAL_DIR = OUTPUTS_DIR / "evaluation"

app = FastAPI(
    title="Customer Churn Prediction API",
    description="Backend API powered by Scikit-learn, XGBoost, and Pandas",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

_cache: dict = {}


def _ensure_eda_outputs():
    if not EDA_DIR.exists() or not any(EDA_DIR.glob("*.png")):
        EDA_DIR.mkdir(parents=True, exist_ok=True)
        run_eda(_load_dataset(), output_dir=str(EDA_DIR))


def _load_dataset() -> pd.DataFrame:
    if "raw_df" not in _cache:
        path = get_data_file()
        if not path.exists():
            raise HTTPException(status_code=404, detail=f"No CSV found in {DATA_DIR}")
        _cache["raw_df"] = pd.read_csv(path)
    return _cache["raw_df"]


def _load_clean_dataset():
    if "clean_df" not in _cache:
        _cache["clean_df"], _cache["customer_ids"] = preprocess_data(
            _load_dataset(),
            verbose=False,
            return_customer_ids=True,
        )
    return _cache["clean_df"], _cache["customer_ids"]


def _load_model_metrics() -> pd.DataFrame:
    metrics_path = EVAL_DIR / "model_comparison.csv"
    if metrics_path.exists():
        return pd.read_csv(metrics_path)
    return pd.DataFrame()


def _load_models():
    rf_path = MODELS_DIR / "random_forest.pkl"
    xgb_path = MODELS_DIR / "xgboost.pkl"

    if not rf_path.exists() or not xgb_path.exists():
        raise HTTPException(
            status_code=404,
            detail="Trained models not found. Run run_pipeline.bat or main.py first.",
        )

    if "rf_model" not in _cache:
        _cache["rf_model"] = joblib.load(rf_path)
        _cache["xgb_model"] = joblib.load(xgb_path)

    return _cache["rf_model"], _cache["xgb_model"]


def _get_feature_matrix():
    if "X" not in _cache:
        clean, _ = _load_clean_dataset()
        X, y, _, _ = feature_engineering(clean, verbose=False)
        _cache["X"] = X
        _cache["y"] = y
    return _cache["X"], _cache["y"]


@app.get("/api/health")
def health():
    data_exists = get_data_file().exists()
    models_exist = (MODELS_DIR / "random_forest.pkl").exists()
    metrics_exist = (EVAL_DIR / "model_comparison.csv").exists()
    eda_exists = EDA_DIR.exists() and any(EDA_DIR.glob("*.png"))

    return {
        "status": "ok",
        "message": "Backend is running",
        "data_loaded": data_exists,
        "models_ready": models_exist,
        "metrics_ready": metrics_exist,
        "eda_ready": eda_exists,
        "data_file": get_data_file().name if data_exists else None,
    }


@app.get("/api/overview")
def overview():
    df = _load_dataset()
    clean, _ = _load_clean_dataset()
    churn_counts = df["Churn"].value_counts()
    churn_rate = round(churn_counts.get("Yes", 0) / len(df) * 100, 1)

    metrics = _load_model_metrics()
    best_model = None
    best_f1 = None
    if not metrics.empty and "F1 Score" in metrics.columns:
        idx = metrics["F1 Score"].idxmax()
        best_model = metrics.loc[idx, "Model"]
        best_f1 = round(float(metrics.loc[idx, "F1 Score"]) * 100, 1)

    return {
        "total_customers": int(len(df)),
        "clean_customers": int(len(clean)),
        "total_features": int(df.shape[1] - 1),
        "churn_count": int(churn_counts.get("Yes", 0)),
        "no_churn_count": int(churn_counts.get("No", 0)),
        "churn_rate_pct": churn_rate,
        "duplicates_removed": int(len(df) - len(clean)),
        "data_file": get_data_file().name,
        "best_model": best_model,
        "best_f1_pct": best_f1,
        "tech_stack": ["Python", "Scikit-learn", "XGBoost", "Matplotlib", "Pandas"],
    }


@app.get("/api/churn-distribution")
def churn_distribution():
    df = _load_dataset()
    counts = df["Churn"].value_counts()
    order = ["No", "Yes"]
    labels = [label for label in order if label in counts.index]
    if not labels:
        labels = counts.index.tolist()

    return {
        "labels": labels,
        "values": [int(counts[label]) for label in labels],
    }


@app.get("/api/contract-churn")
def contract_churn():
    df = _load_dataset()
    if "Contract" not in df.columns:
        return {"labels": [], "churn_rates": []}

    rates = (
        df.groupby("Contract")["Churn"]
        .apply(lambda s: round((s == "Yes").mean() * 100, 1))
        .sort_values(ascending=False)
    )
    return {
        "labels": rates.index.tolist(),
        "churn_rates": [float(v) for v in rates.values.tolist()],
    }


@app.get("/api/tenure-stats")
def tenure_stats():
    df = _load_dataset()
    churned = df[df["Churn"] == "Yes"]["tenure"].describe().round(1)
    stayed = df[df["Churn"] == "No"]["tenure"].describe().round(1)
    stat_keys = ["min", "25%", "50%", "75%", "max"]

    return {
        "labels": ["Min", "25%", "Median", "75%", "Max"],
        "churned": [float(churned[k]) for k in stat_keys],
        "stayed": [float(stayed[k]) for k in stat_keys],
    }


@app.get("/api/customers")
def customers(
    page: int = Query(1, ge=1),
    page_size: int = Query(15, ge=5, le=100),
    churn_filter: str = Query("all", pattern="^(all|Yes|No)$"),
    search: str = Query("", max_length=100),
):
    df = _load_dataset().copy()

    if churn_filter != "all":
        df = df[df["Churn"] == churn_filter]

    if search.strip():
        term = search.strip().lower()
        mask = df.astype(str).apply(
            lambda col: col.str.lower().str.contains(term, na=False)
        ).any(axis=1)
        df = df[mask]

    total = len(df)
    start = (page - 1) * page_size
    end = start + page_size
    page_df = df.iloc[start:end]

    columns = page_df.columns.tolist()
    rows = page_df.fillna("").astype(str).to_dict(orient="records")

    return {
        "columns": columns,
        "rows": rows,
        "page": page,
        "page_size": page_size,
        "total_rows": total,
        "total_pages": max(1, (total + page_size - 1) // page_size),
    }


@app.get("/api/model-metrics")
def model_metrics():
    metrics = _load_model_metrics()
    if metrics.empty:
        raise HTTPException(
            status_code=404,
            detail="Model metrics not found. Run run_pipeline.bat first.",
        )

    records = []
    for _, row in metrics.iterrows():
        records.append(
            {
                "model": row["Model"],
                "accuracy": round(float(row["Accuracy"]) * 100, 2),
                "precision": round(float(row["Precision"]) * 100, 2),
                "recall": round(float(row["Recall"]) * 100, 2),
                "f1": round(float(row["F1 Score"]) * 100, 2),
                "roc_auc": round(float(row["ROC AUC"]) * 100, 2),
            }
        )
    return {"models": records}


@app.get("/api/eda-images")
def eda_images():
    _ensure_eda_outputs()

    images = []
    for path in sorted(EDA_DIR.glob("*.png")):
        images.append(
            {
                "name": path.stem.replace("_", " ").title(),
                "url": f"/api/eda/{path.name}",
            }
        )
    return {"images": images}


@app.get("/api/evaluation-images")
def evaluation_images():
    images = []
    if EVAL_DIR.exists():
        for path in sorted(EVAL_DIR.glob("*.png")):
            images.append(
                {
                    "name": path.stem.replace("_", " ").title(),
                    "url": f"/api/evaluation/{path.name}",
                }
            )
    return {"images": images}


@app.get("/api/eda/{filename}")
def get_eda_image(filename: str):
    path = EDA_DIR / filename
    if not path.exists() or path.suffix.lower() != ".png":
        raise HTTPException(status_code=404, detail="Image not found")
    return FileResponse(path)


@app.get("/api/evaluation/{filename}")
def get_eval_image(filename: str):
    path = EVAL_DIR / filename
    if not path.exists() or path.suffix.lower() != ".png":
        raise HTTPException(status_code=404, detail="Image not found")
    return FileResponse(path)


@app.get("/api/predict")
def predict_sample(limit: int = Query(8, ge=1, le=50)):
    rf, xgb = _load_models()
    clean, customer_ids = _load_clean_dataset()
    X, y = _get_feature_matrix()

    rng = np.random.default_rng(42)
    sample_idx = rng.choice(len(y), size=min(limit, len(y)), replace=False).tolist()
    sample_idx.sort()

    rf_pred = rf.predict(X[sample_idx])
    xgb_pred = xgb.predict(X[sample_idx])
    rf_proba = rf.predict_proba(X[sample_idx])[:, 1]
    xgb_proba = xgb.predict_proba(X[sample_idx])[:, 1]

    results = []
    for i, idx in enumerate(sample_idx):
        row = clean.iloc[idx]
        results.append(
            {
                "customer_id": str(customer_ids.iloc[idx]),
                "gender": str(row.get("gender", "")),
                "actual_churn": "Yes" if int(y.iloc[idx]) == 1 else "No",
                "rf_prediction": "Yes" if rf_pred[i] == 1 else "No",
                "rf_probability": round(float(rf_proba[i]) * 100, 1),
                "rf_correct": bool(rf_pred[i] == y.iloc[idx]),
                "xgb_prediction": "Yes" if xgb_pred[i] == 1 else "No",
                "xgb_probability": round(float(xgb_proba[i]) * 100, 1),
                "xgb_correct": bool(xgb_pred[i] == y.iloc[idx]),
                "tenure": int(row["tenure"]),
                "monthly_charges": round(float(row["MonthlyCharges"]), 2),
                "contract": str(row["Contract"]),
            }
        )

    return {"predictions": results, "sample_size": len(results)}


if FRONTEND_DIR.exists():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")
