"""FinGuard AI FastAPI backend v2.0.0."""

import json
import os
import sqlite3
from contextlib import asynccontextmanager, closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

# Project paths relative to this file (BASE_DIR = parent of backend/)
BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "fraud_model.pkl"
METRICS_PATH = BASE_DIR / "models" / "model_metrics.json"
DATA_PATH = Path(os.getenv("FINGUARD_DATA_PATH", str(BASE_DIR / "data" / "creditcard.csv")))
DB_PATH = BASE_DIR / "data" / "finguard.db"

FEATURE_COLUMNS = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]
TARGET_COLUMN = "Class"

# Runtime caches
ml_model: Any = None
dataset_cache: pd.DataFrame | None = None


def init_db() -> None:
    """Create the SQLite data directory and transactions table if they do not exist."""
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(DB_PATH)) as conn:
        with closing(conn.cursor()) as cur:
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS transactions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    method TEXT NOT NULL,
                    status TEXT NOT NULL,
                    risk_score REAL NOT NULL,
                    reasons TEXT NOT NULL,
                    is_alert INTEGER NOT NULL,
                    amount REAL,
                    hour INTEGER,
                    transactions_last_hour INTEGER,
                    actual_class INTEGER,
                    predicted_class INTEGER,
                    fraud_probability_percent REAL,
                    dataset_row INTEGER
                )
                """
            )
        conn.commit()


def row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
    """Convert a SQLite row into a JSON-serializable transaction dictionary."""
    try:
        reasons = json.loads(row["reasons"]) if row["reasons"] else []
    except json.JSONDecodeError:
        reasons = [row["reasons"]]

    return {
        "id": row["id"],
        "timestamp": row["timestamp"],
        "method": row["method"],
        "status": row["status"],
        "risk_score": row["risk_score"],
        "reasons": reasons,
        "is_alert": bool(row["is_alert"]),
        "amount": row["amount"],
        "hour": row["hour"],
        "transactions_last_hour": row["transactions_last_hour"],
        "actual_class": row["actual_class"],
        "predicted_class": row["predicted_class"],
        "fraud_probability_percent": row["fraud_probability_percent"],
        "dataset_row": row["dataset_row"],
    }


def save_transaction(
    *,
    method: str,
    status: str,
    risk_score: float,
    reasons: list[str],
    is_alert: bool,
    amount: float | None = None,
    hour: int | None = None,
    transactions_last_hour: int | None = None,
    actual_class: int | None = None,
    predicted_class: int | None = None,
    fraud_probability_percent: float | None = None,
    dataset_row: int | None = None,
) -> dict[str, Any]:
    """Insert a transaction analysis record into SQLite and return the saved row."""
    timestamp = datetime.now(timezone.utc).isoformat()
    reasons_json = json.dumps(reasons)
    alert_flag = 1 if is_alert else 0

    with closing(sqlite3.connect(DB_PATH)) as conn:
        conn.row_factory = sqlite3.Row
        with closing(conn.cursor()) as cur:
            cur.execute(
                """
                INSERT INTO transactions (
                    timestamp, method, status, risk_score, reasons, is_alert,
                    amount, hour, transactions_last_hour, actual_class,
                    predicted_class, fraud_probability_percent, dataset_row
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    timestamp,
                    method,
                    status,
                    float(risk_score),
                    reasons_json,
                    alert_flag,
                    amount,
                    hour,
                    transactions_last_hour,
                    actual_class,
                    predicted_class,
                    fraud_probability_percent,
                    dataset_row,
                ),
            )
            new_id = cur.lastrowid
            conn.commit()

            cur.execute("SELECT * FROM transactions WHERE id = ?", (new_id,))
            saved = cur.fetchone()
            return row_to_dict(saved)


def load_model_safely() -> None:
    """Attempt to load the trained Random Forest model without crashing startup."""
    global ml_model
    if not MODEL_PATH.exists():
        ml_model = None
        return
    try:
        ml_model = joblib.load(MODEL_PATH)
    except Exception as exc:
        print(f"Warning: Failed to load ML model from {MODEL_PATH}: {exc}")
        ml_model = None


def get_dataset() -> pd.DataFrame:
    """Lazily load and cache creditcard.csv on first dataset request."""
    global dataset_cache
    if dataset_cache is not None:
        return dataset_cache

    if not DATA_PATH.exists():
        raise HTTPException(
            status_code=503,
            detail=f"Dataset not found at {DATA_PATH}. Place creditcard.csv in data/creditcard.csv.",
        )

    df = pd.read_csv(DATA_PATH)
    required_columns = FEATURE_COLUMNS + [TARGET_COLUMN]
    missing = [col for col in required_columns if col not in df.columns]
    if missing:
        raise HTTPException(
            status_code=500,
            detail=f"Dataset missing required columns: {missing}",
        )

    dataset_cache = df
    return dataset_cache


def require_model() -> Any:
    """Return loaded model or raise HTTP 503 if unavailable."""
    if ml_model is None:
        raise HTTPException(
            status_code=503,
            detail="ML model not loaded. Run: python backend/train_model.py",
        )
    return ml_model


def predict_from_features(model: Any, features: list[float]) -> tuple[int, str, float]:
    """Run Random Forest prediction and return (class, label, fraud_probability_percent)."""
    x = np.array([features], dtype=float)
    predicted = int(model.predict(x)[0])
    classes = list(model.classes_)
    fraud_idx = classes.index(1)
    fraud_prob = float(model.predict_proba(x)[0][fraud_idx])
    fraud_probability_percent = round(fraud_prob * 100, 2)
    predicted_label = "Fraud" if predicted == 1 else "Genuine"
    return predicted, predicted_label, fraud_probability_percent


def pick_dataset_sample(sample_type: Literal["random", "fraud"]) -> tuple[int, int, str, list[float]]:
    """Select one random row (or random fraud row) from the cached dataset."""
    df = get_dataset()
    pool = df[df[TARGET_COLUMN] == 1] if sample_type == "fraud" else df
    if pool.empty:
        raise HTTPException(status_code=404, detail="No matching rows found in dataset.")

    sampled = pool.sample(n=1)
    row_index = int(sampled.index[0])
    row_series = sampled.iloc[0]
    actual_class = int(row_series[TARGET_COLUMN])
    actual_label = "Fraud" if actual_class == 1 else "Genuine"
    features = [float(row_series[col]) for col in FEATURE_COLUMNS]
    return row_index, actual_class, actual_label, features


@asynccontextmanager
async def lifespan(_: FastAPI):
    """Initialize SQLite and load ML model on application startup."""
    init_db()
    load_model_safely()
    yield


app = FastAPI(title="FinGuard AI", version="2.0.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class AnalyzeRequest(BaseModel):
    amount: float = Field(..., ge=0)
    hour: int = Field(..., ge=0, le=23)
    transactions_last_hour: int = Field(..., ge=0)


class MLPredictionRequest(BaseModel):
    features: list[float] = Field(..., min_length=30, max_length=30)


@app.get("/")
def health_check() -> dict[str, Any]:
    """Return backend health and model/metrics availability."""
    return {
        "message": "Welcome to FinGuard AI",
        "status": "Backend is running successfully",
        "ml_model_loaded": ml_model is not None,
        "metrics_available": METRICS_PATH.exists(),
    }


@app.get("/stats")
def get_stats() -> dict[str, int]:
    """Return persistent transaction and alert counts from SQLite."""
    with closing(sqlite3.connect(DB_PATH)) as conn:
        with closing(conn.cursor()) as cur:
            cur.execute(
                """
                SELECT
                    COUNT(*),
                    COALESCE(SUM(CASE WHEN is_alert = 1 THEN 1 ELSE 0 END), 0)
                FROM transactions
                """
            )
            total, alerts = cur.fetchone()
    return {
        "transactions_analyzed": int(total or 0),
        "fraud_alerts": int(alerts or 0),
    }


@app.post("/analyze")
def analyze_transaction(payload: AnalyzeRequest) -> dict[str, Any]:
    """Evaluate a transaction using rule-based screening and save to SQLite."""
    score = 0
    reasons: list[str] = []

    if payload.amount >= 50000:
        score += 40
        reasons.append("High transaction amount")
    if payload.hour < 5 or payload.hour >= 23:
        score += 25
        reasons.append("Unusual transaction hour")
    if payload.transactions_last_hour >= 10:
        score += 40
        reasons.append("High transaction frequency")

    risk_score = min(score, 100)
    if not reasons:
        reasons = ["No major risk indicators detected"]

    suspicious = risk_score >= 40
    status = "Suspicious" if suspicious else "Normal"
    method = "Rule-based screening"

    saved_row = save_transaction(
        method=method,
        status=status,
        risk_score=risk_score,
        reasons=reasons,
        is_alert=suspicious,
        amount=payload.amount,
        hour=payload.hour,
        transactions_last_hour=payload.transactions_last_hour,
    )

    return {
        "status": status,
        "risk_score": risk_score,
        "method": method,
        "reasons": reasons,
        "transaction": saved_row,
    }


@app.post("/predict-ml")
def predict_ml(payload: MLPredictionRequest) -> dict[str, Any]:
    """Run Random Forest fraud prediction on 30 raw features and save to SQLite."""
    model = require_model()
    predicted, predicted_label, fraud_probability_percent = predict_from_features(
        model, payload.features
    )
    is_fraud = predicted == 1
    status = "High Risk" if is_fraud else "Low Risk"
    reasons = [
        "ML model classified this transaction as fraud"
        if is_fraud
        else "ML model classified this transaction as genuine"
    ]

    saved_row = save_transaction(
        method="Trained Random Forest ML model",
        status=status,
        risk_score=fraud_probability_percent,
        reasons=reasons,
        is_alert=is_fraud,
        amount=float(payload.features[29]),
        predicted_class=predicted,
        fraud_probability_percent=fraud_probability_percent,
    )

    return {
        "predicted_class": predicted,
        "predicted_label": predicted_label,
        "fraud_probability_percent": fraud_probability_percent,
        "status": status,
        "transaction": saved_row,
    }


@app.get("/dataset/sample")
def get_dataset_sample(
    sample_type: Literal["random", "fraud"] = Query("random"),
) -> dict[str, Any]:
    """Return one random (or random fraud) row from creditcard.csv."""
    row_index, actual_class, actual_label, features = pick_dataset_sample(sample_type)
    return {
        "dataset_row": row_index,
        "actual_class": actual_class,
        "actual_label": actual_label,
        "features": features,
    }


@app.post("/dataset/evaluate-sample")
def evaluate_dataset_sample(
    sample_type: Literal["random", "fraud"] = Query("random"),
) -> dict[str, Any]:
    """Sample a dataset row, predict with Random Forest, and save evaluation to SQLite."""
    model = require_model()
    row_index, actual_class, actual_label, features = pick_dataset_sample(sample_type)
    predicted, predicted_label, fraud_probability_percent = predict_from_features(
        model, features
    )

    correct = predicted == actual_class
    result = "Correct prediction" if correct else "Incorrect prediction"
    is_fraud = predicted == 1
    status = "High Risk" if is_fraud else "Low Risk"
    reasons = [
        "ML model classified this transaction as fraud"
        if is_fraud
        else "ML model classified this transaction as genuine"
    ]

    saved_row = save_transaction(
        method="Trained Random Forest ML model",
        status=status,
        risk_score=fraud_probability_percent,
        reasons=reasons,
        is_alert=is_fraud,
        amount=float(features[29]),
        actual_class=actual_class,
        predicted_class=predicted,
        fraud_probability_percent=fraud_probability_percent,
        dataset_row=row_index,
    )

    return {
        "dataset_row": row_index,
        "actual_class": actual_class,
        "actual_label": actual_label,
        "predicted_class": predicted,
        "predicted_label": predicted_label,
        "correct": correct,
        "result": result,
        "fraud_probability_percent": fraud_probability_percent,
        "status": status,
        "transaction": saved_row,
    }


@app.get("/history")
def get_history(limit: int = Query(100, ge=1, le=1000)) -> dict[str, Any]:
    """Return total stored transaction count and newest-first transactions."""
    with closing(sqlite3.connect(DB_PATH)) as conn:
        conn.row_factory = sqlite3.Row
        with closing(conn.cursor()) as cur:
            cur.execute("SELECT COUNT(*) FROM transactions")
            total = int(cur.fetchone()[0])

            cur.execute(
                "SELECT * FROM transactions ORDER BY id DESC LIMIT ?",
                (limit,),
            )
            rows = cur.fetchall()

    return {
        "count": total,
        "transactions": [row_to_dict(r) for r in rows],
    }


@app.delete("/history")
def clear_history() -> dict[str, Any]:
    """Delete all stored transaction records from SQLite."""
    with closing(sqlite3.connect(DB_PATH)) as conn:
        with closing(conn.cursor()) as cur:
            cur.execute("DELETE FROM transactions")
            deleted = cur.rowcount if cur.rowcount is not None and cur.rowcount >= 0 else 0
        conn.commit()

    return {
        "message": "Transaction history cleared",
        "deleted": int(deleted),
    }


@app.get("/model-metrics")
def get_model_metrics() -> dict[str, Any]:
    """Return saved model evaluation metrics from models/model_metrics.json."""
    if not METRICS_PATH.exists():
        raise HTTPException(
            status_code=404,
            detail="Metrics file not found. Run: python backend/train_model.py",
        )
    with METRICS_PATH.open("r", encoding="utf-8") as f:
        return json.load(f)
