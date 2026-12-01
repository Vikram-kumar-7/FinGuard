"""Train a Random Forest fraud detection model on creditcard.csv."""

import argparse
import json
import sys
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

# Project root: parent of backend/
BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_DATA_PATH = BASE_DIR / "data" / "creditcard.csv"
MODEL_PATH = BASE_DIR / "models" / "fraud_model.pkl"
METRICS_PATH = BASE_DIR / "models" / "model_metrics.json"

# Exact 30 feature columns in expected order
FEATURE_COLUMNS = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]
TARGET_COLUMN = "Class"


def train_and_evaluate(data_path: Path) -> None:
    """Load dataset, train Random Forest, evaluate on test split, and save artifacts."""
    if not data_path.exists():
        print(f"Error: Dataset file not found at: {data_path}")
        print(
            "Download 'Credit Card Fraud Detection' (creditcard.csv) from Kaggle "
            f"and place it at: {DEFAULT_DATA_PATH}"
        )
        sys.exit(1)

    print(f"Loading dataset from {data_path}...")
    df = pd.read_csv(data_path)

    required_columns = FEATURE_COLUMNS + [TARGET_COLUMN]
    missing_columns = [col for col in required_columns if col not in df.columns]
    if missing_columns:
        print(f"Error: Dataset is missing required columns: {missing_columns}")
        sys.exit(1)

    # Convert to NumPy arrays so model prediction does not emit DataFrame feature-name warnings
    X = df[FEATURE_COLUMNS].to_numpy(dtype=float)
    y = df[TARGET_COLUMN].to_numpy(dtype=int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print(
        f"Training Random Forest Classifier on {len(X_train):,} rows "
        f"(testing on {len(X_test):,} rows)..."
    )
    model = RandomForestClassifier(
        n_estimators=100,
        n_jobs=-1,
        random_state=42,
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    classes = list(model.classes_)
    fraud_index = classes.index(1)
    y_proba = model.predict_proba(X_test)[:, fraud_index]

    tn, fp, fn, tp = confusion_matrix(y_test, y_pred, labels=[0, 1]).ravel()

    metrics = {
        "model_name": "Random Forest Classifier",
        "dataset_rows": int(len(df)),
        "training_rows": int(len(X_train)),
        "testing_rows": int(len(X_test)),
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "fraud_precision": float(precision_score(y_test, y_pred, pos_label=1, zero_division=0)),
        "fraud_recall": float(recall_score(y_test, y_pred, pos_label=1, zero_division=0)),
        "fraud_f1_score": float(f1_score(y_test, y_pred, pos_label=1, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, y_proba)),
        "confusion_matrix": {
            "true_negative": int(tn),
            "false_positive": int(fp),
            "false_negative": int(fn),
            "true_positive": int(tp),
        },
    }

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH, compress=3)

    with METRICS_PATH.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print(f"Saved model to: {MODEL_PATH}")
    print(f"Saved metrics to: {METRICS_PATH}")
    print("\nEvaluation Metrics:")
    print(json.dumps(metrics, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="Train FinGuard AI Random Forest model.")
    parser.add_argument(
        "--data",
        type=Path,
        default=DEFAULT_DATA_PATH,
        help="Optional path to creditcard.csv (defaults to data/creditcard.csv).",
    )
    args = parser.parse_args()
    train_and_evaluate(args.data)


if __name__ == "__main__":
    main()
