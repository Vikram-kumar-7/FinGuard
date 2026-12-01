"""Download and validate the credit card fraud dataset.

Run from the FinGuard-AI folder (venv active):
    pip install kagglehub
    python download_data.py
"""
import shutil
import sys
from pathlib import Path

import kagglehub
import pandas as pd

DATASET = "arockiaselciaa/creditcardcsv"
TARGET = Path(__file__).resolve().parent / "data" / "creditcard.csv"
FEATURES = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]

folder = Path(kagglehub.dataset_download(DATASET))
csvs = sorted(folder.rglob("*.csv"))
print("CSV files found:", [c.name for c in csvs])
if not csvs:
    sys.exit("No CSV found in the downloaded dataset.")

# pick the largest CSV (the full dataset is about 144 MB)
source = max(csvs, key=lambda p: p.stat().st_size)
df = pd.read_csv(source)

missing = [c for c in FEATURES + ["Class"] if c not in df.columns]
if missing:
    sys.exit(f"Wrong dataset, missing columns: {missing}")

rows, frauds = len(df), int(df["Class"].sum())
print(f"Rows: {rows:,} | Fraud: {frauds} | Fraud rate: {frauds / rows:.4%}")
if rows != 284807 or frauds != 492:
    print("WARNING: differs from the original Kaggle dataset (284,807 rows, 492 frauds).")
    print("Metrics will not be comparable to published results. Mention this in your README.")

TARGET.parent.mkdir(parents=True, exist_ok=True)
shutil.copy(source, TARGET)
print("Saved to:", TARGET)
