# FinGuard AI

ML-powered financial transaction fraud detection dashboard combining rule-based risk screening, a Random Forest classifier, and persistent SQLite transaction history.

> Educational project; not connected to any bank; not a production fraud system.

---

## Features

- **Rule-Based Transaction Screening:** Evaluates amount, transaction hour, and recent hourly frequency against explicit risk rules (`POST /analyze`).
- **Random Forest ML Detection:** Evaluates anonymized transaction rows from the Credit Card Fraud Detection dataset (`POST /dataset/evaluate-sample` and `POST /predict-ml`).
- **SQLite Persistent History:** Stores every rule-based and ML analysis in `data/finguard.db` (`GET /history`, `DELETE /history`, and `GET /stats`), surviving page refreshes and backend restarts.
- **Model Analytics Dashboard:** Displays accuracy, fraud precision, fraud recall, F1-score, ROC-AUC, and the test-set confusion matrix from `models/model_metrics.json`.
- **Dark / Light Theme:** Instant theme switching saved in browser `localStorage` (`finguard-theme`) with a responsive desktop and mobile layout.

---

## Tech Stack

- **Frontend:** HTML5, CSS3, Vanilla JavaScript (`index.html`)
- **Backend:** Python, FastAPI `2.0.0`, Uvicorn, Pydantic
- **Machine Learning:** scikit-learn (`RandomForestClassifier`), NumPy, pandas, joblib
- **Database:** SQLite (`sqlite3` standard library)
- **Dataset Helper:** `kagglehub`

---

## Model Evaluation Results

Metrics loaded from [`models/model_metrics.json`](models/model_metrics.json) for `Random Forest Classifier` (`80/20` stratified split on `284,807` records: `227,845` training rows, `56,962` test rows):

| Metric | Value |
|---|---|
| Accuracy | 99.96% (`0.999596`) |
| Fraud Precision | 94.12% (`0.941176`) |
| Fraud Recall (detection rate) | 81.63% (`0.816327`) |
| Fraud F1-Score | 87.43% (`0.874317`) |
| ROC-AUC | 96.30% (`0.963027`) |

**Test Set Confusion Matrix (`56,962` rows):**

| Actual \ Predicted | Genuine (`0`) | Fraud (`1`) |
|---|---|---|
| **Genuine (`0`)** | 56,859 (True Negative) | 5 (False Positive) |
| **Fraud (`1`)** | 18 (False Negative) | 80 (True Positive) |

> **Important Note on Class Imbalance & Uncertainty:** The test set contains only **98 fraud cases** (`80` caught, `18` missed), so fraud recall has wide uncertainty. Accuracy (`99.96%`) is misleading on this imbalanced dataset—a trivial classifier that always predicts "genuine" already achieves `99.83%` accuracy (`284,315 / 284,807`) while catching `0%` of fraud.

---

## Known Limitations

- **Hand-picked rule thresholds:** The rule engine thresholds (`amount >= 50000`, `hour < 5` or `>= 23`, `transactions_last_hour >= 10`) are manually chosen educational rules, not learned from data.
- **Historical dataset rows only for ML:** The dataset's `V1`–`V28` columns are anonymized PCA-transformed features, so users cannot enter real-world card transactions into the ML model.
- **No authentication:** Endpoints and history deletion have no login or access control.
- **Local only:** Configured for local development (`http://127.0.0.1:8000` with wildcard CORS `*`).
- **Single split evaluation:** Trained and evaluated on one stratified `80/20` split (`random_state=42`) without cross-validation or decision-threshold tuning.

---

## Setup and Run

### 1. Create a virtual environment and install dependencies

```powershell
cd FinGuard-AI
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install kagglehub
```

### 2. Download and validate the dataset

The project uses the Kaggle **Credit Card Fraud Detection** dataset (originally published by ULB / Worldline). Run `download_data.py` to download it into `data/creditcard.csv` and validate that it contains the expected **284,807 rows** and **492 frauds**:

```powershell
python download_data.py
```

*(If Kaggle authentication is required, create an API token in Kaggle Settings → API, or manually download `mlg-ulb/creditcardfraud` and extract `creditcard.csv` into `data/creditcard.csv`.)*

### 3. Train the Random Forest model

```powershell
python backend/train_model.py
```

This generates `models/fraud_model.pkl` and updates `models/model_metrics.json`.

### 4. Start the FastAPI backend

```powershell
cd backend
uvicorn main:app --reload
```

- API server: `http://127.0.0.1:8000`
- Interactive Swagger docs: `http://127.0.0.1:8000/docs`

### 5. Open the frontend

Open `index.html` using **VS Code Live Server**.

> **Tip for Live Server users:** Because SQLite writes to `data/finguard.db` on each analysis, Live Server may reload the page if it watches `.db` files. Either add `liveServer.settings.ignoreFiles` in VS Code for `*.db`, `*.pkl`, `*.csv`, and `.venv`, or serve the frontend from the `FinGuard-AI` directory with:
> ```powershell
> python -m http.server 5500
> ```
> Then open `http://127.0.0.1:5500/index.html`.

---

## API Endpoints

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/` | Backend health check and model/metrics load status |
| `GET` | `/stats` | Total analyzed transactions and alert count from SQLite |
| `POST` | `/analyze` | Rule-based risk screening (`amount`, `hour`, `transactions_last_hour`) |
| `POST` | `/predict-ml` | Random Forest prediction on a 30-feature numeric array |
| `GET` | `/dataset/sample` | Fetch one random dataset row (`?sample_type=random\|fraud`) |
| `POST` | `/dataset/evaluate-sample` | Evaluate one dataset row with the ML model and save to SQLite (`?sample_type=random\|fraud`) |
| `GET` | `/history` | Retrieve newest-first stored analyses (`?limit=100`, range `1`–`1000`) |
| `DELETE` | `/history` | Clear all saved transaction records from SQLite |
| `GET` | `/model-metrics` | Return evaluation metrics from `models/model_metrics.json` |

> **Demo tip:** Because genuine rows make up `99.83%` of the dataset, random sampling usually picks a genuine transaction. To demonstrate a fraud case in Swagger (`/docs`), call `POST /dataset/evaluate-sample?sample_type=fraud` (or `GET /dataset/sample?sample_type=fraud`).

---

## Screenshots

![Dashboard](docs/dashboard-dark.png)

![Light theme](docs/dashboard-light.png)

![Analytics](docs/analytics.png)

---

## Project Structure

```text
FinGuard-AI/
├── .gitignore
├── README.md
├── requirements.txt
├── download_data.py
├── index.html
├── backend/
│   ├── main.py
│   └── train_model.py
├── data/
│   ├── .gitkeep
│   ├── creditcard.csv      (ignored by git; downloaded locally)
│   └── finguard.db         (ignored by git; auto-created by backend)
└── models/
    ├── .gitkeep
    ├── fraud_model.pkl     (ignored by git; generated by train_model.py)
    └── model_metrics.json  (tracked for reproducible metrics)
```

---

## Credits

- **Dataset:** Credit Card Fraud Detection dataset collected and researched by the **Machine Learning Group — Université Libre de Bruxelles (ULB)** and **Worldline**, hosted on Kaggle.
