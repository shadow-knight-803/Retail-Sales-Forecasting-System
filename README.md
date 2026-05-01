# 🛍️ Retail Demand Forecasting System

An end-to-end machine learning system for predicting retail store sales using time-series forecasting and advanced feature engineering. The project includes a complete ML pipeline, REST API, and an interactive web interface for real-time predictions.

---
## 🔗 Live Demo & API Documentation

Explore and test the deployed FastAPI Swagger UI:

👉 Live API Docs:
https://retail-sales-forecasting-system.onrender.com

---

## 🚀 Features

- 📊 Time-series forecasting using historical sales data
- ⚙️ Advanced feature engineering:
  - Lag features (1, 7, 14, 30 days)
  - Rolling statistics (mean & std)
  - Promo-based features
- 🤖 Machine Learning Models:
  - XGBoost (baseline)
  - Prophet + XGBoost Hybrid (advanced)
- 🧱 Modular, config-driven pipeline architecture
- 🌐 Flask REST API for real-time predictions
- 🖥️ Interactive HTML UI
- 🧪 Unit testing with pytest
- 📝 Structured logging & custom exception handling

---

## 📁 Project Structure

```
Retail-Demand-Forecasting/
│
├── artifacts/
│   ├── models/                  # Saved XGBoost (.json) and Prophet (.pkl) models
│   └── logs/                    # Training run logs
│
├── data/
│   ├── train.csv
│   └── test.csv
│
├── config/
│   ├── config.yaml              # Hyperparameters, paths, app config
│   └── schema.yaml              # Column contracts and allowed values
│
├── notebooks/
│   └── Retail_sales_forecasting.ipynb
│
├── src/
│   ├── __init__.py
│   ├── components/
│   │   ├── __init__.py
│   │   ├── data_ingestion.py
│   │   ├── data_validation.py
│   │   ├── data_transformation.py
│   │   ├── feature_engineering.py
│   │   ├── model_trainer.py
│   │   ├── model_evaluation.py
│   │   └── backtesting.py
│   ├── pipelines/
│   │   ├── __init__.py
│   │   ├── training_pipeline.py
│   │   └── prediction_pipeline.py
│   └── utils/
│       ├── __init__.py
│       ├── logger.py
│       ├── exception.py
│       ├── helpers.py
│       └── constants.py
│
├── templates/
│   └── index.html               # Interactive prediction UI
│
├── tests/
│   ├── __init__.py
│   ├── test_data_ingestion.py
│   ├── test_feature_engineering.py
│   └── test_model_trainer.py
│
├── app.py                       # Flask application entry point
├── setup.py
├── requirements.txt
└── README.md
```

---

## 🧠 Problem Statement

Retail businesses need accurate demand forecasting to optimize inventory, staffing, and promotions. This project predicts daily store-level sales using historical data, engineered time-series features, and a hybrid forecasting model that combines global trend modeling (Prophet) with store-level residual correction (XGBoost).

---

## ⚙️ Tech Stack

| Category | Tools |
|---|---|
| Language | Python 3.10+ |
| Data Processing | Pandas, NumPy |
| ML / Forecasting | XGBoost, Prophet, Scikit-learn |
| API | Flask, Gunicorn |
| Config | YAML |
| Testing | Pytest |
| Deployment | Render / Railway / AWS |

---

## 🔄 Pipeline Workflow

```
Data Ingestion → Data Validation → Data Transformation
      → Feature Engineering → Model Training
            → Model Evaluation → Prediction Pipeline
```

1. **Data Ingestion** — loads `train.csv` and `test.csv`
2. **Data Validation** — checks column contracts against `schema.yaml`
3. **Data Transformation** — filters closed stores, merges train + test into a unified timeline
4. **Feature Engineering** — lag features, rolling stats, promo signals, store averages
5. **Model Training** — trains Baseline XGBoost, Prophet (aggregate), and Residual XGBoost
6. **Model Evaluation** — computes RMSE and MAE on a held-out validation split
7. **Prediction Pipeline** — loads saved models and serves hybrid predictions

---

## 🧪 How to Run Locally

### 1. Clone the repository

```bash
git clone <your_repo_url>
cd Retail-Demand-Forecasting
```

### 2. Create a virtual environment

```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS / Linux
python -m venv venv
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
pip install -e .
```

### 4. Run the training pipeline

```bash
python -m src.pipelines.training_pipeline
```

### 5. Start the application

```bash
python app.py
```

### 6. Open in browser

```
http://127.0.0.1:5000/
```

---

## 🌐 API Endpoints

| Method | Route | Description |
|--------|-------|-------------|
| GET | `/` | Health check / UI |
| POST | `/train` | Trigger full training pipeline |
| POST | `/predict` | Run hybrid model inference |

### POST `/predict` — Request Body

```json
{
  "Store": 1,
  "Promo": 1,
  "day_of_week": 2,
  "month": 5,
  "year": 2015,
  "week_of_year": 20,
  "is_weekend": 0,
  "lag_1": 5000,
  "lag_7": 4800,
  "lag_14": 4700,
  "lag_30": 4500,
  "rolling_mean_7": 4900,
  "rolling_std_7": 200,
  "promo_lag_7": 1,
  "promo_rolling_7": 3,
  "store_avg_sales": 5200
}
```

### Response

```json
{
  "status": "success",
  "predictions": [
    { "Date": "2015-05-01", "Store": 1, "predicted_sales": 5134.72 }
  ]
}
```

---

## 📊 Model Performance

| Model | RMSE |
|---|---|
| XGBoost Baseline | ~1000–3000 |
| Prophet + XGBoost Hybrid | Lower (residual correction) |

> Performance varies by store and season. The hybrid model consistently outperforms the baseline by capturing global seasonality via Prophet and correcting store-level deviations via XGBoost.

---

## 🧪 Running Tests

```bash
pytest tests/ -v
```

Tests cover data ingestion, feature engineering, and model training across the full pipeline.

---

## 🚀 Deployment on Render

1. Push this repo to GitHub
2. Create a new **Web Service** on [Render](https://render.com)
3. Configure the service:

| Setting | Value |
|---|---|
| Build Command | `pip install -r requirements.txt` |
| Start Command | `gunicorn app:app --bind 0.0.0.0:$PORT --timeout 120` |
| Environment | Python 3.11 |

4. On first deploy, the app automatically trains models before serving requests

> **Note:** Prophet requires `pystan` which compiles C++ during install — Render's first build may take 5–8 minutes.

---

## 💡 Future Improvements

- [ ] Persist trained models to cloud storage (S3 / R2) to avoid retraining on each deploy
- [ ] Accept raw `Store + Date + Promo` in the predict endpoint and compute features server-side
- [ ] Hyperparameter tuning with Optuna
- [ ] LSTM / Temporal Fusion Transformer for deep learning baseline
- [ ] Real-time data ingestion pipeline
- [ ] Streamlit or React dashboard for visualization

---

## 👨‍💻 Author

**Aditya Kumar Arya**

---

## ⭐ Support

If you found this project useful, give it a star on GitHub! It helps others discover the project and motivates continued development.