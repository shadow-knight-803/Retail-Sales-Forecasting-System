import pandas as pd
from src.components.model_trainer import ModelTrainer
from src.utils.helpers import load_config

def test_model_trainer_runs():
    config = load_config()

    df = pd.DataFrame({
        "Store": [1]*20,
        "Date": pd.date_range("2020-01-01", periods=20),
        "Sales": range(20),
        "Promo": [0,1]*10,
        "day_of_week": [1]*20,
        "month": [1]*20,
        "year": [2020]*20,
        "week_of_year": [1]*20,
        "is_weekend": [0]*20,
        "lag_1": [0]*20,
        "lag_7": [0]*20,
        "lag_14": [0]*20,
        "lag_30": [0]*20,
        "rolling_mean_7": [0]*20,
        "rolling_std_7": [0]*20,
        "promo_lag_7": [0]*20,
        "promo_rolling_7": [0]*20,
        "store_avg_sales": [10]*20
    })

    trainer = ModelTrainer(df, config)

    rmse_xgb, rmse_hybrid, _ = trainer.train()

    assert rmse_xgb >= 0
    assert rmse_hybrid >= 0