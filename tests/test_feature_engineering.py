import pandas as pd
from src.components.feature_engineering import FeatureEngineering
from src.utils.helpers import load_config

def test_feature_engineering():
    config = load_config()

    df = pd.DataFrame({
        "Store": [1]*10,
        "Date": pd.date_range("2020-01-01", periods=10),
        "Sales": range(10),
        "Promo": [0,1]*5,
        "Open": [1]*10
    })

    fe = FeatureEngineering(df, df.copy(), config)
    train_fe, test_fe = fe.transform()

    # Check features created
    assert "lag_1" in train_fe.columns
    assert "rolling_mean_7" in train_fe.columns

    # Check no nulls
    assert train_fe.isnull().sum().sum() == 0