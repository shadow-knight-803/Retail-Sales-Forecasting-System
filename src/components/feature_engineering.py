import pandas as pd
import numpy as np

class FeatureEngineering:
    def __init__(self, train_df, test_df, config):
        self.train_df = train_df
        self.test_df = test_df
        self.config = config

    def transform(self):
        test_df = self.test_df.copy()
        train_df = self.train_df.copy()

        test_df["Sales"] = np.nan

        full_df = pd.concat([train_df, test_df])
        full_df = full_df.sort_values(["Store", "Date"])

        # Time features
        full_df["day_of_week"] = full_df["Date"].dt.dayofweek
        full_df["month"] = full_df["Date"].dt.month
        full_df["year"] = full_df["Date"].dt.year
        full_df["week_of_year"] = full_df["Date"].dt.isocalendar().week.astype(int)
        full_df["is_weekend"] = full_df["day_of_week"].isin([5,6]).astype(int)

        # Lag features
        for lag in self.config["feature_engineering"]["lags"]:
            full_df[f"lag_{lag}"] = full_df.groupby("Store")["Sales"].shift(lag)

        # Rolling
        window = self.config["feature_engineering"]["rolling_window"]

        full_df["rolling_mean_7"] = (
            full_df.groupby("Store")["Sales"].shift(1).rolling(window).mean()
        )

        full_df["rolling_std_7"] = (
            full_df.groupby("Store")["Sales"].shift(1).rolling(window).std()
        )

        # Promo features
        full_df["promo_lag_7"] = full_df.groupby("Store")["Promo"].shift(7)

        full_df["promo_rolling_7"] = (
            full_df.groupby("Store")["Promo"]
            .rolling(window).sum().reset_index(0, drop=True)
        )

        # Store avg
        store_avg = train_df.groupby("Store")["Sales"].mean()
        full_df["store_avg_sales"] = full_df["Store"].map(store_avg)

        full_df = full_df.fillna(0)

        train_fe = full_df[full_df["Sales"].notnull()]
        test_fe = full_df[full_df["Sales"].isnull()]

        return train_fe, test_fe