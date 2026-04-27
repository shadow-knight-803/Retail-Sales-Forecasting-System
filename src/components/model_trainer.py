import numpy as np
from xgboost import XGBRegressor
from prophet import Prophet
from sklearn.metrics import mean_squared_error
from src.utils.constants import FEATURES, TARGET

class ModelTrainer:
    def __init__(self, df, config):
        self.df = df
        self.config = config

    def train(self):

        split_date = self.config["split"]["cutoff_date"]

        train_data = self.df[self.df["Date"] < split_date]
        val_data = self.df[self.df["Date"] >= split_date]

        X_train = train_data[FEATURES]
        y_train = train_data[TARGET]

        X_val = val_data[FEATURES]
        y_val = val_data[TARGET]

        # -------- BASELINE --------
        xgb = XGBRegressor(**self.config["model"]["xgboost"])
        xgb.fit(X_train, y_train)

        y_pred = xgb.predict(X_val)
        rmse_xgb = np.sqrt(mean_squared_error(y_val, y_pred))

        # -------- PROPHET (AGGREGATED) --------
        agg_df = train_data.groupby("Date")["Sales"].sum().reset_index()

        prophet_train = agg_df.rename(columns={"Date": "ds", "Sales": "y"})

        prophet = Prophet(
            yearly_seasonality=True,
            weekly_seasonality=True
        )
        prophet.fit(prophet_train)

        future = self.df[["Date"]].drop_duplicates().rename(columns={"Date": "ds"})
        forecast = prophet.predict(future)

        self.df = self.df.merge(
            forecast[["ds", "yhat"]],
            left_on="Date",
            right_on="ds",
            how="left"
        )

        # FIX scale
        self.df["prophet_pred"] = self.df["yhat"] / self.df.groupby("Date")["Store"].transform("count")

        self.df["prophet_pred"] = self.df["prophet_pred"].fillna(method="ffill")

        # -------- RESIDUAL --------
        self.df["residual"] = self.df["Sales"] - self.df["prophet_pred"]

        train_data = self.df[self.df["Date"] < split_date]
        val_data = self.df[self.df["Date"] >= split_date]

        X_train_res = train_data[FEATURES]
        y_train_res = train_data["residual"]

        X_val_res = val_data[FEATURES]

        xgb_res = XGBRegressor(n_estimators=200)
        xgb_res.fit(X_train_res, y_train_res)

        final_pred = val_data["prophet_pred"] + xgb_res.predict(X_val_res)

        rmse_hybrid = np.sqrt(mean_squared_error(y_val, final_pred))

        return rmse_xgb, rmse_hybrid, xgb