from flask import Flask, request, render_template, jsonify
import pandas as pd

from src.pipelines.prediction_pipeline import PredictionPipeline

app = Flask(__name__)


# Load training data once (for feature generation)
train_df = pd.read_csv("data/train.csv")
train_df["Date"] = pd.to_datetime(train_df["Date"])


def build_prediction_payload(form):
    Store = int(form["Store"])
    Promo = int(form["Promo"])
    Date = pd.to_datetime(form["Date"])

    store_df = train_df[train_df["Store"] == Store].sort_values("Date")

    last_row = store_df.iloc[-1]
    lag_1 = last_row["Sales"]
    lag_7 = store_df["Sales"].iloc[-7] if len(store_df) >= 7 else lag_1
    lag_14 = store_df["Sales"].iloc[-14] if len(store_df) >= 14 else lag_1
    lag_30 = store_df["Sales"].iloc[-30] if len(store_df) >= 30 else lag_1

    rolling_mean_7 = store_df["Sales"].tail(7).mean()
    rolling_std_7 = store_df["Sales"].tail(7).std()

    promo_lag_7 = store_df["Promo"].iloc[-7] if len(store_df) >= 7 else 0
    promo_rolling_7 = store_df["Promo"].tail(7).sum()
    store_avg_sales = store_df["Sales"].mean()

    day_of_week = Date.dayofweek
    month = Date.month
    year = Date.year
    week_of_year = Date.isocalendar().week
    is_weekend = 1 if day_of_week in [5, 6] else 0

    data = {
        "Store": Store,
        "Promo": Promo,
        "day_of_week": day_of_week,
        "month": month,
        "year": year,
        "week_of_year": week_of_year,
        "is_weekend": is_weekend,
        "lag_1": lag_1,
        "lag_7": lag_7,
        "lag_14": lag_14,
        "lag_30": lag_30,
        "rolling_mean_7": rolling_mean_7,
        "rolling_std_7": rolling_std_7,
        "promo_lag_7": promo_lag_7,
        "promo_rolling_7": promo_rolling_7,
        "store_avg_sales": store_avg_sales,
    }

    return pd.DataFrame([data])


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict_api", methods=["POST"])
def predict_api():
    try:
        df = build_prediction_payload(request.form)
        pipeline = PredictionPipeline()
        prediction = pipeline.predict(df)

        return jsonify(status="success", prediction=float(prediction[0]))
    except Exception as e:
        return jsonify(status="error", message=str(e)), 400


@app.route("/predict_form", methods=["POST"])
def predict_form():
    try:
        df = build_prediction_payload(request.form)
        pipeline = PredictionPipeline()
        prediction = pipeline.predict(df)

        return render_template("index.html", prediction=f"Predicted Sales: {prediction[0]:.2f}")
    except Exception as e:
        return render_template("index.html", prediction=f"Error: {str(e)}")


if __name__ == "__main__":
    app.run(debug=True)
