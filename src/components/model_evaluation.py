from sklearn.metrics import mean_squared_error, mean_absolute_error

class ModelEvaluation:

    def evaluate(self, y_true, y_pred):
        rmse = mean_squared_error(y_true, y_pred, squared=False)
        mae = mean_absolute_error(y_true, y_pred)

        return {
            "RMSE": rmse,
            "MAE": mae
        }