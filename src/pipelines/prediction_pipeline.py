import pandas as pd
import sys

from src.utils.helpers import load_object, load_config
from src.utils.constants import FEATURES
from src.utils.logger import logging
from src.utils.exception import CustomException


class PredictionPipeline:

    def __init__(self):
        try:
            config = load_config()
            model_path = config["artifacts"]["model_dir"] + "xgb_model.pkl"

            self.model = load_object(model_path)
            logging.info("Model loaded successfully")

        except Exception as e:
            raise CustomException(e, sys)

    def preprocess(self, df: pd.DataFrame):
        try:
            df = df.copy()

            # Ensure all required features exist
            missing = [col for col in FEATURES if col not in df.columns]
            if missing:
                raise ValueError(f"Missing features: {missing}")

            df = df[FEATURES]

            # Convert types
            df = df.apply(pd.to_numeric, errors="coerce")

            # Fill missing
            df = df.fillna(0)

            logging.info("Preprocessing completed")

            return df

        except Exception as e:
            logging.error("Error in preprocessing")
            raise CustomException(e, sys)

    def predict(self, df: pd.DataFrame):
        try:
            df = self.preprocess(df)

            preds = self.model.predict(df)

            logging.info("Prediction successful")

            return preds

        except Exception as e:
            logging.error("Error during prediction")
            raise CustomException(e, sys)