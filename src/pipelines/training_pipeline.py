from src.components.data_ingestion import DataIngestion
from src.components.data_transformation import DataTransformation
from src.components.feature_engineering import FeatureEngineering
from src.components.model_trainer import ModelTrainer
from src.utils.helpers import load_config, save_object
from src.utils.logger import logging
from src.utils.exception import CustomException
import sys


def run_training():
    try:
        logging.info("Starting training pipeline")

        config = load_config()

        ingestion = DataIngestion(config)
        train_df, test_df = ingestion.load_data()
        logging.info("Data loaded")

        transform = DataTransformation(train_df)
        train_df = transform.transform()
        logging.info("Data transformation completed")

        fe = FeatureEngineering(train_df, test_df, config)
        train_fe, _ = fe.transform()
        logging.info("Feature engineering completed")

        trainer = ModelTrainer(train_fe, config)
        rmse_xgb, rmse_hybrid, model = trainer.train()

        logging.info(f"Baseline RMSE: {rmse_xgb}")
        logging.info(f"Hybrid RMSE: {rmse_hybrid}")

        save_object("artifacts/models/xgb_model.pkl", model)
        logging.info("Model saved successfully")

    except Exception as e:
        logging.error("Error occurred in training pipeline")
        raise CustomException(e, sys)


if __name__ == "__main__":
    run_training()