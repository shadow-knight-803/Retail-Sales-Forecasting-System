from src.components.data_ingestion import DataIngestion
from src.utils.helpers import load_config

def test_data_loading():
    config = load_config()
    ingestion = DataIngestion(config)

    train, test = ingestion.load_data()

    assert train is not None
    assert test is not None
    assert train.shape[0] > 0
    assert test.shape[0] > 0
    assert "Date" in train.columns