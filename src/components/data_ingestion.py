import pandas as pd

class DataIngestion:
    def __init__(self, config):
        self.train_path = config["data"]["train_path"]
        self.test_path = config["data"]["test_path"]

    def load_data(self):
        train_df = pd.read_csv(self.train_path)
        test_df = pd.read_csv(self.test_path)

        train_df["Date"] = pd.to_datetime(train_df["Date"])
        test_df["Date"] = pd.to_datetime(test_df["Date"])

        return train_df, test_df