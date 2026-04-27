import pandas as pd

class DataValidation:
    def __init__(self, df, schema):
        self.df = df
        self.schema = schema

    def validate(self):
        expected_columns = self.schema["columns"].keys()

        # Check columns
        for col in expected_columns:
            if col not in self.df.columns:
                raise ValueError(f"Missing column: {col}")

        # Check nulls in target
        target = self.schema["target_column"]
        if self.df[target].isnull().sum() > 0:
            raise ValueError("Target column contains null values")

        return True