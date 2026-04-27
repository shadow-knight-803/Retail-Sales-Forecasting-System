class DataTransformation:
    def __init__(self, df):
        self.df = df

    def transform(self):
        df = self.df.copy()
        df = df[df["Open"] == 1]
        return df