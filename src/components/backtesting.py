class Backtesting:

    def rolling_split(self, df, date_col="Date", n_splits=3):

        df = df.sort_values(date_col)
        unique_dates = sorted(df[date_col].unique())

        split_size = len(unique_dates) // n_splits
        splits = []

        for i in range(1, n_splits):
            split_date = unique_dates[i * split_size]

            train = df[df[date_col] < split_date]
            test = df[df[date_col] >= split_date]

            splits.append((train, test))

        return splits