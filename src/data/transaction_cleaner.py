import pandas as pd


class TransactionCleaner:
    """
    Handles cleaning and basic preprocessing of transaction DataFrame.
    """

    def __init__(self, df: pd.DataFrame):
        self.df: pd.DataFrame = df.copy()

    def clean(self) -> pd.DataFrame:
        """
        Clean the DataFrame by:
        - Casting data types
        - Dropping rows with missing critical columns
        - Remove negative amounts
        - Remove duplicate rows
        """
        self.df["step"] = self.df["step"].astype(int)
        self.df["amount"] = self.df["amount"].astype(float)
        self.df["type"] = self.df["type"].astype(str)

        subset_cols = ["step", "type", "amount", "nameOrig", "nameDest"]
        self.df.dropna(subset=subset_cols, inplace=True)

        self.df = self.df[self.df["amount"] > 0]

        self.df.drop_duplicates(inplace=True)

        return self.df

    def get_cleaned_data(self) -> pd.DataFrame:
        return self.df
