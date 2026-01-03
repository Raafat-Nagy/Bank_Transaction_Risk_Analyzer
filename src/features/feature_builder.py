import pandas as pd


class FeatureBuilder:

    def __init__(self, df: pd.DataFrame):
        self.df: pd.DataFrame = df.copy()

    def build_customer_stats(self) -> pd.DataFrame:
        """
        Add customer-level statistical features for transaction amounts.
        """
        amount_grp = self.df.groupby("nameOrig")["amount"]

        self.df["max_amount"] = amount_grp.transform("max")
        self.df["avg_amount"] = amount_grp.transform("mean")
        self.df["total_amount"] = amount_grp.transform("sum")
        self.df["transaction_count"] = amount_grp.transform("count")

        return self.df

    def build_daily_velocity(self) -> pd.DataFrame:
        """
        Build temporal velocity-based behavioral features.
        """
        self.df["day"] = (self.df["step"] // 24) + 1

        # Daily transaction count per customer
        self.df["daily_transactions_count"] = self.df.groupby(["nameOrig", "day"])[
            "amount"
        ].transform("count")

        # Average daily transaction count per customer
        self.df["daily_velocity"] = self.df.groupby("nameOrig")[
            "daily_transactions_count"
        ].transform("mean")

        self.df["velocity_spike"] = self.df["daily_transactions_count"] / self.df[
            "daily_velocity"
        ].replace(0, 1)

        return self.df

    def build_all_features(self) -> pd.DataFrame:
        """
        Build all features using a structured feature engineering pipeline.
        """
        self.build_customer_stats()
        self.build_daily_velocity()
        return self.df.copy()

    def get_features(self) -> pd.DataFrame:
        return self.df.copy()
