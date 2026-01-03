import pandas as pd


class TransactionFlagger:
    def __init__(self, df: pd.DataFrame):
        self.df: pd.DataFrame = df.copy()

    def flag_high_risk(self) -> pd.DataFrame:
        self.df["high_risk_flag"] = self.df["risk_band"].isin(["HIGH", "CRITICAL"])
        return self.df

    def flag_large_amount(self, threshold: float = 100000) -> pd.DataFrame:
        self.df["large_amount_flag"] = self.df["amount"] >= threshold
        return self.df

    def flag_velocity_spike(self, threshold: float = 2.0) -> pd.DataFrame:
        self.df["velocity_spike_flag"] = self.df["velocity_spike"] >= threshold
        return self.df

    def compute_is_suspicious(self) -> pd.DataFrame:
        flag_cols = [col for col in self.df.columns if col.endswith("_flag")]
        self.df["is_suspicious"] = self.df["type"].isin(
            ["CASH-OUT", "TRANSFER"]
        ) & self.df[flag_cols].any(axis=1)
        return self.df

    def run_all_flags(self) -> pd.DataFrame:
        self.flag_high_risk()
        self.flag_large_amount()
        self.flag_velocity_spike()
        self.compute_is_suspicious()
        return self.df.copy()

    def get_flagged_transactions(self) -> pd.DataFrame:
        if "is_suspicious" not in self.df.columns:
            self.run_all_flags()
        return self.df[self.df["is_suspicious"]].copy()
