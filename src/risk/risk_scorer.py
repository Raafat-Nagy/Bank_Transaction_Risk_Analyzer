import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler


class RiskScorer:
    Z_FEATURE_WEIGHTS = {
        "max_amount": 0.12,
        "avg_amount": 0.12,
        "total_amount": 0.12,
        "transaction_count": 0.12,
        "daily_velocity": 0.22,
        "velocity_spike": 0.30,
    }

    FEATURES = list(Z_FEATURE_WEIGHTS.keys())

    def __init__(self, df: pd.DataFrame):
        self.df: pd.DataFrame = df.copy()

    def compute_z_scores(self) -> pd.DataFrame:
        """
        Compute Z-scores per customer for all features.
        """
        for col in self.FEATURES:
            mean = self.df.groupby("nameOrig")[col].transform("mean")
            std = self.df.groupby("nameOrig")[col].transform("std")

            self.df[f"z_{col}"] = (self.df[col] - mean) / std
            self.df[f"z_{col}"] = (
                self.df[f"z_{col}"].replace([np.inf, -np.inf], 0).fillna(0)
            )

        return self.df

    def compute_risk_score(self) -> pd.DataFrame:
        """
        Compute weighted absolute Z-scores as a single risk score.
        """
        z_cols = [f"z_{f}" for f in self.FEATURES]
        weights = pd.Series(self.Z_FEATURE_WEIGHTS, index=z_cols)
        self.df["risk_score"] = (self.df[z_cols].abs() @ weights).fillna(0)

        return self.df

    def normalize_risk_score(self) -> pd.DataFrame:
        """
        Normalize risk_score to range [0, 1] safely.
        """

        scaler = MinMaxScaler()
        self.df["risk_score_norm"] = scaler.fit_transform(self.df[["risk_score"]])

        return self.df

    def assign_risk_band(self) -> pd.DataFrame:
        def classify_risk(score: float) -> str:
            if score < 0.25:
                return "LOW"
            elif score < 0.50:
                return "MEDIUM"
            elif score < 0.75:
                return "HIGH"
            else:
                return "CRITICAL"

        self.df["risk_band"] = self.df["risk_score_norm"].apply(classify_risk)

        return self.df

    def run(self) -> pd.DataFrame:
        self.compute_z_scores()
        self.compute_risk_score()
        self.normalize_risk_score()
        self.assign_risk_band()
        return self.df.copy()
