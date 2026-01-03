import os
import pandas as pd


class ReportGenerator:

    def __init__(self, df: pd.DataFrame, output_dir: str = "reports"):
        self.df = df.copy()
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)
        self._cache = {}

    def _file_path(self, file_name: str) -> str:
        return os.path.join(self.output_dir, file_name)

    def flagged_transactions(self) -> pd.DataFrame:
        if "flagged" not in self._cache:
            flag_cols = [c for c in self.df.columns if c.endswith("_flag")]
            self._cache["flagged"] = (
                self.df[self.df[flag_cols].any(axis=1)].copy()
                if flag_cols
                else pd.DataFrame()
            )
        return self._cache["flagged"]

    def customer_risk_summary(self) -> pd.DataFrame:
        if "summary" not in self._cache:
            summary = (
                self.df.groupby("risk_band")
                .agg(
                    count=("risk_band", "count"),
                    avg_amount=("amount", "mean"),
                    max_amount=("amount", "max"),
                    min_amount=("amount", "min"),
                )
                .reset_index()
            )
            summary["percentage"] = (
                summary["count"] / summary["count"].sum() * 100
            ).round(2)
            self._cache["summary"] = summary
        return self._cache["summary"]

    def top_risky_customers(self, top_n: int = 10) -> pd.DataFrame:
        key = f"top_{top_n}"
        if key not in self._cache:
            top = (
                self.df.groupby("nameOrig")
                .agg(total_transactions=("amount", "count"))
                .sort_values("total_transactions", ascending=False)
                .head(top_n)
                .reset_index()
            )
            self._cache[key] = top
        return self._cache[key]

    def export_flagged_transactions(
        self, file_name="flagged_transactions.csv"
    ) -> pd.DataFrame:
        flagged = self.flagged_transactions()
        flagged = flagged[(flagged["type"].isin(["CASH-OUT", "TRANSFER"])) & (flagged["is_suspicious"])]
        display_cols = ["step", "type", "amount", "nameOrig", "is_suspicious"]
        flagged_to_export = flagged[display_cols]
        flagged_to_export.to_csv(self._file_path(file_name), index=False)
        return flagged_to_export

    def export_customer_risk_summary(
        self, file_name="customer_risk_summary.csv"
    ) -> pd.DataFrame:
        summary = self.customer_risk_summary()
        summary.to_csv(self._file_path(file_name), index=False)
        return summary

    def export_text_report(self, file_name="report.txt", top_n=10) -> str:
        lines = [
            "Bank Transaction Risk & Anomaly Analyzer Report\n",
            "=" * 60 + "\n\n",
            f"Total Transactions: {len(self.df)}\n",
            f"Flagged Transactions: {len(self.flagged_transactions())}\n\n",
            "Customer Risk Summary:\n",
            self.customer_risk_summary().to_string(index=False) + "\n\n",
            f"Top {top_n} Customers by Transaction Count:\n",
            self.top_risky_customers(top_n).to_string(index=False) + "\n\n",
            "Findings:\n",
            f"- Top {top_n} customers have the highest transaction counts.\n",
            "- Flagged transactions indicate potential suspicious activities.\n",
        ]
        with open(self._file_path(file_name), "w") as f:
            f.writelines(lines)
        return "".join(lines)

    def run_all_reports(
        self,
        flagged_file="flagged_transactions.csv",
        summary_file="customer_risk_summary.csv",
        txt_file="report.txt",
        top_n=10,
    ) -> str:
        self.export_flagged_transactions(flagged_file)
        self.export_customer_risk_summary(summary_file)
        return self.export_text_report(txt_file, top_n)
