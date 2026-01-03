import pandas as pd


class DataManager:
    """
    Handles loading and validating banking transaction datasets.
    """

    REQUIRED_COLUMNS = {"step", "type", "amount", "nameOrig", "nameDest"}

    def __init__(self):
        self.df: pd.DataFrame | None = None

    def load_dataset(self, file_path: str, nrows: int | None = None) -> None:
        """
        Load a CSV dataset into the DataManager.
        """
        try:
            self.df = pd.read_csv(file_path, nrows=nrows)
        except Exception as e:
            raise RuntimeError(f"Failed to load file: {e}")

    def validate_data(self) -> None:
        """
        Validate that the loaded dataset exists and contains required columns.
        """
        if self.df is None:
            raise ValueError("No dataset loaded")

        if self.df.empty:
            raise ValueError("Dataset is empty")

        missing_cols = self.REQUIRED_COLUMNS - set(self.df.columns)
        if missing_cols:
            raise ValueError(f"Missing required columns: {missing_cols}")

    def get_dataframe(self) -> pd.DataFrame:
        """Return the loaded DataFrame."""
        if self.df is None:
            raise ValueError("No dataset loaded")
        return self.df.copy()

    def load_and_validate_data(
        self, file_path: str, nrows: int | None = None
    ) -> pd.DataFrame:
        """
        Load a dataset from CSV and validate it in one step.
        """
        self.load_dataset(file_path, nrows)
        self.validate_data()
        return self.get_dataframe()
