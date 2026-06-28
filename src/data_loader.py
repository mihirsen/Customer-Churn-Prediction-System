"""
data_loader.py
----------------
Loads the customer churn dataset from the project's data folder.
"""

from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"


def get_data_file():
    """
    Find the dataset CSV inside the data folder.
    Prefers customer_data.csv; otherwise uses the first CSV found.
    """
    preferred = DATA_DIR / "customer_data.csv"

    if preferred.exists():
        return preferred

    csv_files = sorted(DATA_DIR.glob("*.csv"))
    if csv_files:
        return csv_files[0]

    return preferred


class DataLoader:
    """
    Class responsible for loading the dataset.
    """

    def __init__(self, file_path=None):
        if file_path is None:
            self.file_path = get_data_file()
        else:
            path = Path(file_path)
            self.file_path = path if path.is_absolute() else PROJECT_ROOT / path

    def load_data(self):
        """
        Reads CSV file and returns DataFrame.
        """
        try:
            if not self.file_path.exists():
                print("Dataset not found.")
                print(f"Expected a CSV file in: {DATA_DIR}")
                return None

            df = pd.read_csv(self.file_path)

            print("=" * 50)
            print("DATASET LOADED SUCCESSFULLY")
            print("=" * 50)
            print(f"Data folder : {DATA_DIR}")
            print(f"File        : {self.file_path.name}")
            print(f"Full path   : {self.file_path}")
            print(f"Rows        : {df.shape[0]}")
            print(f"Columns     : {df.shape[1]}")

            return df

        except FileNotFoundError:
            print("Dataset not found.")
            print(f"Put your CSV file in: {DATA_DIR}")
            return None

        except Exception as e:
            print("Error:", e)
            return None


if __name__ == "__main__":
    loader = DataLoader()
    data = loader.load_data()

    if data is not None:
        print("\nFirst Five Rows\n")
        print(data.head())
