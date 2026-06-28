"""
preprocessing.py
----------------
Clean and prepare the raw customer churn dataset.
"""

import pandas as pd


def preprocess_data(df, verbose=True, return_customer_ids=False):
    """
    Remove duplicates, fix data types, and impute missing values.
    """
    if verbose:
        print("\n" + "=" * 50)
        print("DATA PREPROCESSING")
        print("=" * 50)

    df = df.copy()
    customer_ids = None

    if "customerID" in df.columns:
        customer_ids = df["customerID"].copy()
        df = df.drop(columns=["customerID"])

    before = df.shape[0]
    df = df.drop_duplicates()
    removed = before - df.shape[0]

    if customer_ids is not None:
        customer_ids = customer_ids.loc[df.index]

    if verbose and removed:
        print(f"Removed {removed} duplicate row(s)")

    df = df.replace(" ", pd.NA)

    if "TotalCharges" in df.columns:
        df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

    missing_before = df.isnull().sum().sum()
    if verbose and missing_before:
        print(f"Missing values before imputation: {missing_before}")

    for col in df.columns:
        if col == "Churn":
            continue

        if pd.api.types.is_numeric_dtype(df[col]):
            df[col] = df[col].fillna(df[col].median())
        else:
            df[col] = df[col].fillna(df[col].mode()[0])

    if verbose:
        print(f"Missing values after imputation: {df.isnull().sum().sum()}")
        print("Preprocessing completed!")

    if return_customer_ids:
        return df, customer_ids.reset_index(drop=True)

    return df
