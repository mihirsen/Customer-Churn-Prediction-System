"""
feature_engineering.py
----------------------
Encode features and split into X and y for modeling.
"""

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder


def feature_engineering(df, verbose=True):
    """
    Encode categorical variables and return feature matrix and target vector.
    """
    if verbose:
        print("\n" + "=" * 50)
        print("FEATURE ENGINEERING")
        print("=" * 50)

    df = df.copy()

    y = df["Churn"].map({"Yes": 1, "No": 0})
    X = df.drop(columns=["Churn"])

    categorical_cols = X.select_dtypes(include="object").columns.tolist()
    numeric_cols = X.select_dtypes(exclude="object").columns.tolist()

    if verbose:
        print(f"Categorical features: {len(categorical_cols)}")
        print(f"Numeric features    : {len(numeric_cols)}")

    if categorical_cols:
        preprocessor = ColumnTransformer(
            transformers=[
                ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical_cols),
                ("num", "passthrough", numeric_cols),
            ]
        )
        X_encoded = preprocessor.fit_transform(X)
        feature_names = (
            preprocessor.named_transformers_["cat"].get_feature_names_out(categorical_cols).tolist()
            + numeric_cols
        )
    else:
        preprocessor = None
        X_encoded = X.values
        feature_names = numeric_cols

    if verbose:
        print(f"Final feature count: {X_encoded.shape[1]}")
        print("Feature engineering completed!")

    return X_encoded, y, feature_names, preprocessor
