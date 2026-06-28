"""
main.py
-------
End-to-end Customer Churn Prediction pipeline.
"""

from sklearn.model_selection import train_test_split

from src.data_loader import DataLoader
from src.eda import run_eda
from src.evaluation import evaluate_models
from src.feature_engineering import feature_engineering
from src.model_training import train_models
from src.preprocessing import preprocess_data


def main():
    loader = DataLoader()
    df = loader.load_data()

    if df is None:
        return

    run_eda(df)

    df_clean = preprocess_data(df)
    X, y, feature_names, _ = feature_engineering(df_clean)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    print(f"\nTrain size: {X_train.shape[0]} | Test size: {X_test.shape[0]}")

    models = train_models(X_train, y_train)
    evaluate_models(models, X_test, y_test)

    print("\n" + "=" * 50)
    print("PIPELINE COMPLETED SUCCESSFULLY")
    print("=" * 50)


if __name__ == "__main__":
    main()
