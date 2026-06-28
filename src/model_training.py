"""
model_training.py
-----------------
Train Random Forest and XGBoost classifiers for churn prediction.
"""

import os

import joblib
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier


def train_models(X_train, y_train, model_dir="models"):
    """
    Train Random Forest and XGBoost models and save them to disk.
    """
    os.makedirs(model_dir, exist_ok=True)

    print("\n" + "=" * 50)
    print("MODEL TRAINING")
    print("=" * 50)

    models = {
        "random_forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=10,
            random_state=42,
            class_weight="balanced",
            n_jobs=-1,
        ),
        "xgboost": XGBClassifier(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.1,
            random_state=42,
            eval_metric="logloss",
        ),
    }

    trained = {}

    for name, model in models.items():
        print(f"\nTraining {name.replace('_', ' ').title()}...")
        model.fit(X_train, y_train)

        path = os.path.join(model_dir, f"{name}.pkl")
        joblib.dump(model, path)
        print(f"Saved model to {path}")

        trained[name] = model

    return trained
