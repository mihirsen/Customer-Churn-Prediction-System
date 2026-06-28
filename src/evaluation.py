"""
evaluation.py
---------------
Evaluate trained churn prediction models.
"""

import os

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def evaluate_models(models, X_test, y_test, output_dir="outputs/evaluation"):
    """
    Evaluate models and save comparison metrics and ROC curves.
    """
    os.makedirs(output_dir, exist_ok=True)

    print("\n" + "=" * 50)
    print("MODEL EVALUATION")
    print("=" * 50)

    results = []

    for name, model in models.items():
        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:, 1]

        metrics = {
            "Model": name.replace("_", " ").title(),
            "Accuracy": accuracy_score(y_test, y_pred),
            "Precision": precision_score(y_test, y_pred),
            "Recall": recall_score(y_test, y_pred),
            "F1 Score": f1_score(y_test, y_pred),
            "ROC AUC": roc_auc_score(y_test, y_proba),
        }
        results.append(metrics)

        print(f"\n--- {metrics['Model']} ---")
        print(f"Accuracy  : {metrics['Accuracy']:.4f}")
        print(f"Precision : {metrics['Precision']:.4f}")
        print(f"Recall    : {metrics['Recall']:.4f}")
        print(f"F1 Score  : {metrics['F1 Score']:.4f}")
        print(f"ROC AUC   : {metrics['ROC AUC']:.4f}")
        print("\nClassification Report:")
        print(classification_report(y_test, y_pred, target_names=["No Churn", "Churn"]))
        print("Confusion Matrix:")
        print(confusion_matrix(y_test, y_pred))

    results_df = pd.DataFrame(results)
    results_path = os.path.join(output_dir, "model_comparison.csv")
    results_df.to_csv(results_path, index=False)
    print(f"\nMetrics saved to '{results_path}'")

    _plot_roc_curves(models, X_test, y_test, output_dir)

    best = results_df.loc[results_df["F1 Score"].idxmax(), "Model"]
    print(f"\nBest model by F1 Score: {best}")

    return results_df


def _plot_roc_curves(models, X_test, y_test, output_dir):
    plt.figure(figsize=(8, 6))

    for name, model in models.items():
        y_proba = model.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, y_proba)
        auc = roc_auc_score(y_test, y_proba)
        plt.plot(fpr, tpr, label=f"{name.replace('_', ' ').title()} (AUC={auc:.3f})")

    plt.plot([0, 1], [0, 1], "k--", label="Random Guess")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve Comparison")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "roc_curves.png"), dpi=120)
    plt.close()
