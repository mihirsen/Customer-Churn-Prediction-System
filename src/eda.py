"""
eda.py
------
Exploratory Data Analysis for customer churn dataset.
"""

import os

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


def run_eda(df, output_dir="outputs/eda"):
    """
    Perform EDA and save visualizations to output_dir.
    """
    os.makedirs(output_dir, exist_ok=True)

    print("\n" + "=" * 50)
    print("EXPLORATORY DATA ANALYSIS")
    print("=" * 50)

    print(f"\nDataset Shape: {df.shape}")
    print(f"\nColumn Types:\n{df.dtypes}")
    print(f"\nMissing Values:\n{df.isnull().sum()}")
    print(f"\nChurn Distribution:\n{df['Churn'].value_counts(normalize=True).round(3)}")

    _plot_churn_distribution(df, output_dir)
    _plot_numeric_distributions(df, output_dir)
    _plot_churn_by_contract(df, output_dir)
    _plot_correlation_heatmap(df, output_dir)

    print(f"\nEDA plots saved to '{output_dir}/'")


def _plot_churn_distribution(df, output_dir):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    sns.countplot(data=df, x="Churn", hue="Churn", ax=axes[0], palette="Set2", legend=False)
    axes[0].set_title("Churn Count")
    axes[0].set_xlabel("Churn")
    axes[0].set_ylabel("Count")

    df["Churn"].value_counts().plot.pie(
        autopct="%1.1f%%",
        labels=["No Churn", "Churn"],
        ax=axes[1],
        colors=["#66b3ff", "#ff9999"],
    )
    axes[1].set_title("Churn Rate")
    axes[1].set_ylabel("")

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "churn_distribution.png"), dpi=120)
    plt.close()


def _plot_numeric_distributions(df, output_dir):
    numeric_cols = ["tenure", "MonthlyCharges", "TotalCharges"]
    available = [col for col in numeric_cols if col in df.columns]

    if not available:
        return

    fig, axes = plt.subplots(1, len(available), figsize=(5 * len(available), 4))
    if len(available) == 1:
        axes = [axes]

    for ax, col in zip(axes, available):
        sns.histplot(data=df, x=col, hue="Churn", kde=True, ax=ax, palette="Set2")
        ax.set_title(f"{col} by Churn")

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "numeric_distributions.png"), dpi=120)
    plt.close()


def _plot_churn_by_contract(df, output_dir):
    if "Contract" not in df.columns:
        return

    plt.figure(figsize=(10, 5))
    contract_churn = (
        df.groupby("Contract")["Churn"]
        .value_counts(normalize=True)
        .unstack()
        .fillna(0)
    )
    contract_churn.plot(kind="bar", stacked=True, color=["#66b3ff", "#ff9999"])
    plt.title("Churn Rate by Contract Type")
    plt.xlabel("Contract")
    plt.ylabel("Proportion")
    plt.xticks(rotation=0)
    plt.legend(title="Churn", labels=["No", "Yes"])
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "churn_by_contract.png"), dpi=120)
    plt.close()


def _plot_correlation_heatmap(df, output_dir):
    numeric_df = df.select_dtypes(include="number")
    if numeric_df.empty:
        return

    plt.figure(figsize=(8, 6))
    sns.heatmap(numeric_df.corr(), annot=True, cmap="coolwarm", fmt=".2f")
    plt.title("Feature Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "correlation_heatmap.png"), dpi=120)
    plt.close()
