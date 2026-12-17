
"""
RBA Project: Data and Model Visualizations

Creates report-ready plots for:
1. Class imbalance
2. Sampling method comparison
3. Missing values
4. Browser, operating system, and device distributions
5. Model performance comparison
6. Confusion matrix heatmaps

Run:
    .venv/Scripts/python.exe src/visualize_results.py
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.sparse import load_npz


ROOT = Path(__file__).resolve().parent.parent
TABLES_DIR = ROOT / "results" / "tables"
FIGURES_DIR = ROOT / "results" / "figures"
METRICS_DIR = ROOT / "results" / "model_metrics"
MODEL_DATA_DIR = ROOT / "data" / "processed" / "model_data"

FIGURES_DIR.mkdir(parents=True, exist_ok=True)


def save_figure(filename):
    """Save the current Matplotlib figure."""
    path = FIGURES_DIR / filename
    plt.tight_layout()
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()
    print("Saved:", path)


def load_table(filename):
    """Load an existing results table."""
    path = TABLES_DIR / filename

    if not path.exists():
        raise FileNotFoundError(
            f"Required file not found: {path}"
        )

    return pd.read_csv(path)


def plot_class_imbalance(summary):
    """Plot normal and takeover counts for the original dataset."""
    original = summary[
        summary["Dataset"] == "Original Dataset"
    ].iloc[0]

    normal = int(original["Normal Logins"])
    takeover = int(original["Takeover Logins"])

    plt.figure(figsize=(8, 5))
    bars = plt.bar(
        ["Normal Login", "Account Takeover"],
        [normal, takeover],
    )

    plt.yscale("log")
    plt.ylabel("Number of records (log scale)")
    plt.title("Class Imbalance in the Original Dataset")

    for bar, value in zip(bars, [normal, takeover]):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            value,
            f"{value:,}",
            ha="center",
            va="bottom",
        )

    save_figure("01_original_class_imbalance.png")


def plot_sampling_comparison(summary):
    """Compare sample sizes and takeover rates."""
    data = summary[
        summary["Dataset"] != "Original Dataset"
    ].copy()

    fig, axes = plt.subplots(1, 2, figsize=(15, 6))

    axes[0].barh(data["Dataset"], data["Rows"])
    axes[0].set_xlabel("Number of records")
    axes[0].set_title("Dataset Size by Sampling Method")

    axes[1].barh(
        data["Dataset"],
        data["Takeover Percentage"],
    )
    axes[1].set_xlabel("Takeover records (%)")
    axes[1].set_title("Takeover Percentage by Sampling Method")

    save_figure("02_sampling_method_comparison.png")


def plot_missing_values(missing):
    """Plot the 15 features with the highest missing percentages."""
    data = (
        missing[missing["Dataset"] == "Original Dataset"]
        .sort_values("Missing Percentage", ascending=False)
        .head(15)
        .sort_values("Missing Percentage")
    )

    plt.figure(figsize=(10, 6))
    plt.barh(
        data["Column"],
        data["Missing Percentage"],
    )
    plt.xlabel("Missing values (%)")
    plt.title("Features with the Highest Missing-Value Percentages")

    save_figure("03_missing_values.png")


def plot_categorical_distributions(categorical):
    """Plot frequent categories for browser, OS, and device."""
    features = [
        "Device Type",
        "Browser Name and Version",
        "OS Name and Version",
    ]

    for feature_index, feature in enumerate(features, start=4):
        data = categorical[
            (categorical["Dataset"] == "Original Dataset")
            & (categorical["Feature"] == feature)
            & (categorical["Category"] != "Missing")
        ].nlargest(10, "Count").sort_values("Count")

        if data.empty:
            print(f"Skipping empty categorical feature: {feature}")
            continue

        plt.figure(figsize=(10, 6))
        plt.barh(data["Category"].astype(str), data["Count"])
        plt.xlabel("Number of records")
        plt.title(f"Top 10 Categories: {feature}")

        save_figure(
            f"{feature_index:02d}_{feature.lower().replace(' ', '_')}.png"
        )


def plot_model_comparison(results):
    """Compare all models on the four principal metrics."""
    metrics = [
        ("Average Precision (PR-AUC)", "Average Precision"),
        ("Precision", "Precision"),
        ("Recall", "Recall"),
        ("F1 Score", "F1-score"),
    ]

    data = results.copy()
    data["Combination"] = (
        data["Sampling Method"].astype(str)
        + " | "
        + data["Model"].astype(str)
    )

    for filename_index, (metric, title) in enumerate(metrics, start=7):
        if metric not in data.columns:
            print(f"Skipping missing model metric: {metric}")
            continue

        ordered = data.sort_values(metric, ascending=True)

        plt.figure(figsize=(12, 8))
        plt.barh(
            ordered["Combination"],
            ordered[metric],
        )
        plt.xlabel(title)
        plt.title(f"Comparison of 20 Models: {title}")

        save_figure(
            f"{filename_index:02d}_model_{title.lower().replace('-', '_')}.png"
        )


def plot_confusion_matrix_heatmap():
    """Plot the confusion matrix for the top-ranked model."""
    results = load_table("model_comparison_results.csv")

    if results.empty:
        print("No model results available.")
        return

    best = results.sort_values(
        "Average Precision (PR-AUC)",
        ascending=False,
    ).iloc[0]

    method = str(best["Sampling Method"])
    model_name = str(best["Model"]).lower().replace(" ", "_")

    filename = (
        f"{method}__{model_name}__confusion_matrix.csv"
    )
    path = METRICS_DIR / filename

    if not path.exists():
        print("Confusion matrix file not found:", path)
        return

    matrix = pd.read_csv(path, index_col=0)

    values = matrix.to_numpy()

    fig, ax = plt.subplots(figsize=(7, 6))
    image = ax.imshow(values, interpolation="nearest")
    fig.colorbar(image, ax=ax, label="Number of records")

    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(matrix.columns, rotation=15, ha="right")
    ax.set_yticklabels(matrix.index)
    ax.set_title(f"Confusion Matrix: {method} + {best['Model']}")

    for row in range(values.shape[0]):
        for column in range(values.shape[1]):
            ax.text(
                column,
                row,
                f"{values[row, column]:,}",
                ha="center",
                va="center",
            )

    save_figure("11_best_model_confusion_matrix.png")


def plot_login_activity():
    """
    Plot login activity by hour and weekday.

    Uses a reproducible sample of the prepared common test cohort,
    rather than loading the entire original dataset again.
    """
    path = ROOT / "data" / "processed" / "common_test_raw.csv"

    if not path.exists():
        print("Skipping login activity: common_test_raw.csv not found.")
        return

    data = pd.read_csv(
        path,
        usecols=["Login Timestamp"],
        low_memory=False,
    )

    timestamps = pd.to_datetime(
        data["Login Timestamp"],
        errors="coerce",
        utc=True,
    ).dropna()

    if timestamps.empty:
        print("Skipping login activity: no valid timestamps.")
        return

    hours = timestamps.dt.hour.value_counts().sort_index()

    plt.figure(figsize=(10, 5))
    plt.bar(hours.index, hours.values)
    plt.xticks(range(24))
    plt.xlabel("Hour of day (UTC)")
    plt.ylabel("Login records")
    plt.title("Login Activity by Hour in the Common Test Cohort")

    save_figure("12_login_activity_by_hour.png")

    weekdays = timestamps.dt.day_name().value_counts()

    day_order = [
        "Monday", "Tuesday", "Wednesday", "Thursday",
        "Friday", "Saturday", "Sunday",
    ]

    weekdays = weekdays.reindex(day_order, fill_value=0)

    plt.figure(figsize=(10, 5))
    plt.bar(weekdays.index, weekdays.values)
    plt.xticks(rotation=30)
    plt.xlabel("Day of week (UTC)")
    plt.ylabel("Login records")
    plt.title("Login Activity by Day in the Common Test Cohort")

    save_figure("13_login_activity_by_weekday.png")


def main():
    print("=" * 70)
    print("RBA DATA VISUALIZATION")
    print("=" * 70)

    summary = load_table("descriptive_dataset_summary.csv")
    missing = load_table("descriptive_missing_values.csv")
    categorical = load_table(
        "descriptive_categorical_frequencies.csv"
    )
    model_results = load_table("model_comparison_results.csv")

    plot_class_imbalance(summary)
    plot_sampling_comparison(summary)
    plot_missing_values(missing)
    plot_categorical_distributions(categorical)
    plot_model_comparison(model_results)
    plot_confusion_matrix_heatmap()
    plot_login_activity()

    print("\nAll available visualizations have been generated.")
    print("Figures folder:", FIGURES_DIR)


if __name__ == "__main__":
    main()
