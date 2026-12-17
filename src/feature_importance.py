
"""
RBA Feature Importance Analysis
Uses the existing trained user_level Random Forest model.
Does not retrain the model.
"""

from pathlib import Path

import joblib
import pandas as pd
import matplotlib.pyplot as plt


# --------------------------------------------------
# 1. Paths
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = (
    ROOT / "results" / "model_metrics"
    / "user_level__random_forest.joblib"
)

FEATURE_PATH = (
    ROOT / "data" / "processed" / "model_data"
    / "features_user_level.csv"
)

TABLE_DIR = ROOT / "results" / "tables"
FIGURE_DIR = ROOT / "results" / "figures"

TABLE_DIR.mkdir(parents=True, exist_ok=True)
FIGURE_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 2. Load model and feature names
# --------------------------------------------------

def load_model_and_features():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

    if not FEATURE_PATH.exists():
        raise FileNotFoundError(
            f"Feature-name file not found: {FEATURE_PATH}"
        )

    model = joblib.load(MODEL_PATH)
    feature_df = pd.read_csv(FEATURE_PATH)

    if "Feature" not in feature_df.columns:
        raise ValueError(
            "The feature-name CSV must contain a 'Feature' column."
        )

    feature_names = feature_df["Feature"].astype(str).tolist()
    importances = model.feature_importances_

    if len(feature_names) != len(importances):
        raise ValueError(
            f"Feature mismatch: {len(feature_names)} names but "
            f"{len(importances)} importance values. "
            "Check that the model and feature file match."
        )

    return feature_names, importances


# --------------------------------------------------
# 3. Calculate and save feature importance
# --------------------------------------------------

def main():
    print("=" * 65)
    print("RBA FEATURE IMPORTANCE ANALYSIS")
    print("=" * 65)

    feature_names, importances = load_model_and_features()

    results = pd.DataFrame({
        "Feature": feature_names,
        "Importance": importances,
    })

    results = results.sort_values(
        "Importance",
        ascending=False,
    ).reset_index(drop=True)

    results.insert(
        0,
        "Rank",
        range(1, len(results) + 1),
    )

    csv_path = TABLE_DIR / "feature_importance_user_level_rf.csv"
    results.to_csv(csv_path, index=False)

    print(f"\nTotal encoded features: {len(results)}")
    print("\nTop 15 features:")
    print(
        results.head(15).to_string(
            index=False,
            formatters={"Importance": "{:.6f}".format},
        )
    )

    # --------------------------------------------------
    # 4. Visualize the top 15 features
    # --------------------------------------------------

    top_features = results.head(15).sort_values("Importance")

    plt.figure(figsize=(11, 7))
    plt.barh(
        top_features["Feature"],
        top_features["Importance"],
    )

    plt.xlabel("Feature Importance")
    plt.ylabel("Feature")
    plt.title("Top 15 Features - User-Level Random Forest")
    plt.tight_layout()

    figure_path = (
        FIGURE_DIR / "feature_importance_user_level_rf.png"
    )

    plt.savefig(
        figure_path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.show()
    plt.close()

    print("\nFiles saved:")
    print(csv_path)
    print(figure_path)

    print("\nNote:")
    print(
        "Built-in Random Forest importance measures how much "
        "features contribute to reducing impurity in the trees. "
        "It does not prove causation or guarantee predictive "
        "usefulness on unseen data."
    )

    print("\nAnalysis completed.")


if __name__ == "__main__":
    main()
