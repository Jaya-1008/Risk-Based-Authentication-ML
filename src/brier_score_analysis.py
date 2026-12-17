
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from scipy.sparse import load_npz
from sklearn.metrics import brier_score_loss


PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data" / "processed" / "model_data"
MODEL_DIR = PROJECT_ROOT / "results" / "model_metrics"
OUTPUT_PATH = (
    PROJECT_ROOT / "results" / "tables" / "brier_score_results.csv"
)

SAMPLING_METHODS = [
    "current_user_history",
    "random_undersampling",
    "stratified_random",
    "user_level",
]

MODELS = [
    "logistic_regression",
    "decision_tree",
    "random_forest",
    "linear_svm",
    "gradient_boosting",
]


def load_target():
    """Load and convert common test labels to binary values."""

    y_df = pd.read_csv(DATA_DIR / "y_test_common.csv")

    candidates = [
        "Account Takeover",
        "Account Takeover True",
        "target",
        "label",
        "y",
    ]

    target_column = next(
        (col for col in candidates if col in y_df.columns),
        y_df.columns[0] if y_df.shape[1] == 1 else None,
    )

    if target_column is None:
        raise ValueError(
            f"Cannot identify target column: {list(y_df.columns)}"
        )

    y = y_df[target_column]

    if not pd.api.types.is_numeric_dtype(y):
        mapping = {
            "true": 1,
            "false": 0,
            "1": 1,
            "0": 0,
            "yes": 1,
            "no": 0,
        }

        y = (
            y.astype(str)
            .str.strip()
            .str.lower()
            .map(mapping)
        )

    if y.isna().any():
        raise ValueError("Target labels contain missing or invalid values.")

    y = y.to_numpy(dtype=np.int32)

    if not set(np.unique(y)).issubset({0, 1}):
        raise ValueError("Target labels must be encoded as 0 and 1.")

    return y


def positive_class_probabilities(model, X):
    """Extract probabilities specifically for class 1."""

    if not hasattr(model, "predict_proba"):
        return None

    probabilities = model.predict_proba(X)
    classes = np.asarray(model.classes_)

    positive_indices = np.where(classes == 1)[0]

    if len(positive_indices) != 1:
        raise ValueError("Could not identify positive class 1.")

    scores = probabilities[:, positive_indices[0]]

    if not np.isfinite(scores).all():
        raise ValueError("Predicted probabilities contain invalid values.")

    return scores


def main():
    print("=" * 65)
    print("RBA BRIER SCORE ANALYSIS")
    print("=" * 65)

    y_test = load_target()

    print(f"Test records: {len(y_test):,}")
    print(f"Normal records: {(y_test == 0).sum():,}")
    print(f"Takeover records: {(y_test == 1).sum():,}")

    records = []

    for sampling_method in SAMPLING_METHODS:
        X_path = DATA_DIR / f"X_test_{sampling_method}.npz"

        if not X_path.exists():
            print(f"Missing test matrix: {X_path.name}")
            continue

        X_test = load_npz(X_path).tocsr()

        if X_test.shape[0] != len(y_test):
            raise ValueError(
                f"Row mismatch for {sampling_method}: "
                f"{X_test.shape[0]} vs {len(y_test)}"
            )

        for model_name in MODELS:
            model_path = (
                MODEL_DIR
                / f"{sampling_method}__{model_name}.joblib"
            )

            if not model_path.exists():
                print(f"Missing model: {model_path.name}")
                continue

            model = joblib.load(model_path)

            if not hasattr(model, "predict_proba"):
                print(
                    f"Skipped {sampling_method} / {model_name}: "
                    "no predict_proba(); probability calibration "
                    "would be needed."
                )

                records.append({
                    "Sampling Method": sampling_method,
                    "Model": model_name,
                    "Brier Score": np.nan,
                    "Status": "Skipped: no predict_proba",
                })
                continue

            probabilities = positive_class_probabilities(
                model, X_test
            )

            if probabilities is None:
                continue

            score = brier_score_loss(y_test, probabilities)

            records.append({
                "Sampling Method": sampling_method,
                "Model": model_name,
                "Brier Score": score,
                "Status": "Calculated",
            })

            print(
                f"{sampling_method:24s} "
                f"{model_name:22s} "
                f"Brier Score = {score:.6f}"
            )

    results = pd.DataFrame(records)

    if results.empty:
        raise RuntimeError("No model results were produced.")

    results = results.sort_values(
        "Brier Score",
        ascending=True,
        na_position="last",
    )

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(OUTPUT_PATH, index=False)

    print("\n" + "=" * 65)
    print("BRIER SCORE SUMMARY")
    print("=" * 65)
    print(results.to_string(index=False))
    print(f"\nResults saved to:\n{OUTPUT_PATH}")
    print("\nLower Brier scores indicate better probability accuracy.")
    print(
        "Compare scores cautiously because the test set contains "
        "only 29 takeover cases."
    )


if __name__ == "__main__":
    main()
