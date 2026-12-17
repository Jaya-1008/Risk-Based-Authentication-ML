
from pathlib import Path
from itertools import combinations

import joblib
import numpy as np
import pandas as pd
from scipy.sparse import load_npz
from scipy.stats import binomtest, false_discovery_control


def exact_mcnemar(correct_a, correct_b):
    """
    Exact McNemar test for paired binary outcomes.

    Returns the discordant counts and exact two-sided p-value.
    """
    a_correct_b_wrong = int(np.sum(correct_a & ~correct_b))
    a_wrong_b_correct = int(np.sum(~correct_a & correct_b))

    discordant = a_correct_b_wrong + a_wrong_b_correct

    if discordant == 0:
        p_value = 1.0
    else:
        p_value = binomtest(
            k=min(a_correct_b_wrong, a_wrong_b_correct),
            n=discordant,
            p=0.5,
            alternative="two-sided",
        ).pvalue

    return a_correct_b_wrong, a_wrong_b_correct, p_value


def main():
    root = Path(__file__).resolve().parents[1]

    model_data_dir = root / "data" / "processed" / "model_data"
    raw_data_path = root / "data" / "processed" / "common_test_raw.csv"
    model_dir = root / "results" / "model_metrics"
    output_dir = root / "results" / "tables"

    output_dir.mkdir(parents=True, exist_ok=True)

    # --------------------------------------------------
    # 1. Load labels and user IDs
    # --------------------------------------------------
    labels_df = pd.read_csv(model_data_dir / "y_test_common.csv")
    raw_df = pd.read_csv(raw_data_path)

    y_true = labels_df["Is Account Takeover"].astype(int).to_numpy()
    user_ids = raw_df["User ID"].to_numpy()

    raw_labels = raw_df["Is Account Takeover"].astype(int).to_numpy()

    if len(y_true) != len(user_ids):
        raise ValueError("Test labels and user IDs have different lengths.")

    if not np.array_equal(y_true, raw_labels):
        raise ValueError("Test labels do not align with the raw test data.")

    if pd.isna(user_ids).any():
        raise ValueError("Missing User ID values found.")

    print("Test records:", len(y_true))
    print("Unique users:", pd.Series(user_ids).nunique())
    print("Positive takeover records:", int(y_true.sum()))

    # --------------------------------------------------
    # 2. Load models and generate predictions
    # --------------------------------------------------
    methods = [
        "current_user_history",
        "random_undersampling",
        "stratified_random",
        "user_level",
    ]

    model_names = [
        "logistic_regression",
        "decision_tree",
        "random_forest",
        "linear_svm",
        "gradient_boosting",
    ]

    predictions = {}

    for method in methods:
        matrix_path = model_data_dir / f"X_test_{method}.npz"

        if not matrix_path.exists():
            print("Missing test matrix:", matrix_path.name)
            continue

        X_test = load_npz(matrix_path)

        if X_test.shape[0] != len(y_true):
            print("Skipping matrix with incorrect row count:", method)
            continue

        for model_name in model_names:
            model_path = model_dir / f"{method}__{model_name}.joblib"

            if not model_path.exists():
                print("Missing model:", model_path.name)
                continue

            model = joblib.load(model_path)
            y_pred = np.asarray(model.predict(X_test)).astype(int)

            if len(y_pred) != len(y_true):
                print("Skipping invalid prediction length:", model_path.name)
                continue

            key = f"{method}__{model_name}"
            predictions[key] = y_pred

            print("Loaded predictions:", key)

    if len(predictions) < 2:
        raise RuntimeError("Fewer than two valid models were loaded.")

    print("\nModels compared:", len(predictions))

    # --------------------------------------------------
    # 3. Overall correctness comparisons
    # --------------------------------------------------
    # This tests whether paired correctness outcomes differ.
    # It does not directly test Average Precision or recall.
    correctness_results = []

    for model_a, model_b in combinations(predictions.keys(), 2):
        pred_a = predictions[model_a]
        pred_b = predictions[model_b]

        correct_a = pred_a == y_true
        correct_b = pred_b == y_true

        b, c, p_value = exact_mcnemar(correct_a, correct_b)

        correctness_results.append({
            "Model A": model_a,
            "Model B": model_b,
            "A Correct B Wrong": b,
            "A Wrong B Correct": c,
            "Discordant Records": b + c,
            "Accuracy A": float(np.mean(correct_a)),
            "Accuracy B": float(np.mean(correct_b)),
            "Accuracy Difference A_minus_B": float(
                np.mean(correct_a) - np.mean(correct_b)
            ),
            "McNemar Exact P Value": p_value,
        })

    correctness_df = pd.DataFrame(correctness_results)

    correctness_df["BH Adjusted P Value"] = false_discovery_control(
        correctness_df["McNemar Exact P Value"].to_numpy(),
        method="bh",
    )

    correctness_df["Significant at 0.05 after BH"] = (
        correctness_df["BH Adjusted P Value"] < 0.05
    )

    correctness_df = correctness_df.sort_values(
        "BH Adjusted P Value"
    ).reset_index(drop=True)

    correctness_path = output_dir / "paired_classifier_tests.csv"
    correctness_df.to_csv(correctness_path, index=False)

    # --------------------------------------------------
    # 4. Paired takeover-detection comparisons
    # --------------------------------------------------
    # Among actual takeover records, compare whether each
    # model correctly detects the positive class.
    positive_mask = y_true == 1

    positive_results = []

    for model_a, model_b in combinations(predictions.keys(), 2):
        pred_a = predictions[model_a][positive_mask]
        pred_b = predictions[model_b][positive_mask]

        actual_positive_a = pred_a == 1
        actual_positive_b = pred_b == 1

        b, c, p_value = exact_mcnemar(
            actual_positive_a,
            actual_positive_b,
        )

        positive_results.append({
            "Model A": model_a,
            "Model B": model_b,
            "Takeovers Detected by A Only": b,
            "Takeovers Detected by B Only": c,
            "Discordant Takeover Records": b + c,
            "Recall A": float(np.mean(actual_positive_a)),
            "Recall B": float(np.mean(actual_positive_b)),
            "Recall Difference A_minus_B": float(
                np.mean(actual_positive_a) - np.mean(actual_positive_b)
            ),
            "McNemar Exact P Value": p_value,
        })

    positive_df = pd.DataFrame(positive_results)

    positive_df["BH Adjusted P Value"] = false_discovery_control(
        positive_df["McNemar Exact P Value"].to_numpy(),
        method="bh",
    )

    positive_df["Significant at 0.05 after BH"] = (
        positive_df["BH Adjusted P Value"] < 0.05
    )

    positive_df = positive_df.sort_values(
        "BH Adjusted P Value"
    ).reset_index(drop=True)

    positive_path = output_dir / "paired_takeover_detection_tests.csv"
    positive_df.to_csv(positive_path, index=False)

    # --------------------------------------------------
    # 5. Display results
    # --------------------------------------------------
    print("\nOVERALL CORRECTNESS COMPARISONS")
    print("--------------------------------")
    print("Pairwise tests:", len(correctness_df))
    print(
        "Significant after BH correction:",
        int(correctness_df["Significant at 0.05 after BH"].sum()),
    )
    print("Saved to:", correctness_path)

    print("\nTop 10 comparisons by adjusted p-value:")
    print(
        correctness_df.head(10).to_string(
            index=False,
            formatters={
                "McNemar Exact P Value": lambda x: f"{x:.6e}",
                "BH Adjusted P Value": lambda x: f"{x:.6e}",
            },
        )
    )

    print("\nTAKEOVER-DETECTION COMPARISONS")
    print("------------------------------")
    print("Pairwise tests:", len(positive_df))
    print(
        "Significant after BH correction:",
        int(positive_df["Significant at 0.05 after BH"].sum()),
    )
    print("Saved to:", positive_path)

    print("\nTop 10 takeover-detection comparisons:")
    print(
        positive_df.head(10).to_string(
            index=False,
            formatters={
                "McNemar Exact P Value": lambda x: f"{x:.6e}",
                "BH Adjusted P Value": lambda x: f"{x:.6e}",
            },
        )
    )

    print("\nIMPORTANT LIMITATIONS")
    print("1. Repeated login records from the same user are dependent.")
    print("2. Standard McNemar tests do not adjust for user clustering.")
    print("3. Only 29 positive takeover records are available.")
    print("4. These tests do not compare Average Precision directly.")
    print("5. Treat p-values as exploratory, not definitive evidence.")


if __name__ == "__main__":
    main()
