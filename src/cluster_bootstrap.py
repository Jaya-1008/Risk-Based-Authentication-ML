
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.sparse import load_npz
from sklearn.metrics import (
    average_precision_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)


def calculate_metrics(y_true, y_pred, y_score):
    tn, fp, fn, tp = confusion_matrix(
        y_true, y_pred, labels=[0, 1]
    ).ravel()

    return {
        "Average Precision": average_precision_score(
            y_true, y_score
        ),
        "Precision": precision_score(
            y_true, y_pred, zero_division=0
        ),
        "Recall": recall_score(
            y_true, y_pred, zero_division=0
        ),
        "F1 Score": f1_score(
            y_true, y_pred, zero_division=0
        ),
        "False Positive Rate": fp / (fp + tn) if (fp + tn) else 0,
    }


def main():
    root = Path(__file__).resolve().parents[1]

    data_dir = root / "data" / "processed"
    model_data_dir = data_dir / "model_data"
    model_dir = root / "results" / "model_metrics"
    output_dir = root / "results" / "tables"
    output_dir.mkdir(parents=True, exist_ok=True)

    raw = pd.read_csv(data_dir / "common_test_raw.csv")
    labels_df = pd.read_csv(
        model_data_dir / "y_test_common.csv"
    )

    user_ids = raw["User ID"].to_numpy()
    y_true = labels_df["Is Account Takeover"].astype(int).to_numpy()

    # Verify alignment before bootstrapping.
    raw_labels = raw["Is Account Takeover"].astype(int).to_numpy()

    if len(raw) != len(labels_df):
        raise ValueError("Raw test data and labels have different row counts.")

    if not np.array_equal(raw_labels, y_true):
        raise ValueError("Raw test labels do not match the saved test labels.")

    if pd.isna(user_ids).any():
        raise ValueError("User IDs contain missing values.")

    # Each user's complete set of login records forms one cluster.
    unique_users = pd.unique(user_ids)
    user_rows = {
        user: np.flatnonzero(user_ids == user)
        for user in unique_users
    }

    methods = [
        "current_user_history",
        "random_undersampling",
        "stratified_random",
        "user_level",
    ]

    models = [
        "logistic_regression",
        "decision_tree",
        "random_forest",
        "linear_svm",
        "gradient_boosting",
    ]

    n_bootstrap = 1000
    rng = np.random.default_rng(42)
    results = []

    print("Test records:", len(y_true))
    print("Unique users:", len(unique_users))
    print("Positive records:", int(y_true.sum()))
    print("Bootstrap repetitions:", n_bootstrap)

    for method in methods:
        x_path = model_data_dir / f"X_test_{method}.npz"

        if not x_path.exists():
            print(f"Skipping {method}: missing {x_path.name}")
            continue

        X_test = load_npz(x_path)

        if X_test.shape[0] != len(y_true):
            print(f"Skipping {method}: test matrix row count mismatch.")
            continue

        for model_name in models:
            model_path = model_dir / f"{method}__{model_name}.joblib"

            if not model_path.exists():
                print(f"Skipping missing model: {model_path.name}")
                continue

            model = joblib.load(model_path)

            try:
                y_pred = np.asarray(model.predict(X_test)).astype(int)

                if hasattr(model, "predict_proba"):
                    probabilities = model.predict_proba(X_test)
                    classes = list(model.classes_)
                    positive_index = classes.index(1)
                    y_score = probabilities[:, positive_index]

                elif hasattr(model, "decision_function"):
                    # Decision scores can rank cases for AP,
                    # but they are not calibrated probabilities.
                    y_score = model.decision_function(X_test)

                else:
                    print(f"Skipping {model_path.name}: no usable scores.")
                    continue

                observed = calculate_metrics(
                    y_true, y_pred, y_score
                )

                bootstrap_values = {
                    metric: []
                    for metric in observed
                }
                skipped = 0

                for _ in range(n_bootstrap):
                    # Sample users with replacement, not individual rows.
                    sampled_users = rng.choice(
                        unique_users,
                        size=len(unique_users),
                        replace=True,
                    )

                    # Repeatedly sampled users contribute their records
                    # repeatedly, as required by cluster bootstrap.
                    indices = np.concatenate(
                        [user_rows[user] for user in sampled_users]
                    )

                    y_b = y_true[indices]

                    # AP requires both classes in the bootstrap sample.
                    if np.unique(y_b).size < 2:
                        skipped += 1
                        continue

                    metrics_b = calculate_metrics(
                        y_b,
                        y_pred[indices],
                        y_score[indices],
                    )

                    for metric, value in metrics_b.items():
                        bootstrap_values[metric].append(value)

                row = {
                    "Sampling Method": method,
                    "Model": model_name,
                    "Test Average Precision": observed["Average Precision"],
                    "Test Precision": observed["Precision"],
                    "Test Recall": observed["Recall"],
                    "Test F1 Score": observed["F1 Score"],
                    "Test False Positive Rate": observed["False Positive Rate"],
                    "Bootstrap Repetitions Requested": n_bootstrap,
                    "Bootstrap Repetitions Used": len(
                        bootstrap_values["Average Precision"]
                    ),
                    "Bootstrap Samples Skipped": skipped,
                }

                for metric, values in bootstrap_values.items():
                    if values:
                        row[f"{metric} CI Lower"] = np.percentile(
                            values, 2.5
                        )
                        row[f"{metric} CI Upper"] = np.percentile(
                            values, 97.5
                        )
                    else:
                        row[f"{metric} CI Lower"] = np.nan
                        row[f"{metric} CI Upper"] = np.nan

                results.append(row)

                print(
                    f"Completed: {method} | {model_name} | "
                    f"AP={observed['Average Precision']:.4f}"
                )

            except Exception as exc:
                print(f"Error with {model_path.name}: {exc}")

    if not results:
        raise RuntimeError(
            "No bootstrap results were generated. Check model and data paths."
        )

    results_df = pd.DataFrame(results)
    output_path = output_dir / "cluster_bootstrap_results.csv"
    results_df.to_csv(output_path, index=False)

    print("\nCluster bootstrap analysis complete.")
    print("Models analyzed:", len(results_df))
    print("Results saved to:", output_path)

    display_columns = [
        "Sampling Method",
        "Model",
        "Test Average Precision",
        "Average Precision CI Lower",
        "Average Precision CI Upper",
        "Test Recall",
        "Recall CI Lower",
        "Recall CI Upper",
    ]

    print("\nConfidence interval summary:")
    print(
        results_df[display_columns]
        .sort_values("Test Average Precision", ascending=False)
        .round(4)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
