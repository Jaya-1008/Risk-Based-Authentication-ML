
"""
Risk-Based Authentication (RBA)
Train and evaluate 20 model combinations:
4 sampling methods x 5 classifiers.

Metrics:
- Average Precision (PR-AUC)
- Precision
- Recall
- F1-score
- Confusion matrix
- Training and prediction time

Gradient Boosting uses a stratified subset of at most 10,000
training records to reduce memory and runtime requirements.
The other classifiers use their full training datasets.

Run:
    .\.venv\Scripts\python.exe src\train_and_evaluate_models.py
"""

import json
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from scipy.sparse import load_npz
from sklearn.base import clone
from sklearn.ensemble import (
    GradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier


# --------------------------------------------------
# 1. Paths and configuration
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent

MODEL_DATA_DIR = ROOT / "data" / "processed" / "model_data"
METRICS_DIR = ROOT / "results" / "model_metrics"
TABLES_DIR = ROOT / "results" / "tables"

TARGET = "Is Account Takeover"
RANDOM_STATE = 42
GB_MAX_ROWS = 10_000

METHODS = [
    "current_user_history",
    "random_undersampling",
    "stratified_random",
    "user_level",
]


# --------------------------------------------------
# 2. Model definitions
# --------------------------------------------------

def create_models():
    """
    Return fresh model instances.

    Balanced class weights help classifiers pay attention
    to the rare takeover class.
    """

    return {
        "Logistic Regression": LogisticRegression(
            class_weight="balanced",
            max_iter=1000,
            solver="liblinear",
            random_state=RANDOM_STATE,
        ),

        "Decision Tree": DecisionTreeClassifier(
            class_weight="balanced",
            max_depth=20,
            min_samples_leaf=2,
            random_state=RANDOM_STATE,
        ),

        "Random Forest": RandomForestClassifier(
            n_estimators=100,
            class_weight="balanced_subsample",
            max_depth=20,
            min_samples_leaf=2,
            n_jobs=-1,
            random_state=RANDOM_STATE,
        ),

        "Linear SVM": LinearSVC(
            class_weight="balanced",
            max_iter=5000,
            random_state=RANDOM_STATE,
        ),

        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=100,
            learning_rate=0.1,
            max_depth=3,
            random_state=RANDOM_STATE,
        ),
    }


# --------------------------------------------------
# 3. Load prepared data
# --------------------------------------------------

def load_training_data(method):
    """Load sparse training features and labels."""

    x_path = MODEL_DATA_DIR / f"X_train_{method}.npz"
    y_path = MODEL_DATA_DIR / f"y_train_{method}.csv"

    if not x_path.exists() or not y_path.exists():
        raise FileNotFoundError(
            f"Prepared training files are missing for {method}. "
            "Run prepare_model_data.py first."
        )

    X = load_npz(x_path).tocsr()
    y = pd.read_csv(y_path)[TARGET].to_numpy(dtype=np.int8)

    if X.shape[0] != len(y):
        raise ValueError(
            f"Training feature/label mismatch for {method}: "
            f"{X.shape[0]} rows versus {len(y)} labels."
        )

    return X, y


def load_test_data(method, expected_y_test):
    """Load the test feature matrix for a sampling method."""

    x_path = MODEL_DATA_DIR / f"X_test_{method}.npz"

    if not x_path.exists():
        raise FileNotFoundError(
            f"Test feature file is missing: {x_path}"
        )

    X_test = load_npz(x_path).tocsr()

    if X_test.shape[0] != len(expected_y_test):
        raise ValueError(
            f"Test feature/label mismatch for {method}."
        )

    return X_test


# --------------------------------------------------
# 4. Gradient Boosting training subset
# --------------------------------------------------

def select_gradient_boosting_subset(X, y):
    """
    Select at most GB_MAX_ROWS with stratification.

    This is an additional computational subset for Gradient
    Boosting, not a replacement for the original sampling method.
    """

    if X.shape[0] <= GB_MAX_ROWS:
        return X.toarray(), y, False

    row_indices = np.arange(X.shape[0])

    selected_indices, _ = train_test_split(
        row_indices,
        train_size=GB_MAX_ROWS,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    X_subset = X[selected_indices].toarray()
    y_subset = y[selected_indices]

    return X_subset, y_subset, True


# --------------------------------------------------
# 5. Evaluate one model
# --------------------------------------------------

def evaluate_model(
    model_name,
    model,
    X_train,
    y_train,
    X_test,
    y_test,
    method,
):
    """Fit a classifier and calculate evaluation metrics."""

    original_train_rows = len(y_train)
    used_subset = False

    # Gradient Boosting implementation requires dense input.
    # Limit its training data to avoid excessive memory use.
    if model_name == "Gradient Boosting":
        X_fit, y_fit, used_subset = select_gradient_boosting_subset(
            X_train,
            y_train,
        )
    else:
        X_fit = X_train
        y_fit = y_train

    # Record the actual number of rows used for fitting.
    fit_rows = len(y_fit)

    print(
        f"  Fitting {model_name} "
        f"({fit_rows:,} training rows)...",
        flush=True,
    )

    start_time = time.perf_counter()

    with warnings.catch_warnings(record=True) as caught_warnings:
        warnings.simplefilter("always")
        model.fit(X_fit, y_fit)

    training_seconds = time.perf_counter() - start_time

    warning_messages = [
        str(warning.message) for warning in caught_warnings
    ]

    # Calculate prediction scores for PR-AUC.
    prediction_start = time.perf_counter()

    y_pred = model.predict(X_test)

    if hasattr(model, "predict_proba"):
        scores = model.predict_proba(X_test)[:, 1]
    elif hasattr(model, "decision_function"):
        scores = model.decision_function(X_test)
    else:
        scores = y_pred

    prediction_seconds = time.perf_counter() - prediction_start

    # Average precision is appropriate for imbalanced binary data.
    average_precision = average_precision_score(y_test, scores)

    precision = precision_score(
        y_test, y_pred, zero_division=0
    )
    recall = recall_score(
        y_test, y_pred, zero_division=0
    )
    f1 = f1_score(
        y_test, y_pred, zero_division=0
    )

    tn, fp, fn, tp = confusion_matrix(
        y_test,
        y_pred,
        labels=[0, 1],
    ).ravel()

    result = {
        "Sampling Method": method,
        "Model": model_name,
        "Average Precision (PR-AUC)": float(average_precision),
        "Precision": float(precision),
        "Recall": float(recall),
        "F1 Score": float(f1),
        "True Negatives": int(tn),
        "False Positives": int(fp),
        "False Negatives": int(fn),
        "True Positives": int(tp),
        "Training Rows Available": int(original_train_rows),
        "Training Rows Used": int(fit_rows),
        "Gradient Boosting Subset Used": bool(used_subset),
        "Training Time (seconds)": float(training_seconds),
        "Prediction Time (seconds)": float(prediction_seconds),
        "Warnings": " | ".join(warning_messages),
    }

    # Save each trained model for later reuse.
    model_filename = (
        f"{method}__{model_name.lower().replace(' ', '_')}.joblib"
    )

    joblib.dump(model, METRICS_DIR / model_filename)

    # Save individual confusion matrix.
    confusion_df = pd.DataFrame(
        [[tn, fp], [fn, tp]],
        index=["Actual Normal", "Actual Takeover"],
        columns=["Predicted Normal", "Predicted Takeover"],
    )

    confusion_filename = (
        f"{method}__{model_name.lower().replace(' ', '_')}"
        "__confusion_matrix.csv"
    )

    confusion_df.to_csv(METRICS_DIR / confusion_filename)

    print(
        f"    AP={average_precision:.5f}, "
        f"Precision={precision:.5f}, "
        f"Recall={recall:.5f}, F1={f1:.5f}",
        flush=True,
    )

    return result


# --------------------------------------------------
# 6. Main experiment: 4 sampling methods x 5 models
# --------------------------------------------------

def main():
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 75)
    print("RBA MODEL TRAINING AND EVALUATION")
    print("=" * 75)

    # Load the one common test target file.
    y_test_path = MODEL_DATA_DIR / "y_test_common.csv"

    if not y_test_path.exists():
        raise FileNotFoundError(
            "Common test labels are missing. "
            "Run prepare_model_data.py first."
        )

    y_test = (
        pd.read_csv(y_test_path)[TARGET]
        .to_numpy(dtype=np.int8)
    )

    if len(np.unique(y_test)) < 2:
        raise ValueError(
            "The common test set must contain both target classes."
        )

    print(f"Common test records: {len(y_test):,}")
    print(f"Normal test records: {(y_test == 0).sum():,}")
    print(f"Takeover test records: {(y_test == 1).sum():,}")
    print(f"Sampling methods: {len(METHODS)}")
    print("Classifiers per method: 5")
    print("Expected model combinations: 20")
    print("\nNote: Gradient Boosting may use a 10,000-row subset.")
    print("")

    results = []

    for method in METHODS:
        print("\n" + "=" * 75)
        print(f"SAMPLING METHOD: {method}")
        print("=" * 75)

        X_train, y_train = load_training_data(method)
        X_test = load_test_data(method, y_test)

        if X_train.shape[1] != X_test.shape[1]:
            raise ValueError(
                f"Feature mismatch for {method}: "
                f"{X_train.shape[1]} training versus "
                f"{X_test.shape[1]} test features."
            )

        if len(np.unique(y_train)) < 2:
            raise ValueError(
                f"{method} training data must contain both classes."
            )

        print(f"Training matrix: {X_train.shape}")
        print(f"Test matrix: {X_test.shape}")
        print(f"Normal training records: {(y_train == 0).sum():,}")
        print(f"Takeover training records: {(y_train == 1).sum():,}")

        models = create_models()

        for model_name, model in models.items():
            result = evaluate_model(
                model_name=model_name,
                model=model,
                X_train=X_train,
                y_train=y_train,
                X_test=X_test,
                y_test=y_test,
                method=method,
            )

            results.append(result)

    # --------------------------------------------------
    # 7. Save all evaluation results
    # --------------------------------------------------

    results_df = pd.DataFrame(results)

    # Rank primarily by Average Precision, then F1.
    results_df = results_df.sort_values(
        by=[
            "Average Precision (PR-AUC)",
            "F1 Score",
            "Recall",
        ],
        ascending=False,
    ).reset_index(drop=True)

    results_df.insert(
        0,
        "Overall Rank",
        np.arange(1, len(results_df) + 1),
    )

    results_csv = TABLES_DIR / "model_comparison_results.csv"
    results_json = METRICS_DIR / "model_comparison_results.json"

    results_df.to_csv(results_csv, index=False)

    with open(results_json, "w", encoding="utf-8") as file:
        json.dump(
            results_df.to_dict(orient="records"),
            file,
            indent=4,
        )

    # Also save a concise table for the report.
    report_columns = [
        "Overall Rank",
        "Sampling Method",
        "Model",
        "Average Precision (PR-AUC)",
        "Precision",
        "Recall",
        "F1 Score",
        "True Positives",
        "False Positives",
        "False Negatives",
        "Training Time (seconds)",
    ]

    report_df = results_df[report_columns].copy()

    report_df.to_csv(
        TABLES_DIR / "model_comparison_report.csv",
        index=False,
    )

    print("\n" + "=" * 100)
    print("FINAL MODEL COMPARISON - RANKED BY AVERAGE PRECISION")
    print("=" * 100)

    print(
        report_df.to_string(
            index=False,
            formatters={
                "Average Precision (PR-AUC)": "{:.5f}".format,
                "Precision": "{:.5f}".format,
                "Recall": "{:.5f}".format,
                "F1 Score": "{:.5f}".format,
                "Training Time (seconds)": "{:.2f}".format,
            },
        )
    )

    print("\nResults saved:")
    print(results_csv)
    print(results_json)
    print(TABLES_DIR / "model_comparison_report.csv")
    print(METRICS_DIR)

    print("\nCompleted model combinations:", len(results))
    print("=" * 75)


if __name__ == "__main__":
    main()
