
"""
Prepare model-ready data for the RBA project.

- Uses four training datasets and one common test cohort.
- Fits preprocessing on training data only.
- Excludes test users from every training dataset.
- Engineers timestamp-based features.
- Imputes missing values and one-hot encodes categorical features.
- Saves sparse feature matrices, labels, fitted preprocessors,
  feature names, and a summary report.

Run from the project root:
    .venv Python executable + src/prepare_model_data.py
"""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.sparse import save_npz
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# --------------------------------------------------
# 1. Paths and configuration
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent

PROCESSED_DIR = ROOT / "data" / "processed"
MODEL_DATA_DIR = PROCESSED_DIR / "model_data"
TABLES_DIR = ROOT / "results" / "tables"

TEST_RAW_PATH = PROCESSED_DIR / "common_test_raw.csv"
TEST_USERS_PATH = PROCESSED_DIR / "common_test_users.csv"

TARGET = "Is Account Takeover"
USER_ID = "User ID"
TIMESTAMP = "Login Timestamp"

DATASETS = [
    ("train_current_user_history.csv", "current_user_history"),
    ("train_random_undersampling.csv", "random_undersampling"),
    ("train_stratified_random.csv", "stratified_random"),
    ("train_user_level.csv", "user_level"),
]

NUMERIC_FEATURES = [
    "Round-Trip Time [ms]",
    "Login Hour",
    "Login Day of Week",
    "Login Month",
    "Is Weekend",
    "RTT Missing",
]

CATEGORICAL_FEATURES = [
    "Country",
    "Browser Name and Version",
    "OS Name and Version",
    "Device Type",
]

FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES


# --------------------------------------------------
# 2. Helper functions
# --------------------------------------------------

def normalize_target(series):
    """Convert Boolean or 0/1 target labels to integer values."""
    values = series.astype(str).str.strip().str.lower()

    mapping = {
        "true": 1,
        "false": 0,
        "1": 1,
        "0": 0,
    }

    unknown = sorted(set(values.unique()) - set(mapping))

    if unknown:
        raise ValueError(
            f"Unexpected target values: {unknown}"
        )

    return values.map(mapping).astype("int8")


def engineer_features(data):
    """Create consistent model features from raw login records."""
    data = data.copy()

    if TIMESTAMP not in data.columns:
        raise ValueError(f"Missing required column: {TIMESTAMP}")

    # Parse timestamps as UTC and derive time features.
    timestamp = pd.to_datetime(
        data[TIMESTAMP],
        errors="coerce",
        utc=True,
    )

    data["Login Hour"] = timestamp.dt.hour

    # Corrected pandas property: day_of_week
    data["Login Day of Week"] = timestamp.dt.day_of_week

    data["Login Month"] = timestamp.dt.month

    # Corrected pandas property: day_of_week
    data["Is Weekend"] = (
        timestamp.dt.day_of_week >= 5
    ).astype("float64")

    # Record whether RTT was missing before imputation.
    rtt = pd.to_numeric(
        data["Round-Trip Time [ms]"],
        errors="coerce",
    )

    data["Round-Trip Time [ms]"] = rtt
    data["RTT Missing"] = rtt.isna().astype("int8")

    # Convert categorical values to strings consistently.
    for column in CATEGORICAL_FEATURES:
        if column not in data.columns:
            data[column] = "Unknown"

        data[column] = (
            data[column]
            .where(data[column].notna(), "Unknown")
            .astype(str)
        )

    # Ensure numeric columns have numeric data types.
    for column in NUMERIC_FEATURES:
        if column not in data.columns:
            data[column] = np.nan

        data[column] = pd.to_numeric(
            data[column],
            errors="coerce",
        )

    return data[FEATURE_COLUMNS].copy()


def create_preprocessor():
    """Build a preprocessing pipeline fitted separately per method."""

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical_pipeline = Pipeline([
        (
            "imputer",
            SimpleImputer(
                strategy="constant",
                fill_value="Unknown",
            ),
        ),
        (
            "encoder",
            OneHotEncoder(
                handle_unknown="ignore",
                min_frequency=10,
                sparse_output=True,
                dtype=np.float32,
            ),
        ),
    ])

    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, NUMERIC_FEATURES),
            (
                "categorical",
                categorical_pipeline,
                CATEGORICAL_FEATURES,
            ),
        ],
        remainder="drop",
        sparse_threshold=1.0,
    )


# --------------------------------------------------
# 3. Main processing
# --------------------------------------------------

def main():
    print("=" * 70)
    print("RBA MODEL DATA PREPARATION")
    print("=" * 70)

    MODEL_DATA_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    if not TEST_RAW_PATH.exists():
        raise FileNotFoundError(
            f"Common test data not found: {TEST_RAW_PATH}"
        )

    if not TEST_USERS_PATH.exists():
        raise FileNotFoundError(
            f"Common test user list not found: {TEST_USERS_PATH}"
        )

    # Read the common test cohort once.
    test_raw = pd.read_csv(
        TEST_RAW_PATH,
        low_memory=False,
    )

    test_user_list = pd.read_csv(TEST_USERS_PATH)

    if USER_ID not in test_raw.columns:
        raise ValueError(
            f"'{USER_ID}' missing from common test data."
        )

    if TARGET not in test_raw.columns:
        raise ValueError(
            f"'{TARGET}' missing from common test data."
        )

    reserved_users = set(
        test_user_list[USER_ID].dropna().tolist()
    )

    # Check that the common test data contains only reserved users.
    unexpected_users = (
        set(test_raw[USER_ID].dropna().tolist())
        - reserved_users
    )

    if unexpected_users:
        raise RuntimeError(
            "The common test CSV contains users absent from "
            "the reserved test-user list."
        )

    y_test = normalize_target(test_raw[TARGET])
    X_test_raw = engineer_features(test_raw)

    # Save the common target labels once.
    y_test_path = MODEL_DATA_DIR / "y_test_common.csv"

    pd.DataFrame({TARGET: y_test}).to_csv(
        y_test_path,
        index=False,
    )

    print(f"\nCommon test rows: {len(test_raw):,}")
    print(f"Reserved test users: {len(reserved_users):,}")
    print(f"Test normal records: {(y_test == 0).sum():,}")
    print(f"Test takeover records: {(y_test == 1).sum():,}")

    print(
        "\nNote: Is Attack IP is excluded initially because its "
        "availability at decision time must be established."
    )

    summaries = []

    # Process each training dataset independently.
    for input_name, method_key in DATASETS:
        print("\n" + "-" * 70)
        print(f"Processing: {method_key}")

        input_path = PROCESSED_DIR / input_name

        if not input_path.exists():
            raise FileNotFoundError(
                f"Training file not found: {input_path}"
            )

        train_raw = pd.read_csv(
            input_path,
            low_memory=False,
        )

        if USER_ID not in train_raw.columns:
            raise ValueError(
                f"'{USER_ID}' missing from {input_name}"
            )

        # Enforce user-level separation again.
        overlap = (
            set(train_raw[USER_ID].dropna().tolist())
            & reserved_users
        )

        if overlap:
            raise RuntimeError(
                f"Data leakage: {len(overlap)} test users found "
                f"in {input_name}."
            )

        y_train = normalize_target(train_raw[TARGET])
        X_train_raw = engineer_features(train_raw)

        # Fit a separate preprocessor for each sampling method.
        preprocessor = create_preprocessor()

        # Fit only on training data; transform test data afterwards.
        X_train = preprocessor.fit_transform(X_train_raw)
        X_test = preprocessor.transform(X_test_raw)

        # Ensure sparse matrices for memory-efficient storage.
        if not hasattr(X_train, "tocsr"):
            from scipy.sparse import csr_matrix
            X_train = csr_matrix(X_train)

        if not hasattr(X_test, "tocsr"):
            from scipy.sparse import csr_matrix
            X_test = csr_matrix(X_test)

        X_train = X_train.tocsr().astype(np.float32)
        X_test = X_test.tocsr().astype(np.float32)

        # Save feature matrices.
        save_npz(
            MODEL_DATA_DIR / f"X_train_{method_key}.npz",
            X_train,
        )

        save_npz(
            MODEL_DATA_DIR / f"X_test_{method_key}.npz",
            X_test,
        )

        # Save labels.
        pd.DataFrame({TARGET: y_train}).to_csv(
            MODEL_DATA_DIR / f"y_train_{method_key}.csv",
            index=False,
        )

        # Save fitted preprocessing pipeline.
        joblib.dump(
            preprocessor,
            MODEL_DATA_DIR / f"preprocessor_{method_key}.joblib",
        )

        # Save transformed feature names.
        feature_names = preprocessor.get_feature_names_out()

        pd.DataFrame({
            "Feature": feature_names
        }).to_csv(
            MODEL_DATA_DIR / f"features_{method_key}.csv",
            index=False,
        )

        summary = {
            "Sampling Method": method_key,
            "Training Rows": int(X_train.shape[0]),
            "Training Features": int(X_train.shape[1]),
            "Test Rows": int(X_test.shape[0]),
            "Test Features": int(X_test.shape[1]),
            "Normal Training Records": int((y_train == 0).sum()),
            "Takeover Training Records": int((y_train == 1).sum()),
            "Normal Test Records": int((y_test == 0).sum()),
            "Takeover Test Records": int((y_test == 1).sum()),
            "Test User Overlap": len(overlap),
            "Training Matrix Nonzero Values": int(X_train.nnz),
            "Test Matrix Nonzero Values": int(X_test.nnz),
        }

        summaries.append(summary)

        print(f"Training matrix shape: {X_train.shape}")
        print(f"Test matrix shape: {X_test.shape}")
        print(f"Training takeover records: {(y_train == 1).sum():,}")
        print(f"Test takeover records: {(y_test == 1).sum():,}")
        print(f"Test-user overlap: {len(overlap)}")
        print("Saved matrices, labels, features, and preprocessor.")

    # --------------------------------------------------
    # 4. Save final summary
    # --------------------------------------------------

    summary_df = pd.DataFrame(summaries)

    summary_csv = TABLES_DIR / "model_data_preparation_summary.csv"
    summary_json = TABLES_DIR / "model_data_preparation_summary.json"

    summary_df.to_csv(summary_csv, index=False)

    with open(summary_json, "w", encoding="utf-8") as file:
        json.dump(summaries, file, indent=4)

    print("\n" + "=" * 70)
    print("MODEL DATA PREPARATION SUMMARY")
    print("=" * 70)

    print(
        summary_df[
            [
                "Sampling Method",
                "Training Rows",
                "Training Features",
                "Test Rows",
                "Test Features",
                "Takeover Training Records",
                "Takeover Test Records",
                "Test User Overlap",
            ]
        ].to_string(index=False)
    )

    print("\nOutput folder:", MODEL_DATA_DIR)
    print("Summary CSV:", summary_csv)
    print("Summary JSON:", summary_json)

    print("\nIMPORTANT:")
    print("- Preprocessing was fitted on training data only.")
    print("- The same reserved test cohort was used for every method.")
    print("- Test users were checked against each training dataset.")
    print("- Do not fit a new encoder on the test data.")
    print("=" * 70)


if __name__ == "__main__":
    main()
