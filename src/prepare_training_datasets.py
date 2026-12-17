
"""
Prepare leakage-free training datasets for all four sampling methods.

The script:
1. Reads the four existing sampling datasets.
2. Reads the common test user list.
3. Removes all test users from each training dataset.
4. Saves the four filtered training datasets.
5. Validates and reports class counts and user overlap.

Run from the project root:
    .\.venv\Scripts\python.exe src\prepare_training_datasets.py
"""

import json
from pathlib import Path

import pandas as pd


# --------------------------------------------------
# Paths
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

SAMPLES_DIR = PROJECT_ROOT / "data" / "samples"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
TABLES_DIR = PROJECT_ROOT / "results" / "tables"

TEST_USERS_PATH = PROCESSED_DIR / "common_test_users.csv"
REPORT_CSV_PATH = TABLES_DIR / "training_dataset_summary.csv"
REPORT_JSON_PATH = TABLES_DIR / "training_dataset_summary.json"

USER_COLUMN = "User ID"
TARGET_COLUMN = "Is Account Takeover"

# Original sample path, training output path, and display name.
DATASETS = [
    (
        "current_user_history_sample.csv",
        "train_current_user_history.csv",
        "Current User-History Sampling",
    ),
    (
        "random_undersampling_sample.csv",
        "train_random_undersampling.csv",
        "Random Undersampling",
    ),
    (
        "stratified_random_sample.csv",
        "train_stratified_random.csv",
        "Stratified Sampling with Minority Preservation",
    ),
    (
        "user_level_sample.csv",
        "train_user_level.csv",
        "User-Level Sampling",
    ),
]


def normalize_target(series):
    """Convert target labels to consistent Boolean values."""
    values = (
        series.astype(str)
        .str.strip()
        .str.lower()
    )

    valid_values = {"true", "false", "1", "0"}

    unexpected = sorted(set(values.unique()) - valid_values)

    if unexpected:
        raise ValueError(
            f"Unexpected target labels found: {unexpected}"
        )

    return values.isin({"true", "1"})


def main():
    print("=" * 70)
    print("PREPARING TRAINING DATASETS")
    print("=" * 70)

    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    # --------------------------------------------------
    # Step 1: Read common test users
    # --------------------------------------------------

    if not TEST_USERS_PATH.exists():
        raise FileNotFoundError(
            f"Test user list not found: {TEST_USERS_PATH}\n"
            "Run create_common_split.py first."
        )

    test_users_df = pd.read_csv(TEST_USERS_PATH)

    if USER_COLUMN not in test_users_df.columns:
        raise ValueError(
            f"'{USER_COLUMN}' column is missing from the test user list."
        )

    test_users = set(
        test_users_df[USER_COLUMN].dropna().tolist()
    )

    print(f"\nTest users reserved: {len(test_users):,}")

    if not test_users:
        raise ValueError("The common test user list is empty.")

    # --------------------------------------------------
    # Step 2: Filter each sampling dataset
    # --------------------------------------------------

    summaries = []

    for input_name, output_name, method_name in DATASETS:
        input_path = SAMPLES_DIR / input_name
        output_path = PROCESSED_DIR / output_name

        print(f"\n{'-' * 70}")
        print(f"Sampling method: {method_name}")
        print(f"Input: {input_name}")

        if not input_path.exists():
            print("STATUS: SKIPPED - input file not found")
            summaries.append({
                "Sampling Method": method_name,
                "Status": "SKIPPED - input file not found",
                "Input Rows": None,
                "Training Rows": None,
                "Distinct Users": None,
                "Normal Records": None,
                "Takeover Records": None,
                "Takeover Percentage": None,
                "Test User Overlap": None,
            })
            continue

        data = pd.read_csv(input_path, low_memory=False)

        required_columns = {USER_COLUMN, TARGET_COLUMN}
        missing_columns = required_columns - set(data.columns)

        if missing_columns:
            raise ValueError(
                f"{input_name} is missing required columns: "
                f"{sorted(missing_columns)}"
            )

        input_rows = len(data)

        # Normalize target temporarily for reliable counting.
        positive_mask = normalize_target(data[TARGET_COLUMN])

        # Remove all rows belonging to any reserved test user.
        training_data = data[
            ~data[USER_COLUMN].isin(test_users)
        ].copy()

        # Validate no test user remains.
        training_users = set(
            training_data[USER_COLUMN].dropna().tolist()
        )
        overlap = training_users.intersection(test_users)

        if overlap:
            raise RuntimeError(
                f"Data leakage detected in {method_name}: "
                f"{len(overlap)} test users remain in training data."
            )

        # Count classes after filtering.
        training_positive_mask = normalize_target(
            training_data[TARGET_COLUMN]
        )

        takeover_count = int(training_positive_mask.sum())
        normal_count = len(training_data) - takeover_count
        training_rows = len(training_data)

        takeover_percentage = (
            100 * takeover_count / training_rows
            if training_rows else 0.0
        )

        # Save the filtered dataset.
        training_data.to_csv(output_path, index=False)

        status = "PASS"

        if training_rows == 0:
            status = "WARNING - no training rows"
        elif takeover_count == 0:
            status = "WARNING - no takeover records"

        summary = {
            "Sampling Method": method_name,
            "Status": status,
            "Input Rows": input_rows,
            "Training Rows": training_rows,
            "Distinct Users": len(training_users),
            "Normal Records": normal_count,
            "Takeover Records": takeover_count,
            "Takeover Percentage": round(takeover_percentage, 6),
            "Test User Overlap": len(overlap),
            "Output File": str(output_path),
        }

        summaries.append(summary)

        print(f"Input rows: {input_rows:,}")
        print(f"Training rows after exclusion: {training_rows:,}")
        print(f"Distinct training users: {len(training_users):,}")
        print(f"Normal records: {normal_count:,}")
        print(f"Takeover records: {takeover_count:,}")
        print(f"Takeover percentage: {takeover_percentage:.6f}%")
        print(f"Test-user overlap: {len(overlap)}")
        print(f"Status: {status}")
        print(f"Saved: {output_path}")

    # --------------------------------------------------
    # Step 3: Save summary reports
    # --------------------------------------------------

    summary_df = pd.DataFrame(summaries)

    summary_df.to_csv(REPORT_CSV_PATH, index=False)

    with open(REPORT_JSON_PATH, "w", encoding="utf-8") as file:
        json.dump(
            summaries,
            file,
            indent=4,
            default=str
        )

    print("\n" + "=" * 70)
    print("TRAINING DATASET SUMMARY")
    print("=" * 70)

    display_columns = [
        "Sampling Method",
        "Status",
        "Input Rows",
        "Training Rows",
        "Distinct Users",
        "Normal Records",
        "Takeover Records",
        "Test User Overlap",
    ]

    print(
        summary_df[display_columns].to_string(index=False)
    )

    print("\nReports saved:")
    print(REPORT_CSV_PATH)
    print(REPORT_JSON_PATH)

    print("\nIMPORTANT:")
    print("A zero test-user overlap confirms user separation for these files.")
    print("The training datasets still require preprocessing and feature")
    print("selection before they can be used to train the models.")
    print("=" * 70)


if __name__ == "__main__":
    main()
