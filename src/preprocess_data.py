
from pathlib import Path
import json
import pandas as pd

# Project paths
PROJECT_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = (
    PROJECT_DIR / "data" / "samples"
    / "current_user_history_sample.csv"
)

OUTPUT_DIR = PROJECT_DIR / "data" / "processed"
TABLE_DIR = PROJECT_DIR / "results" / "tables"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
TABLE_DIR.mkdir(parents=True, exist_ok=True)


def load_dataset(file_path):
    """Load the sampled login dataset."""
    df = pd.read_csv(file_path)

    print("Dataset loaded successfully.")
    print("Original shape:", df.shape)

    return df


def preprocess_dataset(df):
    """Clean data and create time-based features."""

    df = df.copy()

    # 1. Convert timestamp to datetime
    df["Login Timestamp"] = pd.to_datetime(
        df["Login Timestamp"],
        errors="coerce",
        utc=True
    )

    invalid_timestamps = int(df["Login Timestamp"].isna().sum())

    # 2. Create time-based features
    df["Login Hour"] = df["Login Timestamp"].dt.hour
    df["Login Day of Week"] = df["Login Timestamp"].dt.dayofweek
    df["Login Month"] = df["Login Timestamp"].dt.month
    df["Is Weekend"] = (
        df["Login Day of Week"].isin([5, 6])
    ).astype("int8")

    # 3. Remove columns not used as model predictors
    columns_to_drop = [
        "index",
        "Login Timestamp",
        "User Agent String",
        "Login Successful",
        "User Group"
    ]

    # Keep only columns that actually exist
    columns_to_drop = [
        col for col in columns_to_drop if col in df.columns
    ]

    df = df.drop(columns=columns_to_drop)

    # 4. Handle missing categorical values
    categorical_columns = [
        "Country",
        "Region",
        "City",
        "Browser Name and Version",
        "OS Name and Version",
        "Device Type"
    ]

    for col in categorical_columns:
        if col in df.columns:
            df[col] = (
                df[col]
                .fillna("Unknown")
                .astype(str)
                .replace({"": "Unknown"})
            )

    # 5. Handle missing numerical values
    # RTT is missing in most records, so preserve missingness
    # and create a flag before filling the value.
    if "Round-Trip Time [ms]" in df.columns:
        df["RTT Missing"] = (
            df["Round-Trip Time [ms]"].isna()
        ).astype("int8")

        df["Round-Trip Time [ms]"] = (
            df["Round-Trip Time [ms]"]
            .fillna(df["Round-Trip Time [ms]"].median())
        )

    # 6. Ensure target is represented as 0 and 1
    target_column = "Is Account Takeover"

    if target_column not in df.columns:
        raise ValueError(
            f"Target column '{target_column}' was not found."
        )

    df[target_column] = df[target_column].map({
        True: 1,
        False: 0,
        "True": 1,
        "False": 0,
        1: 1,
        0: 0
    })

    if df[target_column].isna().any():
        raise ValueError(
            "The target contains missing or unrecognized values."
        )

    # 7. Save preprocessing information
    preprocessing_summary = {
        "original_rows": int(len(df)),
        "invalid_timestamps": invalid_timestamps,
        "missing_values_after_preprocessing": {
            col: int(count)
            for col, count in df.isna().sum().items()
            if count > 0
        },
        "target_distribution": {
            str(key): int(value)
            for key, value in
            df[target_column].value_counts().sort_index().items()
        },
        "final_rows": int(len(df)),
        "final_columns": int(len(df.columns))
    }

    return df, preprocessing_summary


def main():
    df = load_dataset(INPUT_FILE)

    processed_df, summary = preprocess_dataset(df)

    # Save processed dataset
    output_file = OUTPUT_DIR / "rba_preprocessed_dataset.csv"
    processed_df.to_csv(output_file, index=False)

    # Save a column-level missing-value report
    missing_report = pd.DataFrame({
        "Column": processed_df.columns,
        "Missing Count": [
            int(processed_df[col].isna().sum())
            for col in processed_df.columns
        ],
        "Missing Percentage": [
            round(
                processed_df[col].isna().mean() * 100, 2
            )
            for col in processed_df.columns
        ]
    })

    missing_report.to_csv(
        TABLE_DIR / "preprocessed_missing_values.csv",
        index=False
    )

    # Save preprocessing summary
    with open(
        TABLE_DIR / "preprocessing_summary.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(summary, file, indent=4)

    print("\nPREPROCESSING COMPLETED")
    print("-" * 45)
    print("Processed shape:", processed_df.shape)
    print("Output file:", output_file)
    print("\nTarget distribution:")
    print(
        processed_df["Is Account Takeover"]
        .value_counts()
        .sort_index()
        .rename(index={0: "Normal", 1: "Account Takeover"})
    )

    print("\nMissing values after preprocessing:")
    print(processed_df.isna().sum())

    print("\nReports saved in:", TABLE_DIR)


if __name__ == "__main__":
    main()
