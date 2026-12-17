
"""
RBA Project: Descriptive Statistics

Analyzes:
1. Original dataset inside archive.zip
2. Current User-History Sampling
3. Random Undersampling
4. Stratified Sampling with Minority-Class Preservation
5. User-Level Sampling

Outputs are saved in results/tables/.

Run:
    .venv/Scripts/python.exe src/descriptive_statistics.py
"""

import json
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd


# --------------------------------------------------
# 1. Paths and configuration
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent

ORIGINAL_ZIP = ROOT / "data" / "original" / "archive.zip"
SAMPLES_DIR = ROOT / "data" / "samples"
TABLES_DIR = ROOT / "results" / "tables"

CHUNK_SIZE = 200_000
QUANTILE_SAMPLE_PER_CHUNK = 2_000
RANDOM_STATE = 42

TARGET = "Is Account Takeover"

SAMPLE_FILES = {
    "Current User-History Sampling":
        "current_user_history_sample.csv",

    "Random Undersampling":
        "random_undersampling_sample.csv",

    "Stratified + Minority Preservation":
        "stratified_random_sample.csv",

    "User-Level Sampling":
        "user_level_sample.csv",
}

NUMERIC_COLUMNS = [
    "Round-Trip Time [ms]",
]

CATEGORICAL_COLUMNS = [
    "Country",
    "Browser Name and Version",
    "OS Name and Version",
    "Device Type",
    "Login Successful",
    "Is Attack IP",
]


# --------------------------------------------------
# 2. Helper functions
# --------------------------------------------------

def convert_target(series):
    """Convert the target column to True/False values."""

    return (
        series.astype("string")
        .str.strip()
        .str.lower()
        .map({
            "true": True,
            "false": False,
            "1": True,
            "0": False,
        })
    )


def load_csv_chunks(file_path):
    """Read a CSV file in manageable chunks."""

    return pd.read_csv(
        file_path,
        chunksize=CHUNK_SIZE,
        low_memory=False,
    )


def find_original_csv(zip_path):
    """Find the CSV file stored inside the original ZIP."""

    if not zip_path.exists():
        raise FileNotFoundError(
            f"Original ZIP file not found: {zip_path}"
        )

    with zipfile.ZipFile(zip_path, "r") as archive:
        csv_files = [
            name for name in archive.namelist()
            if name.lower().endswith(".csv")
            and not name.startswith("__MACOSX/")
        ]

    if not csv_files:
        raise FileNotFoundError(
            "No CSV file was found inside the original ZIP."
        )

    if len(csv_files) > 1:
        print(
            "Multiple CSV files found. Using:",
            csv_files[0],
        )

    return csv_files[0]


# --------------------------------------------------
# 3. Process one dataset
# --------------------------------------------------

def analyze_dataset(dataset_name, chunk_iterator):
    """Calculate statistics without loading the full dataset."""

    total_rows = 0
    total_columns = 0
    unique_users = set()

    true_count = 0
    false_count = 0
    unknown_target_count = 0

    missing_counts = Counter()
    numeric_count = Counter()
    numeric_sum = Counter()
    numeric_sum_squares = Counter()
    numeric_min = {}
    numeric_max = {}

    categorical_counts = {
        column: Counter()
        for column in CATEGORICAL_COLUMNS
    }

    quantile_samples = {
        column: []
        for column in NUMERIC_COLUMNS
    }

    columns_found = set()

    for chunk_number, chunk in enumerate(chunk_iterator, start=1):
        rows = len(chunk)
        total_rows += rows
        total_columns = len(chunk.columns)
        columns_found.update(chunk.columns)

        # Missing values
        for column, count in chunk.isna().sum().items():
            missing_counts[column] += int(count)

        # Distinct user IDs
        if "User ID" in chunk.columns:
            unique_users.update(
                chunk["User ID"].dropna().unique().tolist()
            )

        # Target distribution
        if TARGET in chunk.columns:
            target = convert_target(chunk[TARGET])

            true_count += int((target == True).sum())
            false_count += int((target == False).sum())
            unknown_target_count += int(target.isna().sum())

        # Numeric statistics
        for column in NUMERIC_COLUMNS:
            if column not in chunk.columns:
                continue

            values = pd.to_numeric(
                chunk[column],
                errors="coerce",
            ).dropna()

            if values.empty:
                continue

            numeric_count[column] += len(values)
            numeric_sum[column] += float(values.sum())
            numeric_sum_squares[column] += float(
                np.square(values.to_numpy(dtype=np.float64)).sum()
            )

            current_min = float(values.min())
            current_max = float(values.max())

            numeric_min[column] = min(
                numeric_min.get(column, current_min),
                current_min,
            )

            numeric_max[column] = max(
                numeric_max.get(column, current_max),
                current_max,
            )

            # Approximate quantiles using a reproducible
            # sample from each chunk.
            sample_size = min(
                QUANTILE_SAMPLE_PER_CHUNK,
                len(values),
            )

            sampled_values = values.sample(
                n=sample_size,
                random_state=RANDOM_STATE + chunk_number,
            ).to_numpy()

            quantile_samples[column].append(sampled_values)

        # Categorical frequency counts
        for column in CATEGORICAL_COLUMNS:
            if column not in chunk.columns:
                continue

            values = (
                chunk[column]
                .astype("string")
                .fillna("Missing")
            )

            categorical_counts[column].update(
                values.value_counts().to_dict()
            )

        if chunk_number % 20 == 0:
            print(
                f"  {dataset_name}: processed "
                f"{total_rows:,} rows...",
                flush=True,
            )

    # --------------------------------------------------
    # Dataset summary
    # --------------------------------------------------

    takeover_rate = (
        true_count / total_rows * 100
        if total_rows else 0
    )

    summary = {
        "Dataset": dataset_name,
        "Rows": total_rows,
        "Columns": total_columns,
        "Distinct Users": len(unique_users),
        "Normal Logins": false_count,
        "Takeover Logins": true_count,
        "Unknown Target Records": unknown_target_count,
        "Takeover Percentage": takeover_rate,
        "Normal Percentage": (
            false_count / total_rows * 100
            if total_rows else 0
        ),
    }

    # --------------------------------------------------
    # Missing-value table
    # --------------------------------------------------

    missing_rows = []

    for column in sorted(columns_found):
        missing = missing_counts[column]

        missing_rows.append({
            "Dataset": dataset_name,
            "Column": column,
            "Missing Count": missing,
            "Total Rows": total_rows,
            "Missing Percentage": (
                missing / total_rows * 100
                if total_rows else 0
            ),
        })

    # --------------------------------------------------
    # Numeric descriptive statistics
    # --------------------------------------------------

    numeric_rows = []

    for column in NUMERIC_COLUMNS:
        count = numeric_count[column]

        if count == 0:
            continue

        mean = numeric_sum[column] / count

        # Population standard deviation, calculated from
        # running sums to avoid storing all values.
        variance = (
            numeric_sum_squares[column] / count
            - mean ** 2
        )

        std = np.sqrt(max(variance, 0))

        if quantile_samples[column]:
            values_for_quantiles = np.concatenate(
                quantile_samples[column]
            )

            q25, median, q75 = np.quantile(
                values_for_quantiles,
                [0.25, 0.50, 0.75],
            )
        else:
            q25 = median = q75 = np.nan

        numeric_rows.append({
            "Dataset": dataset_name,
            "Feature": column,
            "Count": count,
            "Mean": mean,
            "Standard Deviation": std,
            "Minimum": numeric_min[column],
            "25th Percentile (Approx.)": q25,
            "Median (Approx.)": median,
            "75th Percentile (Approx.)": q75,
            "Maximum": numeric_max[column],
        })

    # --------------------------------------------------
    # Categorical frequency table
    # --------------------------------------------------

    categorical_rows = []

    for column, counter in categorical_counts.items():
        denominator = sum(counter.values())

        for category, count in counter.most_common():
            categorical_rows.append({
                "Dataset": dataset_name,
                "Feature": column,
                "Category": str(category),
                "Count": int(count),
                "Percentage of Nonmissing Values": (
                    count / denominator * 100
                    if denominator else 0
                ),
            })

    return (
        summary,
        missing_rows,
        numeric_rows,
        categorical_rows,
    )


# --------------------------------------------------
# 4. Analyze original dataset
# --------------------------------------------------

def analyze_original_dataset():
    """Read the original ZIP CSV in chunks."""

    print("\nAnalyzing original dataset...")

    csv_name = find_original_csv(ORIGINAL_ZIP)

    print("CSV inside ZIP:", csv_name)

    with zipfile.ZipFile(ORIGINAL_ZIP, "r") as archive:
        with archive.open(csv_name) as csv_file:
            result = analyze_dataset(
                "Original Dataset",
                pd.read_csv(
                    csv_file,
                    chunksize=CHUNK_SIZE,
                    low_memory=False,
                ),
            )

    return result


# --------------------------------------------------
# 5. Analyze each sampling dataset
# --------------------------------------------------

def analyze_sample_dataset(dataset_name, filename):
    """Analyze a sampled CSV in chunks."""

    file_path = SAMPLES_DIR / filename

    if not file_path.exists():
        raise FileNotFoundError(
            f"Sample dataset not found: {file_path}"
        )

    print(f"\nAnalyzing {dataset_name}...")

    return analyze_dataset(
        dataset_name,
        load_csv_chunks(file_path),
    )


# --------------------------------------------------
# 6. Save results
# --------------------------------------------------

def main():
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    dataset_summaries = []
    missing_results = []
    numeric_results = []
    categorical_results = []

    # Analyze original dataset
    datasets_to_analyze = [
        (
            "Original Dataset",
            analyze_original_dataset,
        )
    ]

    # Add all four sampling methods
    for dataset_name, filename in SAMPLE_FILES.items():
        datasets_to_analyze.append(
            (
                dataset_name,
                lambda name=dataset_name, file=filename:
                    analyze_sample_dataset(name, file),
            )
        )

    for dataset_name, analyze_function in datasets_to_analyze:
        try:
            (
                summary,
                missing_rows,
                numeric_rows,
                categorical_rows,
            ) = analyze_function()

            dataset_summaries.append(summary)
            missing_results.extend(missing_rows)
            numeric_results.extend(numeric_rows)
            categorical_results.extend(categorical_rows)

            print(
                f"Completed: {dataset_name} | "
                f"Rows: {summary['Rows']:,} | "
                f"Takeovers: {summary['Takeover Logins']:,}"
            )

        except Exception as error:
            print(
                f"ERROR while analyzing {dataset_name}: {error}"
            )
            raise

    # Convert to DataFrames
    summary_df = pd.DataFrame(dataset_summaries)
    missing_df = pd.DataFrame(missing_results)
    numeric_df = pd.DataFrame(numeric_results)
    categorical_df = pd.DataFrame(categorical_results)

    # Save CSV tables
    summary_df.to_csv(
        TABLES_DIR / "descriptive_dataset_summary.csv",
        index=False,
    )

    missing_df.to_csv(
        TABLES_DIR / "descriptive_missing_values.csv",
        index=False,
    )

    numeric_df.to_csv(
        TABLES_DIR / "descriptive_numeric_statistics.csv",
        index=False,
    )

    categorical_df.to_csv(
        TABLES_DIR / "descriptive_categorical_frequencies.csv",
        index=False,
    )

    # Save machine-readable summary JSON
    with open(
        TABLES_DIR / "descriptive_statistics_summary.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            summary_df.to_dict(orient="records"),
            file,
            indent=4,
        )

    # Display important results
    print("\n" + "=" * 90)
    print("DESCRIPTIVE STATISTICS: DATASET COMPARISON")
    print("=" * 90)

    display_columns = [
        "Dataset",
        "Rows",
        "Distinct Users",
        "Normal Logins",
        "Takeover Logins",
        "Takeover Percentage",
    ]

    print(
        summary_df[display_columns].to_string(
            index=False,
            formatters={
                "Takeover Percentage": "{:.6f}%".format,
            },
        )
    )

    print("\nSaved tables:")
    print(TABLES_DIR / "descriptive_dataset_summary.csv")
    print(TABLES_DIR / "descriptive_missing_values.csv")
    print(TABLES_DIR / "descriptive_numeric_statistics.csv")
    print(TABLES_DIR / "descriptive_categorical_frequencies.csv")
    print(TABLES_DIR / "descriptive_statistics_summary.json")

    print("\nDescriptive statistics completed successfully.")


if __name__ == "__main__":
    main()
