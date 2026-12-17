
from pathlib import Path
from zipfile import ZipFile
from io import TextIOWrapper
import json

import numpy as np
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent.parent

ZIP_FILE = PROJECT_DIR / "data" / "original" / "archive.zip"
OUTPUT_DIR = PROJECT_DIR / "data" / "samples"
TABLE_DIR = PROJECT_DIR / "results" / "tables"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
TABLE_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "random_undersampling_sample.csv"
SUMMARY_FILE = TABLE_DIR / "random_undersampling_summary.json"

CHUNK_SIZE = 200_000
RANDOM_STATE = 42
TARGET = "Is Account Takeover"
KEY_COLUMN = "_sampling_random_key"


def open_dataset(zip_file):
    """Open the CSV stored inside the ZIP archive."""
    archive = ZipFile(zip_file)

    csv_files = [
        name for name in archive.namelist()
        if name.lower().endswith("rba-dataset.csv")
    ]

    if len(csv_files) != 1:
        archive.close()
        raise ValueError(
            "Expected exactly one rba-dataset.csv file "
            f"inside the ZIP. Found: {csv_files}"
        )

    text_stream = TextIOWrapper(
        archive.open(csv_files[0]),
        encoding="utf-8"
    )

    return archive, text_stream


def convert_target(series):
    """Convert the target column to numeric binary labels."""
    values = series.astype(str).str.strip().str.lower()

    labels = values.map({
        "true": 1,
        "false": 0,
        "1": 1,
        "0": 0
    })

    if labels.isna().any():
        invalid_values = values[labels.isna()].unique()[:10]
        raise ValueError(
            f"Unexpected target values: {invalid_values}"
        )

    return labels.astype("int8")


def count_target_records():
    """First pass: count normal and takeover records."""
    counts = {0: 0, 1: 0}

    archive, stream = open_dataset(ZIP_FILE)

    try:
        reader = pd.read_csv(
            stream,
            usecols=[TARGET],
            chunksize=CHUNK_SIZE
        )

        for chunk_number, chunk in enumerate(reader, start=1):
            labels = convert_target(chunk[TARGET])
            values = labels.value_counts()

            counts[0] += int(values.get(0, 0))
            counts[1] += int(values.get(1, 0))

            if chunk_number % 10 == 0:
                print(
                    f"Counting pass: processed "
                    f"{chunk_number * CHUNK_SIZE:,} rows approximately"
                )
    finally:
        stream.close()
        archive.close()

    if counts[1] == 0:
        raise ValueError("No takeover records were found.")

    return counts


def create_sample(number_of_normal_records):
    """
    Second pass: keep all takeover records and use
    random-priority sampling for the normal records.
    """
    rng = np.random.default_rng(RANDOM_STATE)

    positive_parts = []
    selected_normal = pd.DataFrame()
    processed_rows = 0

    archive, stream = open_dataset(ZIP_FILE)

    try:
        reader = pd.read_csv(stream, chunksize=CHUNK_SIZE)

        for chunk_number, chunk in enumerate(reader, start=1):
            processed_rows += len(chunk)

            labels = convert_target(chunk[TARGET])

            # Retain every takeover record.
            positive_part = chunk.loc[labels == 1].copy()

            if not positive_part.empty:
                positive_parts.append(positive_part)

            # Generate random priorities for normal records.
            normal_part = chunk.loc[labels == 0].copy()

            if normal_part.empty:
                continue

            normal_part[KEY_COLUMN] = rng.random(len(normal_part))

            # Keep only the best candidates from this chunk.
            if len(normal_part) > number_of_normal_records:
                positions = np.argpartition(
                    normal_part[KEY_COLUMN].to_numpy(),
                    number_of_normal_records - 1
                )[:number_of_normal_records]

                normal_part = normal_part.iloc[positions]

            # Combine candidates from this chunk with previous ones.
            candidates = pd.concat(
                [selected_normal, normal_part],
                ignore_index=True
            )

            # Retain the globally lowest random priorities.
            if len(candidates) > number_of_normal_records:
                positions = np.argpartition(
                    candidates[KEY_COLUMN].to_numpy(),
                    number_of_normal_records - 1
                )[:number_of_normal_records]

                candidates = candidates.iloc[positions]

            selected_normal = candidates.reset_index(drop=True)

            if chunk_number % 10 == 0:
                print(
                    f"Sampling pass: processed "
                    f"{processed_rows:,} rows"
                )
    finally:
        stream.close()
        archive.close()

    if not positive_parts:
        raise ValueError("No takeover records were collected.")

    positive_df = pd.concat(positive_parts, ignore_index=True)

    if len(selected_normal) != number_of_normal_records:
        raise ValueError(
            "Could not select the requested number of normal records."
        )

    selected_normal = selected_normal.drop(columns=[KEY_COLUMN])

    # Combine and shuffle the sampled records.
    sampled_df = pd.concat(
        [positive_df, selected_normal],
        ignore_index=True
    )

    sampled_df = sampled_df.sample(
        frac=1,
        random_state=RANDOM_STATE
    ).reset_index(drop=True)

    return sampled_df


def main():
    if not ZIP_FILE.exists():
        raise FileNotFoundError(
            f"Original ZIP file not found: {ZIP_FILE}"
        )

    print("RANDOM UNDERSAMPLING FROM ORIGINAL DATASET")
    print("=" * 55)
    print("Input:", ZIP_FILE)
    print("\nFirst pass: counting target classes...")

    original_counts = count_target_records()

    print("\nOriginal dataset counts:")
    print("Normal records:", f"{original_counts[0]:,}")
    print("Takeover records:", f"{original_counts[1]:,}")
    print(
        "Original takeover percentage:",
        round(
            original_counts[1]
            / sum(original_counts.values()) * 100,
            6
        ),
        "%"
    )

    print("\nSecond pass: selecting records...")

    sampled_df = create_sample(original_counts[1])

    sampled_df.to_csv(OUTPUT_FILE, index=False)

    sampled_counts = convert_target(
        sampled_df[TARGET]
    ).value_counts()

    normal_count = int(sampled_counts.get(0, 0))
    takeover_count = int(sampled_counts.get(1, 0))

    summary = {
        "sampling_method": "Random Undersampling",
        "source": str(ZIP_FILE),
        "random_state": RANDOM_STATE,
        "chunk_size": CHUNK_SIZE,
        "original_rows": int(sum(original_counts.values())),
        "original_normal_records": int(original_counts[0]),
        "original_takeover_records": int(original_counts[1]),
        "sampled_rows": int(len(sampled_df)),
        "sampled_normal_records": normal_count,
        "sampled_takeover_records": takeover_count,
        "sampled_takeover_percentage": round(
            takeover_count / len(sampled_df) * 100, 4
        ),
        "distinct_users": int(sampled_df["User ID"].nunique()),
        "output_file": str(OUTPUT_FILE)
    }

    with open(SUMMARY_FILE, "w", encoding="utf-8") as file:
        json.dump(summary, file, indent=4)

    print("\nRANDOM UNDERSAMPLING COMPLETED")
    print("=" * 55)
    print("Sampled rows:", len(sampled_df))
    print("Normal records:", normal_count)
    print("Takeover records:", takeover_count)
    print("Distinct users:", sampled_df["User ID"].nunique())
    print("Output file:", OUTPUT_FILE)
    print("Summary file:", SUMMARY_FILE)


if __name__ == "__main__":
    main()
