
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

OUTPUT_FILE = OUTPUT_DIR / "stratified_random_sample.csv"
SUMMARY_FILE = TABLE_DIR / "stratified_random_sampling_summary.json"

CHUNK_SIZE = 200_000
SAMPLE_SIZE = 200_000
RANDOM_STATE = 42

TARGET = "Is Account Takeover"
KEY_COLUMN = "_sampling_random_key"


def open_dataset():
    archive = ZipFile(ZIP_FILE)

    csv_files = [
        name for name in archive.namelist()
        if name.lower().endswith("rba-dataset.csv")
    ]

    if len(csv_files) != 1:
        archive.close()
        raise ValueError(
            "Expected exactly one rba-dataset.csv inside the ZIP. "
            f"Found: {csv_files}"
        )

    stream = TextIOWrapper(
        archive.open(csv_files[0]),
        encoding="utf-8"
    )

    return archive, stream


def convert_target(series):
    values = series.astype(str).str.strip().str.lower()

    labels = values.map({
        "true": 1,
        "false": 0,
        "1": 1,
        "0": 0
    })

    if labels.isna().any():
        raise ValueError(
            f"Unexpected target values: {values[labels.isna()].unique()[:10]}"
        )

    return labels.astype("int8")


def count_classes():
    counts = {0: 0, 1: 0}

    archive, stream = open_dataset()

    try:
        for chunk_number, chunk in enumerate(
            pd.read_csv(
                stream,
                usecols=[TARGET],
                chunksize=CHUNK_SIZE
            ),
            start=1
        ):
            labels = convert_target(chunk[TARGET])
            values = labels.value_counts()

            counts[0] += int(values.get(0, 0))
            counts[1] += int(values.get(1, 0))

            if chunk_number % 10 == 0:
                print(
                    f"Counting: {chunk_number * CHUNK_SIZE:,} rows approximately"
                )
    finally:
        stream.close()
        archive.close()

    return counts


def create_stratified_sample(normal_sample_size):
    """
    Select a simple random sample of normal records while retaining
    every takeover record. Random priorities provide a bounded-memory
    sampling approach across chunks.
    """
    rng = np.random.default_rng(RANDOM_STATE)

    positive_parts = []
    selected_normal = pd.DataFrame()
    processed_rows = 0

    archive, stream = open_dataset()

    try:
        for chunk_number, chunk in enumerate(
            pd.read_csv(stream, chunksize=CHUNK_SIZE),
            start=1
        ):
            processed_rows += len(chunk)
            labels = convert_target(chunk[TARGET])

            positives = chunk.loc[labels == 1].copy()

            if not positives.empty:
                positive_parts.append(positives)

            normal = chunk.loc[labels == 0].copy()

            if normal.empty:
                continue

            normal[KEY_COLUMN] = rng.random(len(normal))

            if len(normal) > normal_sample_size:
                positions = np.argpartition(
                    normal[KEY_COLUMN].to_numpy(),
                    normal_sample_size - 1
                )[:normal_sample_size]

                normal = normal.iloc[positions]

            candidates = pd.concat(
                [selected_normal, normal],
                ignore_index=True
            )

            if len(candidates) > normal_sample_size:
                positions = np.argpartition(
                    candidates[KEY_COLUMN].to_numpy(),
                    normal_sample_size - 1
                )[:normal_sample_size]

                candidates = candidates.iloc[positions]

            selected_normal = candidates.reset_index(drop=True)

            if chunk_number % 10 == 0:
                print(
                    f"Sampling: processed {processed_rows:,} rows"
                )
    finally:
        stream.close()
        archive.close()

    if not positive_parts:
        raise ValueError("No takeover records found.")

    positive_df = pd.concat(positive_parts, ignore_index=True)

    if len(selected_normal) != normal_sample_size:
        raise ValueError(
            "The requested number of normal records was not selected."
        )

    selected_normal = selected_normal.drop(columns=[KEY_COLUMN])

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
        raise FileNotFoundError(f"ZIP file not found: {ZIP_FILE}")

    print("STRATIFIED RANDOM SAMPLING FROM ORIGINAL DATASET")
    print("=" * 55)

    original_counts = count_classes()
    total_original = sum(original_counts.values())

    print("\nOriginal records:", f"{total_original:,}")
    print("Normal records:", f"{original_counts[0]:,}")
    print("Takeover records:", f"{original_counts[1]:,}")

    if SAMPLE_SIZE >= total_original:
        raise ValueError(
            "SAMPLE_SIZE must be smaller than the original dataset."
        )

    # Calculate the expected class proportions.
    positive_rate = original_counts[1] / total_original

    # Use the original positive rate to determine the target sample counts.
    positive_sample_size = round(SAMPLE_SIZE * positive_rate)
    positive_sample_size = min(
        positive_sample_size,
        original_counts[1]
    )

    # Preserve all positive records if the proportional sample
    # would otherwise contain too few to be useful.
    positive_sample_size = original_counts[1]

    normal_sample_size = SAMPLE_SIZE - positive_sample_size

    print("\nRequested total sample size:", f"{SAMPLE_SIZE:,}")
    print("Takeover records to retain:", positive_sample_size)
    print("Normal records to sample:", f"{normal_sample_size:,}")

    sampled_df = create_stratified_sample(normal_sample_size)

    sampled_df.to_csv(OUTPUT_FILE, index=False)

    labels = convert_target(sampled_df[TARGET])
    counts = labels.value_counts()

    actual_normal = int(counts.get(0, 0))
    actual_takeover = int(counts.get(1, 0))

    summary = {
        "sampling_method": "Stratified Random Sampling",
        "source": str(ZIP_FILE),
        "random_state": RANDOM_STATE,
        "requested_sample_size": SAMPLE_SIZE,
        "original_rows": int(total_original),
        "original_normal_records": int(original_counts[0]),
        "original_takeover_records": int(original_counts[1]),
        "sampled_rows": int(len(sampled_df)),
        "sampled_normal_records": actual_normal,
        "sampled_takeover_records": actual_takeover,
        "sampled_takeover_percentage": round(
            actual_takeover / len(sampled_df) * 100, 6
        ),
        "distinct_users": int(sampled_df["User ID"].nunique()),
        "output_file": str(OUTPUT_FILE)
    }

    with open(SUMMARY_FILE, "w", encoding="utf-8") as file:
        json.dump(summary, file, indent=4)

    print("\nSTRATIFIED SAMPLING COMPLETED")
    print("=" * 55)
    print("Sampled rows:", len(sampled_df))
    print("Normal records:", actual_normal)
    print("Takeover records:", actual_takeover)
    print(
        "Takeover percentage:",
        round(actual_takeover / len(sampled_df) * 100, 6),
        "%"
    )
    print("Distinct users:", sampled_df["User ID"].nunique())
    print("Sample file:", OUTPUT_FILE)
    print("Summary file:", SUMMARY_FILE)


if __name__ == "__main__":
    main()
