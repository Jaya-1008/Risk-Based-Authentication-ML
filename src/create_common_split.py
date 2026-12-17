
"""
Create a common, user-separated test dataset directly from the original ZIP.

Test cohort:
- 20% of takeover-associated users, selected by user ID.
- Up to 10,000 randomly selected normal-only users.
- All login records belonging to the selected test users.

The script does not extract the original CSV to disk.
"""

import json
import random
import zipfile
from pathlib import Path

import pandas as pd


# --------------------------------------------------
# Project paths and settings
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

ZIP_PATH = PROJECT_ROOT / "data" / "original" / "archive.zip"
TEST_PATH = PROJECT_ROOT / "data" / "processed" / "common_test_raw.csv"
USER_LIST_PATH = PROJECT_ROOT / "data" / "processed" / "common_test_users.csv"
SUMMARY_PATH = PROJECT_ROOT / "results" / "tables" / "common_split_summary.json"

CHUNK_SIZE = 200_000
TEST_FRACTION = 0.20
MAX_NORMAL_TEST_USERS = 10_000
RANDOM_SEED = 42

TARGET = "Is Account Takeover"
USER_COLUMN = "User ID"


def main():
    random.seed(RANDOM_SEED)

    # Create output folders.
    TEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)

    if not ZIP_PATH.exists():
        raise FileNotFoundError(
            f"Original ZIP file not found: {ZIP_PATH}"
        )

    print("=" * 65)
    print("CREATING COMMON USER-LEVEL TEST COHORT")
    print("=" * 65)

    # --------------------------------------------------
    # PASS 1: Find takeover-associated and normal-only users.
    # --------------------------------------------------

    print("\nPASS 1: Identifying users in the original dataset...")

    takeover_users = set()
    all_users = set()

    with zipfile.ZipFile(ZIP_PATH, "r") as archive:
        csv_files = [
            name for name in archive.namelist()
            if name.lower().endswith(".csv")
        ]

        if not csv_files:
            raise ValueError("No CSV file found inside the ZIP archive.")

        csv_name = csv_files[0]
        print(f"Reading: {csv_name}")

        with archive.open(csv_name) as file:
            for chunk_number, chunk in enumerate(
                pd.read_csv(
                    file,
                    chunksize=CHUNK_SIZE,
                    low_memory=False
                ),
                start=1
            ):
                if USER_COLUMN not in chunk.columns or TARGET not in chunk.columns:
                    raise ValueError(
                        "Required columns are missing. "
                        "Check the original CSV column names."
                    )

                users = chunk[USER_COLUMN].dropna().unique()
                all_users.update(users.tolist())

                positive_mask = (
                    chunk[TARGET]
                    .astype(str)
                    .str.strip()
                    .str.lower()
                    .isin(["true", "1"])
                )

                positive_users = (
                    chunk.loc[positive_mask, USER_COLUMN]
                    .dropna()
                    .unique()
                )
                takeover_users.update(positive_users.tolist())

                print(
                    f"Processed chunk {chunk_number:,} | "
                    f"users found: {len(all_users):,} | "
                    f"takeover-associated users: {len(takeover_users):,}",
                    end="\r"
                )

    normal_only_users = all_users - takeover_users

    if len(takeover_users) < 2:
        raise ValueError(
            "Too few takeover-associated users to create a user-level split."
        )

    # Select whole users for the test cohort.
    takeover_user_list = sorted(takeover_users, key=str)
    random.shuffle(takeover_user_list)

    test_takeover_count = max(
        1, round(len(takeover_user_list) * TEST_FRACTION)
    )

    test_takeover_users = set(
        takeover_user_list[:test_takeover_count]
    )

    normal_user_list = sorted(normal_only_users, key=str)
    random.shuffle(normal_user_list)

    normal_test_count = min(
        MAX_NORMAL_TEST_USERS, len(normal_user_list)
    )

    test_normal_users = set(normal_user_list[:normal_test_count])

    test_users = test_takeover_users | test_normal_users

    print("\n\nPASS 1 complete.")
    print(f"All distinct users: {len(all_users):,}")
    print(f"Takeover-associated users: {len(takeover_users):,}")
    print(f"Normal-only users: {len(normal_only_users):,}")
    print(f"Takeover-associated test users: {len(test_takeover_users):,}")
    print(f"Normal-only test users: {len(test_normal_users):,}")
    print(f"Total test users: {len(test_users):,}")

    # Save the user list so it can be reused consistently.
    user_list = pd.DataFrame({
        USER_COLUMN: list(test_users),
        "User Group": [
            "Takeover User" if user in test_takeover_users
            else "Normal User"
            for user in test_users
        ]
    })

    user_list.to_csv(USER_LIST_PATH, index=False)

    # --------------------------------------------------
    # PASS 2: Write every original login row for test users.
    # --------------------------------------------------

    print("\nPASS 2: Collecting login records for test users...")

    if TEST_PATH.exists():
        TEST_PATH.unlink()

    rows_written = 0
    chunks_written = 0
    first_chunk = True

    with zipfile.ZipFile(ZIP_PATH, "r") as archive:
        with archive.open(csv_name) as file:
            for chunk_number, chunk in enumerate(
                pd.read_csv(
                    file,
                    chunksize=CHUNK_SIZE,
                    low_memory=False
                ),
                start=1
            ):
                selected = chunk[
                    chunk[USER_COLUMN].isin(test_users)
                ].copy()

                if not selected.empty:
                    selected.to_csv(
                        TEST_PATH,
                        mode="w" if first_chunk else "a",
                        header=first_chunk,
                        index=False
                    )

                    rows_written += len(selected)
                    chunks_written += 1
                    first_chunk = False

                print(
                    f"Scanned chunk {chunk_number:,} | "
                    f"test rows collected: {rows_written:,}",
                    end="\r"
                )

    if rows_written == 0:
        raise ValueError("No test records were written.")

    print("\n\nPASS 2 complete.")

    # --------------------------------------------------
    # PASS 3: Validate the test cohort and save summary.
    # --------------------------------------------------

    print("\nPASS 3: Validating the output...")

    row_count = 0
    positive_rows = 0
    negative_rows = 0
    test_users_seen = set()
    overlap_positive_users = set()

    # Read the output in chunks to avoid loading it all at once.
    for chunk in pd.read_csv(
        TEST_PATH,
        chunksize=CHUNK_SIZE,
        low_memory=False
    ):
        row_count += len(chunk)
        test_users_seen.update(chunk[USER_COLUMN].dropna().unique().tolist())

        positive_mask = (
            chunk[TARGET]
            .astype(str)
            .str.strip()
            .str.lower()
            .isin(["true", "1"])
        )

        positive_rows += int(positive_mask.sum())
        negative_rows += int((~positive_mask).sum())

        overlap_positive_users.update(
            chunk.loc[positive_mask, USER_COLUMN].dropna().unique().tolist()
        )

    summary = {
        "source": str(ZIP_PATH),
        "test_dataset": str(TEST_PATH),
        "test_user_list": str(USER_LIST_PATH),
        "random_seed": RANDOM_SEED,
        "test_fraction_of_takeover_users": TEST_FRACTION,
        "max_normal_test_users": MAX_NORMAL_TEST_USERS,
        "all_distinct_users_found": len(all_users),
        "takeover_associated_users_found": len(takeover_users),
        "normal_only_users_found": len(normal_only_users),
        "takeover_users_in_test": len(test_takeover_users),
        "normal_only_users_in_test": len(test_normal_users),
        "test_rows": row_count,
        "distinct_test_users": len(test_users_seen),
        "normal_records": negative_rows,
        "takeover_records": positive_rows,
        "test_takeover_percentage": (
            round(100 * positive_rows / row_count, 6)
            if row_count else 0
        ),
        "positive_users_in_test": len(overlap_positive_users),
        "user_level_split": True,
        "note": (
            "This is a sampled test cohort, not a prevalence-representative "
            "random sample of all original login records."
        )
    }

    with open(SUMMARY_PATH, "w", encoding="utf-8") as file:
        json.dump(summary, file, indent=4)

    print("\n" + "=" * 65)
    print("COMMON TEST COHORT SUMMARY")
    print("=" * 65)
    print(f"Rows: {row_count:,}")
    print(f"Distinct users: {len(test_users_seen):,}")
    print(f"Normal records: {negative_rows:,}")
    print(f"Takeover records: {positive_rows:,}")
    print(f"Takeover percentage: {summary['test_takeover_percentage']}%")
    print(f"\nTest CSV: {TEST_PATH}")
    print(f"Test user list: {USER_LIST_PATH}")
    print(f"Summary JSON: {SUMMARY_PATH}")
    print("\nIMPORTANT: Training data must exclude every user in")
    print("common_test_users.csv before fitting any model.")
    print("=" * 65)


if __name__ == "__main__":
    main()
