
import zipfile
import pandas as pd
import random
import json
from pathlib import Path
from collections import Counter
from io import TextIOWrapper


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

ZIP_FILE = PROJECT_ROOT / "data" / "original" / "archive.zip"

OUTPUT_FILE = (
    PROJECT_ROOT / "data" / "samples" / "user_level_sample.csv"
)

SUMMARY_FILE = (
    PROJECT_ROOT / "results" / "tables" / "user_level_sampling_summary.json"
)

CHUNK_SIZE = 200_000
NORMAL_USERS_TO_SELECT = 10_000
RANDOM_STATE = 42

USER_COLUMN = "User ID"
TARGET_COLUMN = "Is Account Takeover"


def convert_to_boolean(series):
    """Convert target values into consistent Boolean values."""

    if pd.api.types.is_bool_dtype(series):
        return series.fillna(False)

    return (
        series.astype(str)
        .str.strip()
        .str.lower()
        .isin(["true", "1", "yes"])
    )


def main():

    random_generator = random.Random(RANDOM_STATE)

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY_FILE.parent.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("METHOD 4: USER-LEVEL SAMPLING")
    print("=" * 60)

    # --------------------------------------------------
    # FIND THE CSV FILE INSIDE THE ZIP
    # --------------------------------------------------

    with zipfile.ZipFile(ZIP_FILE, "r") as archive:

        csv_files = [
            name for name in archive.namelist()
            if name.lower().endswith(".csv")
        ]

        if not csv_files:
            raise FileNotFoundError(
                "No CSV file was found inside archive.zip."
            )

        csv_name = next(
            (
                name for name in csv_files
                if Path(name).name.lower() == "rba-dataset.csv"
            ),
            csv_files[0]
        )

        print(f"Dataset inside ZIP: {csv_name}")

        # --------------------------------------------------
        # PASS 1: IDENTIFY ALL USERS AND TAKEOVER USERS
        # --------------------------------------------------

        print("\nPASS 1: Identifying users...")

        all_users = set()
        takeover_users = set()
        total_records = 0

        with archive.open(csv_name, "r") as raw_file:
            text_file = TextIOWrapper(
                raw_file, encoding="utf-8", newline=""
            )

            for chunk_number, chunk in enumerate(
                pd.read_csv(text_file, chunksize=CHUNK_SIZE),
                start=1
            ):

                total_records += len(chunk)

                chunk[USER_COLUMN] = chunk[USER_COLUMN].astype(str)

                all_users.update(chunk[USER_COLUMN].unique())

                target = convert_to_boolean(chunk[TARGET_COLUMN])

                positive_users = chunk.loc[
                    target, USER_COLUMN
                ].unique()

                takeover_users.update(positive_users)

                print(
                    f"Processed chunk {chunk_number} | "
                    f"Records scanned: {total_records:,} | "
                    f"Takeover-associated users found: "
                    f"{len(takeover_users):,}"
                )

        # Remove any missing/invalid user identifiers if present.
        all_users.discard("nan")
        all_users.discard("None")
        takeover_users.discard("nan")
        takeover_users.discard("None")

        normal_only_users = all_users - takeover_users

        print(f"\nTotal records in original dataset: {total_records:,}")
        print(f"Total distinct users: {len(all_users):,}")
        print(
            "Users associated with takeover records: "
            f"{len(takeover_users):,}"
        )
        print(f"Users without takeover records: {len(normal_only_users):,}")

        if len(normal_only_users) < NORMAL_USERS_TO_SELECT:
            raise ValueError(
                "There are fewer normal-only users than the requested "
                "sample size. Reduce NORMAL_USERS_TO_SELECT."
            )

        # Select 10,000 normal-only users without replacement.
        selected_normal_users = set(
            random_generator.sample(
                sorted(normal_only_users),
                NORMAL_USERS_TO_SELECT
            )
        )

        selected_users = takeover_users | selected_normal_users

        print(f"\nSelected takeover-associated users: {len(takeover_users):,}")
        print(
            f"Selected normal-only users: "
            f"{len(selected_normal_users):,}"
        )
        print(f"Total selected users: {len(selected_users):,}")

        # --------------------------------------------------
        # PASS 2: COLLECT ALL LOGIN HISTORY FOR SELECTED USERS
        # --------------------------------------------------

        print("\nPASS 2: Collecting complete login histories...")

        first_write = True
        sampled_records = 0
        sampled_takeovers = 0
        sampled_normal_records = 0
        sampled_user_counts = Counter()

        with archive.open(csv_name, "r") as raw_file:
            text_file = TextIOWrapper(
                raw_file, encoding="utf-8", newline=""
            )

            for chunk_number, chunk in enumerate(
                pd.read_csv(text_file, chunksize=CHUNK_SIZE),
                start=1
            ):

                chunk[USER_COLUMN] = chunk[USER_COLUMN].astype(str)

                selected_chunk = chunk[
                    chunk[USER_COLUMN].isin(selected_users)
                ].copy()

                if selected_chunk.empty:
                    continue

                target = convert_to_boolean(
                    selected_chunk[TARGET_COLUMN]
                )

                selected_chunk["User Group"] = (
                    selected_chunk[USER_COLUMN]
                    .isin(takeover_users)
                    .map({
                        True: "Takeover User",
                        False: "Normal User"
                    })
                )

                sampled_records += len(selected_chunk)
                sampled_takeovers += int(target.sum())
                sampled_normal_records += int((~target).sum())

                sampled_user_counts.update(
                    selected_chunk[USER_COLUMN].unique()
                )

                selected_chunk.to_csv(
                    OUTPUT_FILE,
                    mode="w" if first_write else "a",
                    header=first_write,
                    index=False
                )

                first_write = False

                print(
                    f"Processed chunk {chunk_number} | "
                    f"Sample records collected: {sampled_records:,}"
                )

    # --------------------------------------------------
    # CREATE SUMMARY REPORT
    # --------------------------------------------------

    if first_write:
        raise RuntimeError("No records were selected.")

    positive_rate = (
        sampled_takeovers / sampled_records * 100
        if sampled_records else 0
    )

    summary = {
        "sampling_method": (
            "User-level sampling: all takeover-associated users "
            "plus randomly selected normal-only users"
        ),
        "original_records_scanned": total_records,
        "original_distinct_users": len(all_users),
        "original_takeover_associated_users": len(takeover_users),
        "selected_takeover_associated_users": len(takeover_users),
        "selected_normal_only_users": len(selected_normal_users),
        "total_selected_users": len(selected_users),
        "sample_records": sampled_records,
        "sample_normal_records": sampled_normal_records,
        "sample_takeover_records": sampled_takeovers,
        "sample_takeover_percentage": round(positive_rate, 6),
        "actual_distinct_users_in_sample": len(sampled_user_counts),
        "random_state": RANDOM_STATE,
        "chunk_size": CHUNK_SIZE,
        "output_file": str(OUTPUT_FILE)
    }

    with open(SUMMARY_FILE, "w", encoding="utf-8") as file:
        json.dump(summary, file, indent=4)

    print("\n" + "=" * 60)
    print("USER-LEVEL SAMPLING COMPLETED")
    print("=" * 60)
    print(f"Sample records: {sampled_records:,}")
    print(f"Normal records: {sampled_normal_records:,}")
    print(f"Takeover records: {sampled_takeovers:,}")
    print(f"Takeover percentage: {positive_rate:.6f}%")
    print(f"Distinct users in sample: {len(sampled_user_counts):,}")
    print(f"\nSample saved to:\n{OUTPUT_FILE}")
    print(f"\nSummary saved to:\n{SUMMARY_FILE}")


if __name__ == "__main__":
    main()
