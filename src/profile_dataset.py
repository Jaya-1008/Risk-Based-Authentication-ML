
from pathlib import Path
from collections import Counter
import zipfile
import io

import pandas as pd


def main():
    project_dir = Path(__file__).resolve().parent.parent
    archive_path = project_dir / "data" / "original" / "archive.zip"
    output_dir = project_dir / "results" / "tables"
    output_dir.mkdir(parents=True, exist_ok=True)

    target = "Is Account Takeover"
    chunk_size = 200_000

    total_rows = 0
    missing_counts = Counter()
    target_counts = Counter()
    attack_ip_counts = Counter()
    success_counts = Counter()
    target_by_attack_ip = Counter()
    target_by_success = Counter()

    min_timestamp = None
    max_timestamp = None

    print("=" * 70)
    print("RBA DATASET - FULL DATASET PROFILE")
    print("=" * 70)
    print("Reading the CSV in chunks. Please wait...")

    with zipfile.ZipFile(archive_path, "r") as archive:
        with archive.open("rba-dataset.csv") as binary_file:
            with io.TextIOWrapper(
                binary_file, encoding="utf-8-sig", newline=""
            ) as text_file:

                chunks = pd.read_csv(
                    text_file,
                    chunksize=chunk_size,
                    low_memory=False
                )

                for chunk_number, chunk in enumerate(chunks, start=1):
                    total_rows += len(chunk)

                    # Count missing values in each column
                    missing_counts.update(
                        chunk.isna().sum().to_dict()
                    )

                    # Count target classes
                    target_counts.update(
                        chunk[target].astype(str).value_counts().to_dict()
                    )

                    # Examine related Boolean fields
                    attack_ip_counts.update(
                        chunk["Is Attack IP"].astype(str)
                        .value_counts().to_dict()
                    )

                    success_counts.update(
                        chunk["Login Successful"].astype(str)
                        .value_counts().to_dict()
                    )

                    target_by_attack_ip.update(
                        (
                            str(target_value),
                            str(attack_value)
                        )
                        for target_value, attack_value in zip(
                            chunk[target], chunk["Is Attack IP"]
                        )
                    )

                    target_by_success.update(
                        (
                            str(target_value),
                            str(success_value)
                        )
                        for target_value, success_value in zip(
                            chunk[target], chunk["Login Successful"]
                        )
                    )

                    # Track timestamp range
                    timestamps = pd.to_datetime(
                        chunk["Login Timestamp"],
                        errors="coerce"
                    )

                    chunk_min = timestamps.min()
                    chunk_max = timestamps.max()

                    if pd.notna(chunk_min):
                        if min_timestamp is None or chunk_min < min_timestamp:
                            min_timestamp = chunk_min

                    if pd.notna(chunk_max):
                        if max_timestamp is None or chunk_max > max_timestamp:
                            max_timestamp = chunk_max

                    if chunk_number % 10 == 0:
                        print(
                            f"Processed {total_rows:,} rows "
                            f"across {chunk_number} chunks..."
                        )

    # Build output tables
    missing_table = pd.DataFrame({
        "Column": list(missing_counts.keys()),
        "Missing_Count": list(missing_counts.values())
    })
    missing_table["Missing_Percent"] = (
        missing_table["Missing_Count"] / total_rows * 100
    )
    missing_table = missing_table.sort_values(
        "Missing_Count", ascending=False
    )

    target_table = pd.DataFrame(
        [
            {
                "Target": label,
                "Count": count,
                "Percent": count / total_rows * 100
            }
            for label, count in target_counts.items()
        ]
    )

    missing_table.to_csv(
        output_dir / "dataset_missing_values.csv", index=False
    )
    target_table.to_csv(
        output_dir / "dataset_target_distribution.csv", index=False
    )

    print("\n" + "=" * 70)
    print("PROFILE RESULTS")
    print("=" * 70)

    print(f"\nTotal rows: {total_rows:,}")
    print(f"Total columns: {len(missing_counts)}")
    print(f"Earliest timestamp: {min_timestamp}")
    print(f"Latest timestamp: {max_timestamp}")

    print("\nTARGET DISTRIBUTION")
    print(target_table.to_string(index=False))

    print("\nMISSING VALUES (highest first)")
    print(missing_table.to_string(index=False))

    print("\nIS ATTACK IP COUNTS")
    print(dict(attack_ip_counts))

    print("\nLOGIN SUCCESSFUL COUNTS")
    print(dict(success_counts))

    print("\nTARGET BY ATTACK IP")
    print(dict(target_by_attack_ip))

    print("\nTARGET BY LOGIN SUCCESSFUL")
    print(dict(target_by_success))

    print("\nSaved:")
    print(output_dir / "dataset_missing_values.csv")
    print(output_dir / "dataset_target_distribution.csv")
    print("\nDataset profiling completed.")


if __name__ == "__main__":
    main()
