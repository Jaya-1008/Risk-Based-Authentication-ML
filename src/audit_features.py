
from pathlib import Path
from zipfile import ZipFile
import pandas as pd


def main():
    project_dir = Path(__file__).resolve().parent.parent
    archive_path = project_dir / "data" / "original" / "archive.zip"
    output_dir = project_dir / "results" / "tables"
    output_dir.mkdir(parents=True, exist_ok=True)

    dataset_name = "rba-dataset.csv"

    # Features to audit
    columns = [
        "Login Timestamp",
        "User ID",
        "Round-Trip Time [ms]",
        "Country",
        "Region",
        "City",
        "ASN",
        "User Agent String",
        "Browser Name and Version",
        "OS Name and Version",
        "Device Type",
        "Login Successful",
        "Is Attack IP",
        "Is Account Takeover",
    ]

    missing_counts = {column: 0 for column in columns}
    value_counts = {
        column: {} for column in [
            "Device Type",
            "Login Successful",
            "Is Attack IP",
            "Is Account Takeover",
            "Country",
        ]
    }

    total_rows = 0
    earliest_timestamp = None
    latest_timestamp = None

    print("Starting feature audit...")
    print("The dataset will be read in chunks of 200,000 rows.")

    with ZipFile(archive_path, "r") as archive:
        with archive.open(dataset_name) as csv_file:
            for chunk_number, chunk in enumerate(
                pd.read_csv(
                    csv_file,
                    usecols=columns,
                    chunksize=200_000,
                    low_memory=False,
                ),
                start=1,
            ):
                total_rows += len(chunk)

                # Count missing values
                for column in columns:
                    missing_counts[column] += int(
                        chunk[column].isna().sum()
                    )

                # Count important categorical values
                for column in value_counts:
                    counts = chunk[column].fillna(
                        "<MISSING>"
                    ).astype(str).value_counts()

                    for value, count in counts.items():
                        value_counts[column][value] = (
                            value_counts[column].get(value, 0)
                            + int(count)
                        )

                # Track timestamp range
                timestamps = pd.to_datetime(
                    chunk["Login Timestamp"],
                    errors="coerce",
                )

                chunk_min = timestamps.min()
                chunk_max = timestamps.max()

                if pd.notna(chunk_min):
                    if earliest_timestamp is None:
                        earliest_timestamp = chunk_min
                    else:
                        earliest_timestamp = min(
                            earliest_timestamp, chunk_min
                        )

                if pd.notna(chunk_max):
                    if latest_timestamp is None:
                        latest_timestamp = chunk_max
                    else:
                        latest_timestamp = max(
                            latest_timestamp, chunk_max
                        )

                if chunk_number % 20 == 0:
                    print(
                        f"Processed {total_rows:,} rows..."
                    )

    # Save missing-value results
    missing_df = pd.DataFrame({
        "Column": list(missing_counts.keys()),
        "Missing_Count": list(missing_counts.values()),
    })
    missing_df["Missing_Percentage"] = (
        missing_df["Missing_Count"] / total_rows * 100
    )
    missing_df.to_csv(
        output_dir / "feature_audit_missing.csv",
        index=False,
    )

    # Save category counts
    for column, counts in value_counts.items():
        category_df = pd.DataFrame(
            list(counts.items()),
            columns=["Value", "Count"],
        ).sort_values("Count", ascending=False)

        category_df.to_csv(
            output_dir / f"feature_audit_{column.lower().replace(' ', '_')}.csv",
            index=False,
        )

    print("\n" + "=" * 65)
    print("FEATURE AUDIT COMPLETED")
    print("=" * 65)
    print(f"Total rows scanned: {total_rows:,}")
    print(f"Earliest timestamp: {earliest_timestamp}")
    print(f"Latest timestamp: {latest_timestamp}")

    print("\nMissing values:")
    print(missing_df.to_string(index=False))

    print("\nImportant categorical distributions:")
    for column, counts in value_counts.items():
        print(f"\n{column}:")
        for value, count in sorted(
            counts.items(),
            key=lambda item: item[1],
            reverse=True,
        )[:10]:
            print(f"  {value}: {count:,}")

    print("\nResults saved in:", output_dir)


if __name__ == "__main__":
    main()
