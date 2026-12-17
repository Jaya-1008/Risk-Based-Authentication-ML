
from pathlib import Path
from collections import Counter
import zipfile
import io
import json

import pandas as pd


def main():
    # Project paths
    project_dir = Path(__file__).resolve().parent.parent
    archive_path = project_dir / "data" / "original" / "archive.zip"
    output_dir = project_dir / "results" / "tables"
    output_dir.mkdir(parents=True, exist_ok=True)

    target = "Is Account Takeover"
    chunk_size = 200_000

    # Store only the positive target records
    takeover_records = []

    # Summary counters
    target_users = set()
    success_counts = Counter()
    attack_ip_counts = Counter()
    device_counts = Counter()
    country_counts = Counter()
    browser_counts = Counter()
    os_counts = Counter()

    total_rows_scanned = 0

    print("=" * 70)
    print("ACCOUNT TAKEOVER RECORD AUDIT")
    print("=" * 70)
    print("Prediction objective: Before login completes")
    print("Reading the original archive in chunks...")

    with zipfile.ZipFile(archive_path, "r") as archive:
        with archive.open("rba-dataset.csv") as binary_file:
            with io.TextIOWrapper(
                binary_file,
                encoding="utf-8-sig",
                newline=""
            ) as text_file:

                chunks = pd.read_csv(
                    text_file,
                    chunksize=chunk_size,
                    low_memory=False
                )

                for chunk_number, chunk in enumerate(chunks, start=1):
                    total_rows_scanned += len(chunk)

                    # Select positive account-takeover records
                    positive = chunk[
                        chunk[target].astype(str).str.lower().eq("true")
                    ].copy()

                    if not positive.empty:
                        takeover_records.append(positive)

                        target_users.update(
                            positive["User ID"].dropna().tolist()
                        )

                        success_counts.update(
                            positive["Login Successful"]
                            .astype(str).value_counts().to_dict()
                        )

                        attack_ip_counts.update(
                            positive["Is Attack IP"]
                            .astype(str).value_counts().to_dict()
                        )

                        for column, counter in [
                            ("Device Type", device_counts),
                            ("Country", country_counts),
                            ("Browser Name and Version", browser_counts),
                            ("OS Name and Version", os_counts),
                        ]:
                            counter.update(
                                positive[column]
                                .fillna("<MISSING>")
                                .astype(str)
                                .value_counts()
                                .to_dict()
                            )

                    if chunk_number % 10 == 0:
                        print(
                            f"Scanned {total_rows_scanned:,} rows..."
                        )

    if not takeover_records:
        print("ERROR: No positive target records were found.")
        return

    # Combine only the positive records
    audit_df = pd.concat(
        takeover_records,
        ignore_index=True
    )

    # Convert timestamp for analysis
    audit_df["Login Timestamp"] = pd.to_datetime(
        audit_df["Login Timestamp"],
        errors="coerce"
    )

    # Save the takeover records
    records_path = output_dir / "takeover_records_audit.csv"
    audit_df.to_csv(records_path, index=False)

    # Summarize the target records
    summary = {
        "total_dataset_rows_scanned": int(total_rows_scanned),
        "takeover_record_count": int(len(audit_df)),
        "distinct_user_count_among_takeovers": int(
            audit_df["User ID"].nunique(dropna=True)
        ),
        "duplicate_full_rows_among_takeovers": int(
            audit_df.duplicated().sum()
        ),
        "missing_values_in_takeover_records": {
            column: int(count)
            for column, count in audit_df.isna().sum().items()
        },
        "earliest_takeover_timestamp": str(
            audit_df["Login Timestamp"].min()
        ),
        "latest_takeover_timestamp": str(
            audit_df["Login Timestamp"].max()
        ),
        "login_successful_counts": dict(success_counts),
        "attack_ip_counts": dict(attack_ip_counts),
        "device_type_counts": dict(device_counts),
        "country_counts_top_15": dict(country_counts.most_common(15)),
        "browser_counts_top_15": dict(browser_counts.most_common(15)),
        "operating_system_counts_top_15": dict(
            os_counts.most_common(15)
        ),
    }

    summary_path = output_dir / "takeover_audit_summary.json"
    with open(summary_path, "w", encoding="utf-8") as file:
        json.dump(summary, file, indent=4, ensure_ascii=False)

    # Print results
    print("\n" + "=" * 70)
    print("TAKEOVER AUDIT RESULTS")
    print("=" * 70)

    print(f"Rows scanned: {total_rows_scanned:,}")
    print(f"Takeover records extracted: {len(audit_df):,}")
    print(
        "Distinct users with takeover records:",
        audit_df["User ID"].nunique(dropna=True)
    )
    print(
        "Duplicate full rows among takeover records:",
        audit_df.duplicated().sum()
    )

    print("\nLogin Successful counts:")
    print(dict(success_counts))

    print("\nIs Attack IP counts:")
    print(dict(attack_ip_counts))

    print("\nDevice Type counts:")
    print(dict(device_counts))

    print("\nTop 15 countries:")
    print(dict(country_counts.most_common(15)))

    print("\nTop 15 browsers:")
    print(dict(browser_counts.most_common(15)))

    print("\nTop 15 operating systems:")
    print(dict(os_counts.most_common(15)))

    print("\nMissing values in takeover records:")
    print(audit_df.isna().sum().to_string())

    print("\nEarliest takeover:", audit_df["Login Timestamp"].min())
    print("Latest takeover:", audit_df["Login Timestamp"].max())

    print("\nSaved files:")
    print(records_path)
    print(summary_path)
    print("\nAudit completed successfully.")


if __name__ == "__main__":
    main()
