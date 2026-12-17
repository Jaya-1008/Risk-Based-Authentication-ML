
from pathlib import Path
import zipfile
import pandas as pd


def main():
    # Project folders
    project_dir = Path(__file__).resolve().parent.parent
    zip_path = project_dir / "data" / "original" / "archive.zip"
    output_dir = project_dir / "data" / "samples"
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / "current_user_history_sample.csv"

    # Settings
    chunk_size = 200_000
    random_seed = 42
    normal_user_count = 138

    target_col = "Is Account Takeover"
    user_col = "User ID"

    if not zip_path.exists():
        raise FileNotFoundError(
            f"Original ZIP file not found:\n{zip_path}"
        )

    print("=" * 65)
    print("CREATING RBA WORKING DATASET")
    print("=" * 65)
    print("Reading the original ZIP file in chunks...")
    print("This may take some time because the dataset is very large.")

    # ---------------------------------------------------------
    # PASS 1: Identify all users with at least one takeover
    # ---------------------------------------------------------
    takeover_users = set()

    with zipfile.ZipFile(zip_path, "r") as archive:
        csv_files = [
            name for name in archive.namelist()
            if name.lower().endswith(".csv")
        ]

        if not csv_files:
            raise FileNotFoundError(
                "No CSV file was found inside archive.zip."
            )

        # Use the first CSV contained in the ZIP.
        csv_name = csv_files[0]
        print("\nCSV inside ZIP:", csv_name)

        with archive.open(csv_name) as csv_file:
            for chunk_number, chunk in enumerate(
                pd.read_csv(
                    csv_file,
                    chunksize=chunk_size,
                    low_memory=False
                ),
                start=1
            ):
                if user_col not in chunk.columns:
                    raise ValueError(
                        f"Required column missing: {user_col}"
                    )

                if target_col not in chunk.columns:
                    raise ValueError(
                        f"Required column missing: {target_col}"
                    )

                target = (
                    chunk[target_col]
                    .astype("string")
                    .str.strip()
                    .str.lower()
                )

                positive_rows = chunk.loc[
                    target.eq("true"),
                    user_col
                ].dropna()

                takeover_users.update(
                    positive_rows.astype(str).unique()
                )

                if chunk_number % 10 == 0:
                    print(
                        f"Pass 1: processed "
                        f"{chunk_number:,} chunks; "
                        f"takeover users found: "
                        f"{len(takeover_users):,}"
                    )

    print("\nDistinct takeover-associated users found:",
          f"{len(takeover_users):,}")

    # ---------------------------------------------------------
    # PASS 2: Collect login histories for takeover users
    #         and reservoir-sample normal users.
    # ---------------------------------------------------------
    takeover_history_parts = []
    normal_user_ids = set()

    with zipfile.ZipFile(zip_path, "r") as archive:
        with archive.open(csv_name) as csv_file:
            for chunk_number, chunk in enumerate(
                pd.read_csv(
                    csv_file,
                    chunksize=chunk_size,
                    low_memory=False
                ),
                start=1
            ):
                target = (
                    chunk[target_col]
                    .astype("string")
                    .str.strip()
                    .str.lower()
                )

                user_ids = chunk[user_col].astype("string")

                # Keep every row belonging to takeover-associated users.
                takeover_mask = user_ids.isin(takeover_users)

                if takeover_mask.any():
                    selected = chunk.loc[takeover_mask].copy()
                    selected["User Group"] = "Takeover User"
                    takeover_history_parts.append(selected)

                # Candidate normal users have no takeover label
                # on the current record. Exclude all takeover-associated
                # users to avoid mixing the two user groups.
                normal_mask = (
                    target.eq("false")
                    & ~user_ids.isin(takeover_users)
                    & user_ids.notna()
                )

                normal_user_ids.update(
                    user_ids.loc[normal_mask].astype(str).unique()
                )

                if chunk_number % 10 == 0:
                    print(
                        f"Pass 2: processed {chunk_number:,} chunks; "
                        f"normal candidate users: "
                        f"{len(normal_user_ids):,}"
                    )

    if not takeover_history_parts:
        raise ValueError(
            "No login history was found for takeover-associated users."
        )

    takeover_history = pd.concat(
        takeover_history_parts,
        ignore_index=True
    )

    print("\nTakeover-user history records:",
          f"{len(takeover_history):,}")

    # Select a reproducible set of normal users.
    normal_user_ids = sorted(normal_user_ids)

    if len(normal_user_ids) < normal_user_count:
        raise ValueError(
            f"Only {len(normal_user_ids)} normal users were found; "
            f"need {normal_user_count}."
        )

    normal_users = pd.Series(normal_user_ids).sample(
        n=normal_user_count,
        random_state=random_seed
    )

    chosen_normal_users = set(normal_users.astype(str))

    # ---------------------------------------------------------
    # PASS 3: Read the ZIP again and collect selected normal
    #         users' login histories.
    # ---------------------------------------------------------
    normal_history_parts = []

    with zipfile.ZipFile(zip_path, "r") as archive:
        with archive.open(csv_name) as csv_file:
            for chunk_number, chunk in enumerate(
                pd.read_csv(
                    csv_file,
                    chunksize=chunk_size,
                    low_memory=False
                ),
                start=1
            ):
                user_ids = chunk[user_col].astype("string")
                mask = user_ids.isin(chosen_normal_users)

                if mask.any():
                    selected = chunk.loc[mask].copy()
                    selected["User Group"] = "Normal User"
                    normal_history_parts.append(selected)

                if chunk_number % 10 == 0:
                    print(
                        f"Pass 3: processed {chunk_number:,} chunks"
                    )

    if not normal_history_parts:
        raise ValueError("No normal-user history records were collected.")

    normal_history = pd.concat(
        normal_history_parts,
        ignore_index=True
    )

    # Combine both groups.
    working_df = pd.concat(
        [takeover_history, normal_history],
        ignore_index=True
    )

    # Standardize target values without changing which rows were selected.
    working_df[target_col] = (
        working_df[target_col]
        .astype("string")
        .str.strip()
        .str.lower()
        .map({"true": True, "false": False})
    )

    # Save output.
    working_df.to_csv(output_path, index=False)

    # ---------------------------------------------------------
    # SUMMARY AND VALIDATION
    # ---------------------------------------------------------
    positive_count = int(working_df[target_col].eq(True).sum())
    negative_count = int(working_df[target_col].eq(False).sum())

    print("\n" + "=" * 65)
    print("RBA WORKING DATASET CREATED")
    print("=" * 65)
    print("Output file:", output_path)
    print("Total records:", f"{len(working_df):,}")
    print("Total columns:", len(working_df.columns))
    print("Distinct users:", f"{working_df[user_col].nunique():,}")
    print("Takeover records:", f"{positive_count:,}")
    print("Non-takeover records:", f"{negative_count:,}")
    print(
        "Takeover percentage:",
        f"{positive_count / len(working_df) * 100:.4f}%"
    )

    print("\nRecords by user group:")
    print(working_df["User Group"].value_counts(dropna=False))

    print("\nTarget distribution:")
    print(working_df[target_col].value_counts(dropna=False))

    print("\nDataset saved successfully.")


if __name__ == "__main__":
    main()
