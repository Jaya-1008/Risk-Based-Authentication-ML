
from pathlib import Path
import pandas as pd


def main():
    project_dir = Path(__file__).resolve().parent.parent

    dataset_path = (
        project_dir
        / "data"
        / "samples"
        / "current_user_history_sample.csv"
    )

    output_dir = project_dir / "results" / "tables"
    output_dir.mkdir(parents=True, exist_ok=True)

    if not dataset_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {dataset_path}"
        )

    df = pd.read_csv(dataset_path, low_memory=False)

    print("=" * 60)
    print("RBA DATA QUALITY CHECKS")
    print("=" * 60)

    # 1. Dataset dimensions
    print("\n1. DATASET DIMENSIONS")
    print("Number of records:", f"{df.shape[0]:,}")
    print("Number of columns:", df.shape[1])

    # 2. Column names and data types
    print("\n2. COLUMN NAMES AND DATA TYPES")
    column_info = pd.DataFrame({
        "Column": df.columns,
        "Data_Type": df.dtypes.astype(str).values
    })
    print(column_info.to_string(index=False))
    column_info.to_csv(
        output_dir / "column_data_types.csv",
        index=False
    )

    # 3. Missing values
    print("\n3. MISSING VALUES")
    missing = pd.DataFrame({
        "Column": df.columns,
        "Missing_Count": df.isnull().sum().values,
        "Missing_Percentage": (
            df.isnull().mean().values * 100
        ).round(2)
    })

    missing = missing.sort_values(
        "Missing_Count",
        ascending=False
    )

    print(missing.to_string(index=False))
    missing.to_csv(
        output_dir / "missing_values_summary.csv",
        index=False
    )

    # 4. Duplicate records
    print("\n4. DUPLICATE RECORDS")
    duplicate_count = int(df.duplicated().sum())
    print("Exact duplicate rows:", duplicate_count)

    # 5. Target distribution
    print("\n5. TARGET DISTRIBUTION")

    target_col = "Is Account Takeover"

    if target_col not in df.columns:
        raise ValueError(
            f"Target column not found: {target_col}"
        )

    target = (
        df[target_col]
        .astype("string")
        .str.strip()
        .str.lower()
    )

    target_counts = target.value_counts(dropna=False)

    target_summary = pd.DataFrame({
        "Class": target_counts.index.astype(str),
        "Count": target_counts.values
    })

    target_summary["Percentage"] = (
        target_summary["Count"] / len(df) * 100
    ).round(4)

    print(target_summary.to_string(index=False))
    target_summary.to_csv(
        output_dir / "target_distribution.csv",
        index=False
    )

    # 6. Unique users
    print("\n6. USER INFORMATION")

    if "User ID" in df.columns:
        print(
            "Distinct users:",
            f"{df['User ID'].nunique():,}"
        )
        print(
            "Missing User IDs:",
            int(df["User ID"].isnull().sum())
        )

    # 7. Duplicate login records
    print("\n7. DUPLICATE LOGIN RECORDS")

    login_key = [
        "User ID",
        "Login Timestamp",
        "IP Address"
    ]

    if all(column in df.columns for column in login_key):
        login_duplicates = int(
            df.duplicated(subset=login_key).sum()
        )
        print(
            "Rows sharing the same user, timestamp, and IP:",
            login_duplicates
        )
    else:
        print("Required columns unavailable; check skipped.")

    # 8. User Group distribution
    print("\n8. USER GROUP DISTRIBUTION")

    if "User Group" in df.columns:
        group_counts = (
            df["User Group"]
            .value_counts(dropna=False)
        )
        print(group_counts.to_string())

        group_counts.rename_axis(
            "User_Group"
        ).reset_index(
            name="Record_Count"
        ).to_csv(
            output_dir / "user_group_distribution.csv",
            index=False
        )

    print("\n" + "=" * 60)
    print("DATA QUALITY CHECKS COMPLETED")
    print("Reports saved in:", output_dir)
    print("Original sample CSV was not modified.")
    print("=" * 60)


if __name__ == "__main__":
    main()
