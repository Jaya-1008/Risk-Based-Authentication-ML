
from pathlib import Path
import pandas as pd


def main():
    project_dir = Path(__file__).resolve().parent.parent

    takeover_path = (
        project_dir
        / "results"
        / "tables"
        / "takeover_records_audit.csv"
    )

    output_dir = project_dir / "results" / "tables"
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load only the 141 takeover records, not the full dataset
    df = pd.read_csv(takeover_path)

    user_counts = (
        df.groupby("User ID")
        .size()
        .reset_index(name="Takeover_Record_Count")
        .sort_values("Takeover_Record_Count", ascending=False)
    )

    repeated_users = user_counts[
        user_counts["Takeover_Record_Count"] > 1
    ]

    print("=" * 65)
    print("TAKEOVER USER DISTRIBUTION")
    print("=" * 65)

    print("Takeover records:", len(df))
    print("Distinct users:", df["User ID"].nunique())
    print("Users with multiple takeover records:", len(repeated_users))

    print("\nRecords per user:")
    print(user_counts["Takeover_Record_Count"].value_counts().sort_index())

    print("\nUsers with multiple takeover records:")
    if repeated_users.empty:
        print("None")
    else:
        print(repeated_users.to_string(index=False))

    # Save user-level counts for later sampling design
    output_path = output_dir / "takeover_user_counts.csv"
    user_counts.to_csv(output_path, index=False)

    print("\nSaved:", output_path)
    print("\nInspection completed.")


if __name__ == "__main__":
    main()
