
from pathlib import Path
import json
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

PROJECT_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = (
    PROJECT_DIR / "data" / "processed"
    / "rba_preprocessed_dataset.csv"
)

OUTPUT_DIR = PROJECT_DIR / "data" / "processed"
TABLE_DIR = PROJECT_DIR / "results" / "tables"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
TABLE_DIR.mkdir(parents=True, exist_ok=True)


def main():
    df = pd.read_csv(INPUT_FILE)

    target = "Is Account Takeover"
    group_column = "User ID"

    if df[group_column].isna().any():
        raise ValueError("User ID contains missing values.")

    # Split by user so the same user cannot appear in both sets.
    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.20,
        random_state=42
    )

    train_indices, test_indices = next(
        splitter.split(
            df,
            y=df[target],
            groups=df[group_column]
        )
    )

    train_df = df.iloc[train_indices].copy()
    test_df = df.iloc[test_indices].copy()

    # Verify that users do not overlap.
    train_users = set(train_df[group_column])
    test_users = set(test_df[group_column])

    overlap = train_users.intersection(test_users)

    if overlap:
        raise ValueError(
            "Data leakage detected: users appear in both splits."
        )

    # Save the datasets.
    train_path = OUTPUT_DIR / "rba_train.csv"
    test_path = OUTPUT_DIR / "rba_test.csv"

    train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path, index=False)

    # Summarize both sets.
    summary = {}

    for name, part in [
        ("train", train_df),
        ("test", test_df)
    ]:
        counts = part[target].value_counts().to_dict()

        summary[name] = {
            "rows": int(len(part)),
            "distinct_users": int(part[group_column].nunique()),
            "normal_records": int(counts.get(0, 0)),
            "takeover_records": int(counts.get(1, 0)),
            "takeover_percentage": round(
                float(part[target].mean() * 100), 3
            )
        }

    summary["users_in_both_splits"] = len(overlap)

    summary_path = TABLE_DIR / "train_test_split_summary.json"

    with open(summary_path, "w", encoding="utf-8") as file:
        json.dump(summary, file, indent=4)

    print("USER-LEVEL TRAIN/TEST SPLIT COMPLETED")
    print("-" * 45)

    for name in ["train", "test"]:
        print(f"\n{name.upper()} SET")

        for key, value in summary[name].items():
            print(f"{key}: {value}")

    print("\nUsers appearing in both splits:", len(overlap))
    print("Training file:", train_path)
    print("Testing file:", test_path)
    print("Summary file:", summary_path)


if __name__ == "__main__":
    main()
