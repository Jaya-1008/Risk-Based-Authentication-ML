
import json
from pathlib import Path

import pandas as pd


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

SAMPLE_FOLDER = PROJECT_ROOT / "data" / "samples"
RESULTS_FOLDER = PROJECT_ROOT / "results" / "tables"

TARGET_COLUMN = "Is Account Takeover"
USER_COLUMN = "User ID"

SAMPLE_FILES = {
    "Current User-History Sampling":
        "current_user_history_sample.csv",

    "Random Undersampling":
        "random_undersampling_sample.csv",

    "Stratified Sampling with Minority Preservation":
        "stratified_random_sample.csv",

    "User-Level Sampling":
        "user_level_sample.csv",
}


def convert_target(series):
    """Convert common Boolean target representations to True/False."""

    values = series.astype("string").str.strip().str.lower()

    mapping = {
        "true": True,
        "1": True,
        "yes": True,
        "false": False,
        "0": False,
        "no": False,
    }

    return values.map(mapping)


def validate_sample(method_name, filename):
    """Validate one sample and return its summary."""

    file_path = SAMPLE_FOLDER / filename

    if not file_path.exists():
        return {
            "Sampling Method": method_name,
            "File": filename,
            "Status": "FILE NOT FOUND",
        }

    # Read only the sample, not the original dataset.
    df = pd.read_csv(file_path, low_memory=False)

    required_columns = [TARGET_COLUMN, USER_COLUMN]
    missing_columns = [
        col for col in required_columns if col not in df.columns
    ]

    if missing_columns:
        return {
            "Sampling Method": method_name,
            "File": filename,
            "Status": "REQUIRED COLUMNS MISSING",
            "Missing Required Columns": ", ".join(missing_columns),
            "Rows": len(df),
            "Columns": len(df.columns),
        }

    target = convert_target(df[TARGET_COLUMN])

    invalid_targets = int(target.isna().sum())
    normal_records = int((target == False).sum())
    takeover_records = int((target == True).sum())

    total_records = len(df)

    takeover_percentage = (
        takeover_records / total_records * 100
        if total_records > 0 else 0
    )

    missing_users = int(
        df[USER_COLUMN].isna().sum()
        + df[USER_COLUMN].astype("string").str.strip().eq("").sum()
    )

    distinct_users = int(df[USER_COLUMN].nunique(dropna=True))
    duplicate_rows = int(df.duplicated().sum())

    duplicate_login_keys = None
    login_key = [USER_COLUMN, "Login Timestamp", "IP Address"]

    if all(col in df.columns for col in login_key):
        duplicate_login_keys = int(
            df.duplicated(subset=login_key).sum()
        )

    missing_target = int(df[TARGET_COLUMN].isna().sum())

    # Validate the optional User Group label if present.
    user_group_check = "Not applicable"

    if "User Group" in df.columns:
        takeover_user_ids = set(
            df.loc[target == True, USER_COLUMN].dropna().astype(str)
        )

        expected_groups = df[USER_COLUMN].astype(str).isin(
            takeover_user_ids
        ).map({
            True: "Takeover User",
            False: "Normal User",
        })

        mismatch_count = int(
            (
                df["User Group"].astype(str).values
                != expected_groups.astype(str).values
            ).sum()
        )

        user_group_check = (
            "PASS" if mismatch_count == 0
            else f"CHECK: {mismatch_count} mismatched rows"
        )

    checks = []

    checks.append(
        "PASS" if total_records > 0 else "FAIL: empty file"
    )

    checks.append(
        "PASS" if invalid_targets == 0
        else f"FAIL: {invalid_targets} invalid target values"
    )

    checks.append(
        "PASS" if missing_users == 0
        else f"CHECK: {missing_users} missing user identifiers"
    )

    checks.append(
        "PASS" if takeover_records > 0
        else "FAIL FOR MODEL TRAINING: no takeover records"
    )

    if duplicate_rows > 0:
        checks.append(f"CHECK: {duplicate_rows} exact duplicate rows")

    status = (
        "PASS" if (
            total_records > 0
            and invalid_targets == 0
            and missing_users == 0
            and takeover_records > 0
        )
        else "CHECK REQUIRED"
    )

    return {
        "Sampling Method": method_name,
        "File": filename,
        "Status": status,
        "Rows": total_records,
        "Columns": len(df.columns),
        "Distinct Users": distinct_users,
        "Normal Records": normal_records,
        "Takeover Records": takeover_records,
        "Takeover Percentage": round(takeover_percentage, 6),
        "Missing Target Values": missing_target,
        "Invalid Target Values": invalid_targets,
        "Missing User IDs": missing_users,
        "Exact Duplicate Rows": duplicate_rows,
        "Duplicate Login Keys": duplicate_login_keys,
        "User Group Check": user_group_check,
        "Validation Notes": "; ".join(checks),
    }


def main():

    RESULTS_FOLDER.mkdir(parents=True, exist_ok=True)

    print("=" * 75)
    print("RISK-BASED AUTHENTICATION: SAMPLING VALIDATION")
    print("=" * 75)

    summaries = []

    for method_name, filename in SAMPLE_FILES.items():

        print(f"\nValidating: {method_name}")

        result = validate_sample(method_name, filename)
        summaries.append(result)

        print(f"Status: {result['Status']}")

        if "Rows" in result:
            print(f"Rows: {result['Rows']:,}")

        if "Takeover Records" in result:
            print(
                f"Takeover records: "
                f"{result['Takeover Records']:,}"
            )

    summary_df = pd.DataFrame(summaries)

    csv_output = RESULTS_FOLDER / "sampling_validation_report.csv"
    json_output = RESULTS_FOLDER / "sampling_validation_report.json"

    summary_df.to_csv(csv_output, index=False)

    with open(json_output, "w", encoding="utf-8") as file:
        json.dump(
            summary_df.to_dict(orient="records"),
            file,
            indent=4,
            default=str
        )

    print("\n" + "=" * 75)
    print("VALIDATION SUMMARY")
    print("=" * 75)

    display_columns = [
        col for col in [
            "Sampling Method",
            "Status",
            "Rows",
            "Distinct Users",
            "Normal Records",
            "Takeover Records",
            "Takeover Percentage",
        ]
        if col in summary_df.columns
    ]

    print(summary_df[display_columns].to_string(index=False))

    print("\nReports saved:")
    print(csv_output)
    print(json_output)

    print("\nNote:")
    print(
        "Different takeover percentages are expected because "
        "the sampling methods use different selection strategies."
    )
    print(
        "A PASS here checks basic data validity; it does not prove "
        "that samples are unbiased or ready for fair model evaluation."
    )


if __name__ == "__main__":
    main()
