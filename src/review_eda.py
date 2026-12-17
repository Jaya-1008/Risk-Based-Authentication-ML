
from pathlib import Path
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent.parent
TABLE_DIR = PROJECT_DIR / "results" / "tables"


def review_table(filename, title):
    file_path = TABLE_DIR / filename

    print("\n" + "=" * 65)
    print(title)
    print("=" * 65)

    if not file_path.exists():
        print("File not found:", file_path)
        return

    # Read correlation matrix with its first column as row labels
    if filename == "eda_correlation_matrix.csv":
        df = pd.read_csv(file_path, index_col=0)
    else:
        df = pd.read_csv(file_path)

    print(df.to_string())


def main():
    review_table(
        "eda_target_distribution.csv",
        "1. Target Distribution"
    )

    review_table(
        "eda_login_hour.csv",
        "2. Login Hour Analysis"
    )

    review_table(
        "eda_day_of_week.csv",
        "3. Day of Week Analysis"
    )

    review_table(
        "eda_device_type.csv",
        "4. Device Type Analysis"
    )

    review_table(
        "eda_attack_ip.csv",
        "5. Attack IP Analysis"
    )

    review_table(
        "eda_rtt_missingness.csv",
        "6. RTT Missingness Analysis"
    )

    review_table(
        "eda_correlation_matrix.csv",
        "7. Numerical Correlation Matrix"
    )


if __name__ == "__main__":
    main()
