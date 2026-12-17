
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Project paths
PROJECT_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = (
    PROJECT_DIR
    / "data"
    / "processed"
    / "rba_preprocessed_dataset.csv"
)

TABLE_DIR = PROJECT_DIR / "results" / "tables"
FIGURE_DIR = PROJECT_DIR / "results" / "figures"

TABLE_DIR.mkdir(parents=True, exist_ok=True)
FIGURE_DIR.mkdir(parents=True, exist_ok=True)


def load_dataset(file_path):
    """Load the preprocessed dataset."""
    df = pd.read_csv(file_path)

    df["Is Account Takeover"] = pd.to_numeric(
        df["Is Account Takeover"],
        errors="raise"
    )

    print("EDA started.")
    print("Dataset shape:", df.shape)

    return df


def save_target_distribution(df):
    """Save and plot the target distribution."""

    counts = df["Is Account Takeover"].value_counts().sort_index()

    summary = pd.DataFrame({
        "Login Type": ["Normal", "Account Takeover"],
        "Count": [
            int(counts.get(0, 0)),
            int(counts.get(1, 0))
        ]
    })

    summary.to_csv(
        TABLE_DIR / "eda_target_distribution.csv",
        index=False
    )

    plt.figure(figsize=(7, 5))
    sns.barplot(
        data=summary,
        x="Login Type",
        y="Count"
    )
    plt.title("Distribution of Login Types")
    plt.xlabel("Login Type")
    plt.ylabel("Number of Records")
    plt.tight_layout()
    plt.savefig(
        FIGURE_DIR / "target_distribution.png",
        dpi=300
    )
    plt.close()


def analyze_login_hour(df):
    """Analyze takeover counts and rates by login hour."""

    summary = (
        df.groupby("Login Hour")["Is Account Takeover"]
        .agg(["count", "sum", "mean"])
        .reset_index()
    )

    summary.columns = [
        "Login Hour",
        "Total Logins",
        "Takeover Count",
        "Takeover Rate"
    ]

    summary["Takeover Rate (%)"] = (
        summary["Takeover Rate"] * 100
    )

    summary.to_csv(
        TABLE_DIR / "eda_login_hour.csv",
        index=False
    )

    plt.figure(figsize=(10, 5))
    sns.barplot(
        data=summary,
        x="Login Hour",
        y="Takeover Count"
    )
    plt.title("Account Takeovers by Login Hour")
    plt.xlabel("Login Hour (0–23)")
    plt.ylabel("Number of Takeover Records")
    plt.tight_layout()
    plt.savefig(
        FIGURE_DIR / "takeovers_by_hour.png",
        dpi=300
    )
    plt.close()


def analyze_day_of_week(df):
    """Analyze takeover counts and rates by weekday."""

    day_names = {
        0: "Monday",
        1: "Tuesday",
        2: "Wednesday",
        3: "Thursday",
        4: "Friday",
        5: "Saturday",
        6: "Sunday"
    }

    summary = (
        df.groupby("Login Day of Week")["Is Account Takeover"]
        .agg(["count", "sum", "mean"])
        .reset_index()
    )

    summary.columns = [
        "Login Day of Week",
        "Total Logins",
        "Takeover Count",
        "Takeover Rate"
    ]

    summary["Day"] = summary["Login Day of Week"].map(day_names)
    summary["Takeover Rate (%)"] = (
        summary["Takeover Rate"] * 100
    )

    summary.to_csv(
        TABLE_DIR / "eda_day_of_week.csv",
        index=False
    )

    plt.figure(figsize=(10, 5))
    sns.barplot(
        data=summary,
        x="Day",
        y="Takeover Count",
        order=[
            "Monday", "Tuesday", "Wednesday",
            "Thursday", "Friday", "Saturday", "Sunday"
        ]
    )
    plt.title("Account Takeovers by Day of Week")
    plt.xlabel("Day of Week")
    plt.ylabel("Number of Takeover Records")
    plt.xticks(rotation=30)
    plt.tight_layout()
    plt.savefig(
        FIGURE_DIR / "takeovers_by_day.png",
        dpi=300
    )
    plt.close()


def analyze_device_type(df):
    """Analyze takeover counts and rates by device type."""

    summary = (
        df.groupby("Device Type")["Is Account Takeover"]
        .agg(["count", "sum", "mean"])
        .reset_index()
    )

    summary.columns = [
        "Device Type",
        "Total Logins",
        "Takeover Count",
        "Takeover Rate"
    ]

    summary["Takeover Rate (%)"] = (
        summary["Takeover Rate"] * 100
    )

    summary.to_csv(
        TABLE_DIR / "eda_device_type.csv",
        index=False
    )

    plt.figure(figsize=(8, 5))
    sns.barplot(
        data=summary,
        x="Device Type",
        y="Takeover Count"
    )
    plt.title("Account Takeovers by Device Type")
    plt.xlabel("Device Type")
    plt.ylabel("Number of Takeover Records")
    plt.xticks(rotation=25)
    plt.tight_layout()
    plt.savefig(
        FIGURE_DIR / "takeovers_by_device.png",
        dpi=300
    )
    plt.close()


def analyze_attack_ip(df):
    """Compare takeover rates for Attack IP values."""

    summary = (
        df.groupby("Is Attack IP")["Is Account Takeover"]
        .agg(["count", "sum", "mean"])
        .reset_index()
    )

    summary.columns = [
        "Is Attack IP",
        "Total Logins",
        "Takeover Count",
        "Takeover Rate"
    ]

    summary["Takeover Rate (%)"] = (
        summary["Takeover Rate"] * 100
    )

    summary.to_csv(
        TABLE_DIR / "eda_attack_ip.csv",
        index=False
    )

    plt.figure(figsize=(7, 5))
    sns.barplot(
        data=summary,
        x="Is Attack IP",
        y="Takeover Rate (%)"
    )
    plt.title("Takeover Rate by Attack IP Status")
    plt.xlabel("Is Attack IP")
    plt.ylabel("Takeover Rate (%)")
    plt.tight_layout()
    plt.savefig(
        FIGURE_DIR / "takeover_rate_by_attack_ip.png",
        dpi=300
    )
    plt.close()


def analyze_rtt_missingness(df):
    """Analyze missing RTT values by target class."""

    summary = (
        df.groupby("Is Account Takeover")["RTT Missing"]
        .agg(["count", "sum", "mean"])
        .reset_index()
    )

    summary["RTT Missing Rate (%)"] = (
        summary["mean"] * 100
    )

    summary.to_csv(
        TABLE_DIR / "eda_rtt_missingness.csv",
        index=False
    )

    plt.figure(figsize=(7, 5))
    sns.barplot(
        data=summary,
        x="Is Account Takeover",
        y="RTT Missing Rate (%)"
    )
    plt.title("RTT Missingness by Login Type")
    plt.xlabel("Is Account Takeover (0 = Normal, 1 = Takeover)")
    plt.ylabel("RTT Missing Rate (%)")
    plt.tight_layout()
    plt.savefig(
        FIGURE_DIR / "rtt_missingness_by_target.png",
        dpi=300
    )
    plt.close()


def analyze_correlations(df):
    """Save and plot correlations for numerical variables."""

    numeric_columns = [
        "Round-Trip Time [ms]",
        "ASN",
        "Login Hour",
        "Login Day of Week",
        "Login Month",
        "Is Weekend",
        "RTT Missing",
        "Is Attack IP",
        "Is Account Takeover"
    ]

    numeric_columns = [
        col for col in numeric_columns
        if col in df.columns
    ]

    correlation = df[numeric_columns].corr()

    # Save row labels as the index, not as an extra column.
    correlation.to_csv(
        TABLE_DIR / "eda_correlation_matrix.csv",
        index=True
    )

    # Read back with the first column treated as row labels.
    # This prevents an Unnamed: 0 column from appearing.
    correlation_check = pd.read_csv(
        TABLE_DIR / "eda_correlation_matrix.csv",
        index_col=0
    )

    plt.figure(figsize=(10, 7))
    sns.heatmap(
        correlation_check,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0
    )
    plt.title("Correlation Matrix of Numerical Features")
    plt.tight_layout()
    plt.savefig(
        FIGURE_DIR / "numerical_correlation_matrix.png",
        dpi=300
    )
    plt.close()


def main():
    df = load_dataset(INPUT_FILE)

    print("\nTarget distribution:")
    print(df["Is Account Takeover"].value_counts().sort_index())

    save_target_distribution(df)
    analyze_login_hour(df)
    analyze_day_of_week(df)
    analyze_device_type(df)
    analyze_attack_ip(df)
    analyze_rtt_missingness(df)
    analyze_correlations(df)

    print("\nEDA completed successfully.")
    print("Tables saved to:", TABLE_DIR)
    print("Figures saved to:", FIGURE_DIR)

    # Verify that the correlation matrix has no extra column.
    correlation = pd.read_csv(
        TABLE_DIR / "eda_correlation_matrix.csv",
        index_col=0
    )

    print("\nCorrelation matrix shape:", correlation.shape)
    print("Correlation matrix columns:")
    print(correlation.columns.tolist())


if __name__ == "__main__":
    main()
