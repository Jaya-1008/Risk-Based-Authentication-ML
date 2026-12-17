
import pandas as pd

data = pd.read_csv(
    "data/samples/current_user_history_sample.csv",
    low_memory=False
)

# Convert the target into Boolean values
data["Is Account Takeover"] = (
    data["Is Account Takeover"]
    .astype(str)
    .str.strip()
    .str.lower()
    .map({
        "true": True,
        "false": False,
        "1": True,
        "0": False
    })
)

# Convert login timestamp into datetime
data["Login Timestamp"] = pd.to_datetime(
    data["Login Timestamp"],
    errors="coerce"
)

# Create numerical time features
data["Login Hour"] = data["Login Timestamp"].dt.hour
data["Day of Week"] = data["Login Timestamp"].dt.dayofweek
data["Day of Month"] = data["Login Timestamp"].dt.day

features = [
    "Round-Trip Time [ms]",
    "Login Hour",
    "Day of Week",
    "Day of Month"
]

print("=" * 60)
print("CHECKING NUMERICAL FEATURES")
print("=" * 60)

for feature in features:
    print(f"\nFeature: {feature}")

    for label, value in [
        ("Normal", False),
        ("Takeover", True)
    ]:
        group = pd.to_numeric(
            data.loc[
                data["Is Account Takeover"] == value,
                feature
            ],
            errors="coerce"
        ).dropna()

        print(
            f"{label}: valid observations = {len(group)}, "
            f"mean = {group.mean() if len(group) else 'N/A'}"
        )

print("\nCheck completed.")
