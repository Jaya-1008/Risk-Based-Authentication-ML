
import pandas as pd

data = pd.read_csv(
    "data/samples/current_user_history_sample.csv",
    low_memory=False
)

target = (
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

rtt = pd.to_numeric(
    data["Round-Trip Time [ms]"],
    errors="coerce"
)

for label, value in [
    ("Normal", False),
    ("Takeover", True)
]:
    group = rtt[target == value]

    print(f"\n{label} logins")
    print("Total records:", len(group))
    print("Valid RTT values:", group.notna().sum())
    print("Missing RTT values:", group.isna().sum())
    print("Mean RTT:", group.mean())
