
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_FILE = BASE_DIR / "data" / "samples" / "current_user_history_sample.csv"
RESULT_FILE = BASE_DIR / "results" / "tables" / "statistical_test_results.csv"
FIGURE_DIR = BASE_DIR / "results" / "figures"

FIGURE_DIR.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------
# Figure 1: Cramer's V effect sizes
# --------------------------------------------------
results = pd.read_csv(RESULT_FILE)

categorical = results[
    results["Effect Size Name"].astype(str).str.strip().eq("Cramer's V")
].copy()

if not categorical.empty:
    categorical = categorical.sort_values("Effect Size")

    plt.figure(figsize=(9, 5))
    plt.barh(categorical["Feature"], categorical["Effect Size"])
    plt.xlabel("Cramer's V")
    plt.ylabel("Categorical Feature")
    plt.title("Effect Sizes of Categorical Login Features")
    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "statistical_categorical_effect_sizes.png",
        dpi=300,
        bbox_inches="tight"
    )
    plt.show()
    plt.close()
else:
    print("No Cramer's V results were found in the results CSV.")

# --------------------------------------------------
# Figure 2: Login-time feature distributions
# --------------------------------------------------
df = pd.read_csv(DATA_FILE)

df["Login Timestamp"] = pd.to_datetime(
    df["Login Timestamp"], errors="coerce"
)
df["Is Account Takeover"] = (
    df["Is Account Takeover"]
    .astype(str).str.strip().str.lower()
    .map({"true": True, "false": False})
)

df = df.dropna(subset=["Login Timestamp", "Is Account Takeover"])

df["Login Hour"] = df["Login Timestamp"].dt.hour
df["Day of Week"] = df["Login Timestamp"].dt.day_of_week
df["Day of Month"] = df["Login Timestamp"].dt.day

features = ["Login Hour", "Day of Week", "Day of Month"]
fig, axes = plt.subplots(1, 3, figsize=(13, 5))

for ax, feature in zip(axes, features):
    normal = df.loc[
        df["Is Account Takeover"] == False, feature
    ].dropna()

    takeover = df.loc[
        df["Is Account Takeover"] == True, feature
    ].dropna()

    ax.boxplot(
        [normal, takeover],
        tick_labels=["Normal", "Takeover"]
    )
    ax.set_title(feature)
    ax.set_ylabel("Value")
    ax.grid(axis="y", alpha=0.3)

fig.suptitle("Login-Time Features by Login Type")
fig.tight_layout()

fig.savefig(
    FIGURE_DIR / "statistical_login_time_boxplots.png",
    dpi=300,
    bbox_inches="tight"
)
plt.show()
plt.close()

print("Visualizations saved in:", FIGURE_DIR)
