
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parent.parent

INPUT_CSV = (
    PROJECT_ROOT / "results" / "tables"
    / "model_comparison_results.csv"
)

OUTPUT_CSV = (
    PROJECT_ROOT / "results" / "tables"
    / "pareto_analysis.csv"
)

OUTPUT_PNG = (
    PROJECT_ROOT / "results" / "figures"
    / "pareto_analysis.png"
)


def main():
    df = pd.read_csv(INPUT_CSV)

    # Calculate false positive rate.
    df["FPR"] = (
        df["False Positives"]
        / (df["False Positives"] + df["True Negatives"])
    )

    # Objectives: maximize AP and recall; minimize FPR.
    objectives = df[
        ["Average Precision (PR-AUC)", "Recall", "FPR"]
    ].to_numpy()

    pareto = []

    for i in range(len(df)):
        dominated = False

        for j in range(len(df)):
            if i == j:
                continue

            # Convert all objectives into maximization form.
            candidate = [
                objectives[j, 0],
                objectives[j, 1],
                -objectives[j, 2]
            ]

            current = [
                objectives[i, 0],
                objectives[i, 1],
                -objectives[i, 2]
            ]

            at_least_as_good = all(
                a >= b for a, b in zip(candidate, current)
            )

            strictly_better = any(
                a > b for a, b in zip(candidate, current)
            )

            if at_least_as_good and strictly_better:
                dominated = True
                break

        pareto.append(not dominated)

    df["Pareto_Optimal"] = pareto

    df = df.sort_values(
        ["Pareto_Optimal", "Average Precision (PR-AUC)"],
        ascending=[False, False]
    )

    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PNG.parent.mkdir(parents=True, exist_ok=True)

    df.to_csv(OUTPUT_CSV, index=False)

    print("\nPARETO-OPTIMAL MODELS")
    print(
        df.loc[
            df["Pareto_Optimal"],
            [
                "Sampling Method",
                "Model",
                "Average Precision (PR-AUC)",
                "Precision",
                "Recall",
                "FPR"
            ]
        ].to_string(index=False)
    )

    # Plot all models; highlight the Pareto-optimal ones.
    plt.figure(figsize=(10, 6))

    for is_pareto, group in df.groupby("Pareto_Optimal"):
        plt.scatter(
            group["FPR"],
            group["Average Precision (PR-AUC)"],
            s=60,
            label="Pareto-optimal" if is_pareto else "Other models"
        )

    plt.xlabel("False Positive Rate (lower is better)")
    plt.ylabel("Average Precision (higher is better)")
    plt.title("Pareto Analysis of RBA Models")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUTPUT_PNG, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"\nCSV saved to: {OUTPUT_CSV}")
    print(f"Plot saved to: {OUTPUT_PNG}")


if __name__ == "__main__":
    main()
