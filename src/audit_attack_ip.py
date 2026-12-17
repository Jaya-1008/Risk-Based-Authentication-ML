
from pathlib import Path
from zipfile import ZipFile
import pandas as pd


def main():
    project_dir = Path(__file__).resolve().parent.parent
    archive_path = project_dir / "data" / "original" / "archive.zip"
    output_dir = project_dir / "results" / "tables"
    output_dir.mkdir(parents=True, exist_ok=True)

    columns = ["Is Attack IP", "Is Account Takeover"]
    results = {}

    print("Auditing the relationship between attack IP and account takeover...")

    with ZipFile(archive_path, "r") as archive:
        with archive.open("rba-dataset.csv") as csv_file:
            for chunk in pd.read_csv(
                csv_file,
                usecols=columns,
                chunksize=200_000,
                low_memory=False,
            ):
                table = pd.crosstab(
                    chunk["Is Attack IP"],
                    chunk["Is Account Takeover"],
                )

                for attack_ip, row in table.iterrows():
                    for takeover, count in row.items():
                        key = (str(attack_ip), str(takeover))
                        results[key] = results.get(key, 0) + int(count)

    output = pd.DataFrame(
        [
            {
                "Is Attack IP": attack_ip,
                "Is Account Takeover": takeover,
                "Count": count,
            }
            for (attack_ip, takeover), count in results.items()
        ]
    )

    output.to_csv(
        output_dir / "attack_ip_target_crosstab.csv",
        index=False,
    )

    print("\nCounts:")
    print(output.to_string(index=False))

    # Calculate the takeover rate for each attack-IP group
    pivot = output.pivot(
        index="Is Attack IP",
        columns="Is Account Takeover",
        values="Count",
    ).fillna(0)

    for column in ["False", "True"]:
        if column not in pivot.columns:
            pivot[column] = 0

    pivot["Total"] = pivot["False"] + pivot["True"]
    pivot["Takeover_Rate_Percent"] = (
        pivot["True"] / pivot["Total"] * 100
    )

    print("\nTakeover rate by attack-IP status:")
    print(pivot.to_string())

    print("\nSaved: results/tables/attack_ip_target_crosstab.csv")


if __name__ == "__main__":
    main()
