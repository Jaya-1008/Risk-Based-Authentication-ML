
from pathlib import Path
import zipfile
import csv
import io


def main():
    project_dir = Path(__file__).resolve().parent.parent
    archive_path = project_dir / "data" / "original" / "archive.zip"

    if not archive_path.is_file():
        print("ERROR: Dataset archive not found.")
        return

    with zipfile.ZipFile(archive_path, "r") as archive:

        # 1. Read documentation
        for filename in ["README.md", "RESULTS.md"]:
            print("\n" + "=" * 80)
            print(filename)
            print("=" * 80)

            try:
                with archive.open(filename) as file:
                    content = file.read().decode("utf-8", errors="replace")
                    print(content)
            except KeyError:
                print(f"{filename} was not found in the archive.")

        # 2. Inspect the CSV without extracting it
        csv_name = "rba-dataset.csv"

        print("\n" + "=" * 80)
        print("CSV SCHEMA")
        print("=" * 80)

        with archive.open(csv_name) as binary_file:
            with io.TextIOWrapper(
                binary_file, encoding="utf-8-sig", newline=""
            ) as text_file:

                reader = csv.reader(text_file)

                header = next(reader, None)

                if not header:
                    print("ERROR: CSV header is empty.")
                    return

                print(f"\nNumber of columns: {len(header)}")
                print("\nColumn names:")

                for number, column in enumerate(header, start=1):
                    print(f"{number}. {column}")

                # 3. Print only five data rows
                print("\n" + "=" * 80)
                print("FIRST 5 DATA RECORDS")
                print("=" * 80)

                for row_number, row in enumerate(reader, start=1):
                    print(f"\nRecord {row_number}:")

                    for column, value in zip(header, row):
                        # Prevent extremely long values from flooding output
                        display_value = value[:120]
                        if len(value) > 120:
                            display_value += "..."

                        print(f"  {column}: {display_value}")

                    if row_number == 5:
                        break

    print("\nInspection complete. The archive was not extracted.")


if __name__ == "__main__":
    main()
