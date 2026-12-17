
from pathlib import Path
import zipfile


def main():
    project_dir = Path(__file__).resolve().parent.parent
    archive_path = project_dir / "data" / "original" / "archive.zip"

    print("=" * 70)
    print("RBA DATASET - ZIP ARCHIVE INSPECTION")
    print("=" * 70)

    if not archive_path.is_file():
        print("ERROR: archive.zip was not found.")
        return

    with zipfile.ZipFile(archive_path, "r") as archive:
        members = archive.infolist()

        print(f"\nArchive: {archive_path.name}")
        print(f"Number of files and folders: {len(members)}")

        total_compressed = 0
        total_uncompressed = 0

        print("\nCONTENTS")
        print("-" * 70)

        for item in members:
            compressed_mb = item.compress_size / (1024 ** 2)
            uncompressed_mb = item.file_size / (1024 ** 2)

            total_compressed += item.compress_size
            total_uncompressed += item.file_size

            kind = "DIR " if item.is_dir() else "FILE"

            print(
                f"{kind} | {item.filename} | "
                f"Compressed: {compressed_mb:.2f} MB | "
                f"Uncompressed: {uncompressed_mb:.2f} MB"
            )

        print("\nTOTALS")
        print("-" * 70)
        print(f"Compressed size: {total_compressed / (1024 ** 3):.3f} GB")
        print(f"Uncompressed size: {total_uncompressed / (1024 ** 3):.3f} GB")

        print("\nCSV FILES")
        csv_files = [
            item for item in members
            if not item.is_dir()
            and item.filename.lower().endswith(".csv")
        ]

        if csv_files:
            for item in csv_files:
                print(f"- {item.filename}")
        else:
            print("No CSV files found in the archive.")

    print("\nInspection complete. Nothing was extracted.")


if __name__ == "__main__":
    main()
