
from pathlib import Path
import sys
import shutil
import importlib.metadata


def main():
    project_dir = Path(__file__).resolve().parent.parent

    print("=" * 55)
    print("RBA FDS PROJECT - SETUP CHECK")
    print("=" * 55)

    # 1. Python version
    print("\n1. PYTHON")
    print("Version:", sys.version.split()[0])
    print("Executable:", sys.executable)

    # 2. Required libraries
    print("\n2. LIBRARIES")

    packages = [
        "numpy",
        "pandas",
        "pyarrow",
        "matplotlib",
        "seaborn",
        "scipy",
        "scikit-learn",
        "joblib",
        "psutil",
        "statsmodels",
    ]

    missing = []

    for package in packages:
        try:
            version = importlib.metadata.version(package)
            print(f"{package}: installed ({version})")
        except importlib.metadata.PackageNotFoundError:
            print(f"{package}: MISSING")
            missing.append(package)

    # 3. Required folders
    print("\n3. PROJECT FOLDERS")

    folders = [
        "data/original",
        "data/processed",
        "data/samples",
        "src",
        "results/tables",
        "results/figures",
        "results/model_metrics",
        "logs",
    ]

    for folder in folders:
        path = project_dir / folder
        print(f"{folder}: {'OK' if path.is_dir() else 'MISSING'}")

    # 4. Archive location
    print("\n4. ORIGINAL DATASET")

    archive = project_dir / "data" / "original" / "archive.zip"

    if archive.is_file():
        size_gb = archive.stat().st_size / (1024 ** 3)
        print("archive.zip: FOUND")
        print(f"Archive size: {size_gb:.3f} GB")
    else:
        print("archive.zip: NOT FOUND")
        print("Check the filename and location.")

    # 5. Disk space
    print("\n5. STORAGE")

    disk = shutil.disk_usage(project_dir)
    free_gb = disk.free / (1024 ** 3)

    print(f"Free space on project drive: {free_gb:.2f} GB")

    # 6. Summary
    print("\n6. SUMMARY")

    if missing:
        print("Some libraries are missing:", ", ".join(missing))
    elif not archive.is_file():
        print("Libraries are ready, but the archive needs checking.")
    else:
        print("Libraries and archive checks passed.")

    print("\nNo dataset records were read or extracted.")
    print("Setup check completed.")


if __name__ == "__main__":
    main()
