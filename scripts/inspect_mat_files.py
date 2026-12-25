from pathlib import Path
from scipy.io import whosmat

ROOT = Path(__file__).resolve().parent.parent
RAW_DATA_DIR = ROOT / "data" / "raw"

for file_path in sorted(RAW_DATA_DIR.glob("*.mat")):

    print("\n" + "=" * 60)
    print("File:", file_path.name)
    print("=" * 60)

    variables = whosmat(file_path)

    for name, shape, dtype in variables:

        print(
            f"{name:25s} | "
            f"Shape: {str(shape):18s} | "
            f"Type: {dtype}"
        )

    matching_keys = [
        name for name, shape, dtype in variables
        if name.endswith("_DE_time")
    ]

    print("Drive-end keys:", matching_keys)
    print("Number of matches:", len(matching_keys))