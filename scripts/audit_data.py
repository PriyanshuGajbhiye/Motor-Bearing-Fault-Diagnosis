from pathlib import Path

import hashlib
import numpy as np

from scipy.io import loadmat


ROOT = Path(__file__).resolve().parent.parent

RAW_DIR = ROOT / "data" / "raw"


# Expected experimental identifiers
EXPECTED_IDS = {
    "normal_load0": 97,
    "normal_load1": 98,
    "normal_load2": 99,
    "normal_load3": 100,

    "inner_load0": 109,
    "inner_load1": 110,
    "inner_load2": 111,
    "inner_load3": 112,

    "outer_load0": 135,
    "outer_load1": 136,
    "outer_load2": 137,
    "outer_load3": 138
}


seen_hashes = {}

print("Auditing raw recordings...\n")


for name, experiment_id in EXPECTED_IDS.items():

    file_path = RAW_DIR / f"{name}.mat"

    data = loadmat(file_path)

    key = f"X{experiment_id:03d}_DE_time"

    if key not in data:

        raise ValueError(
            f"Expected variable missing: {key}"
        )

    signal = np.asarray(
        data[key],
        dtype=np.float64
    ).ravel()

    if not np.isfinite(signal).all():

        raise ValueError(
            f"Invalid measurements in {name}"
        )

    # Generate a digital fingerprint
    signal_hash = hashlib.sha256(
        signal.tobytes()
    ).hexdigest()

    if signal_hash in seen_hashes:

        raise ValueError(
            f"Duplicate signals detected: "
            f"{name} and "
            f"{seen_hashes[signal_hash]}"
        )

    seen_hashes[signal_hash] = name

    print(
        f"{name:18s} | "
        f"{key:15s} | "
        f"{len(signal):7d} samples | PASS"
    )


print("\nAll recordings passed the data audit.")

print("Unique signals:", len(seen_hashes))