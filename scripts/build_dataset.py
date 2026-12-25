from pathlib import Path

import numpy as np
import pandas as pd

from scipy.io import loadmat

from feature_extraction import extract_features


# ==========================
# Project configuration
# ==========================

FS = 48000

WINDOW_DURATION = 0.2

WINDOW_SIZE = int(
    FS * WINDOW_DURATION
)

STRIDE = WINDOW_SIZE


# Project paths
PROJECT_ROOT = (
    Path(__file__).resolve().parent.parent
)

RAW_DATA_DIR = (
    PROJECT_ROOT / "data" / "raw"
)

PROCESSED_DATA_DIR = (
    PROJECT_ROOT / "data" / "processed"
)


# Class mapping
CLASS_MAPPING = {
    "normal": 0,
    "inner": 1,
    "outer": 2
}

CLASS_NAMES = {
    0: "Healthy",
    1: "Inner Race Fault",
    2: "Outer Race Fault"
}


# ==========================
# Load vibration recording
# ==========================

def load_signal(file_path):

    data = loadmat(file_path)

    # Expected experiment IDs for healthy recordings
    normal_ids = {
        "normal_load0": 97,
        "normal_load1": 98,
        "normal_load2": 99,
        "normal_load3": 100
    }

    matching_keys = [
        key for key in data
        if key.endswith("_DE_time")
    ]

    # Select the correct experimental recording
    if file_path.stem in normal_ids:

        experiment_id = normal_ids[file_path.stem]

        expected_key = (
            f"X{experiment_id:03d}_DE_time"
        )

        if expected_key in data:

            selected_key = expected_key

        else:

            raise ValueError(
                f"Expected key {expected_key} not found "
                f"in {file_path.name}. "
                f"Available drive-end keys: {matching_keys}"
            )

    elif len(matching_keys) == 1:

        selected_key = matching_keys[0]

    else:

        raise ValueError(
            f"Cannot uniquely identify drive-end signal "
            f"in {file_path.name}. "
            f"Available keys: {matching_keys}"
        )

    # Extract the selected signal
    signal = np.asarray(
        data[selected_key],
        dtype=np.float64
    ).ravel()

    # Validate the signal
    if not np.isfinite(signal).all():

        raise ValueError(
            f"Invalid values in {file_path.name}"
        )

    if len(signal) < WINDOW_SIZE:

        raise ValueError(
            f"Recording too short: {file_path.name}"
        )

    print(
        f"Selected variable: "
        f"{selected_key}"
    )

    return signal

# ==========================
# Main dataset construction
# ==========================

def main():

    PROCESSED_DATA_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    rows = []

    print("Building vibration dataset...")

    print("Sampling frequency:", FS)

    print("Window size:", WINDOW_SIZE)

    print("Stride:", STRIDE)

    print()


    # Process each bearing condition
    for condition, label in CLASS_MAPPING.items():

        # Process each load
        for load in range(4):

            file_name = (
                f"{condition}_load{load}.mat"
            )

            file_path = (
                RAW_DATA_DIR / file_name
            )

            # Check file availability
            if not file_path.exists():

                raise FileNotFoundError(
                    f"Missing file: {file_path}"
                )

            signal = load_signal(file_path)

            window_count = 0

            # Divide recording into windows
            for start in range(
                0,
                len(signal) - WINDOW_SIZE + 1,
                STRIDE
            ):

                end = start + WINDOW_SIZE

                window = signal[start:end]

                # Extract statistical features
                features = extract_features(
                    window,
                    FS
                )

                # Validate extracted features
                if not np.isfinite(
                    list(features.values())
                ).all():

                    raise ValueError(
                        f"Invalid features in "
                        f"{file_name}, window "
                        f"{window_count}"
                    )

                # Add metadata and target label
                features["recording_id"] = (
                    file_path.stem
                )

                features["motor_load_hp"] = load

                features["window_id"] = (
                    window_count
                )

                features["start_sample"] = start

                features["label"] = label

                features["class_name"] = (
                    CLASS_NAMES[label]
                )

                # Add this example to dataset
                rows.append(features)

                window_count += 1

            print(
                f"{file_name:22s} | "
                f"Samples: {len(signal):7d} | "
                f"Windows: {window_count:3d}"
            )


    # Convert rows into a table
    df = pd.DataFrame(rows)

    # Save dataset
    output_path = (
        PROCESSED_DATA_DIR
        / "bearing_features.csv"
    )

    df.to_csv(
        output_path,
        index=False
    )


    # Print summary
    print("\nDataset created successfully.")

    print("Dataset shape:", df.shape)

    print("\nClass distribution:")

    print(
        df["class_name"].value_counts()
    )

    print("\nLoad-wise class distribution:")

    print(
        pd.crosstab(
            df["motor_load_hp"],
            df["class_name"]
        )
    )

    print("\nMissing values:")

    print(
        df.isnull().sum()
    )

    print("\nDataset saved to:")

    print(output_path)


if __name__ == "__main__":

    main()