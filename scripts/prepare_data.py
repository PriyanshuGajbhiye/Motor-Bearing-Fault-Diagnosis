from pathlib import Path

import numpy as np
import pandas as pd


# ==========================
# Project paths
# ==========================

ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = (
    ROOT
    / "data"
    / "processed"
    / "bearing_features.csv"
)


# ==========================
# Input feature columns
# ==========================

FEATURE_COLUMNS = [
    "mean",
    "std",
    "rms",
    "peak",
    "peak_to_peak",
    "crest_factor",
    "skewness",
    "kurtosis",
    "dominant_frequency",
    "spectral_centroid",
    "low_band_power_ratio",
    "mid_band_power_ratio",
    "high_band_power_ratio"
]


CLASS_NAMES = [
    "Healthy",
    "Inner Race Fault",
    "Outer Race Fault"
]


# ==========================
# Load and split the dataset
# ==========================

def load_splits():

    df = pd.read_csv(DATA_PATH)

    required_columns = FEATURE_COLUMNS + [
        "label",
        "recording_id",
        "motor_load_hp",
        "window_id"
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:

        raise ValueError(
            f"Missing columns: {missing_columns}"
        )

    if df[required_columns].isnull().any().any():

        raise ValueError(
            "Missing values found in dataset."
        )

    if not np.isfinite(
        df[FEATURE_COLUMNS].to_numpy()
    ).all():

        raise ValueError(
            "Non-finite feature values found."
        )

    if df.duplicated(
        subset=["recording_id", "window_id"]
    ).any():

        raise ValueError(
            "Duplicate recording-window IDs found."
        )

    if set(df["motor_load_hp"]) != {0, 1, 2, 3}:

        raise ValueError(
            "Unexpected motor load configuration."
        )

    if set(df["label"]) != {0, 1, 2}:

        raise ValueError(
            "Unexpected class labels."
        )


    # Training data: 0 HP and 1 HP
    train_df = df[
        df["motor_load_hp"].isin([0, 1])
    ].copy()


    # Validation data: 2 HP
    val_df = df[
        df["motor_load_hp"] == 2
    ].copy()


    # Test data: 3 HP
    test_df = df[
        df["motor_load_hp"] == 3
    ].copy()


    # ==========================
    # Verify recording separation
    # ==========================

    train_recordings = set(
        train_df["recording_id"]
    )

    val_recordings = set(
        val_df["recording_id"]
    )

    test_recordings = set(
        test_df["recording_id"]
    )


    assert train_recordings.isdisjoint(
        val_recordings
    )

    assert train_recordings.isdisjoint(
        test_recordings
    )

    assert val_recordings.isdisjoint(
        test_recordings
    )


    # Verify every split has all classes
    for name, split in [
        ("Training", train_df),
        ("Validation", val_df),
        ("Test", test_df)
    ]:

        assert set(split["label"]) == {0, 1, 2}, (
            f"Missing class in {name} data"
        )


    assert (
        len(train_df)
        + len(val_df)
        + len(test_df)
        == len(df)
    )


    return train_df, val_df, test_df


# ==========================
# Separate features and labels
# ==========================

def get_xy(df):

    X = df[FEATURE_COLUMNS].copy()

    y = df["label"].copy()

    return X, y


# ==========================
# Display dataset information
# ==========================

def main():

    train_df, val_df, test_df = load_splits()

    print("Dataset split successfully.\n")

    splits = [
        ("Training", train_df),
        ("Validation", val_df),
        ("Testing", test_df)
    ]


    for name, split in splits:

        X, y = get_xy(split)

        print("=" * 50)

        print(name, "dataset")

        print("=" * 50)

        print("Feature matrix shape:", X.shape)

        print("Target vector shape:", y.shape)

        print(
            "Motor loads:",
            sorted(
                split["motor_load_hp"].unique()
            )
        )

        print(
            "Recordings:",
            split["recording_id"].nunique()
        )

        print("\nClass distribution:")

        print(
            y.value_counts().sort_index()
        )

        print("\nRecording IDs:")

        for recording in sorted(
            split["recording_id"].unique()
        ):

            print(" -", recording)

        print()


    print(
        "PASS: No recording IDs shared "
        "between dataset splits."
    )

    print(
        "PASS: All classes present "
        "in every split."
    )

    print(
        "PASS: All input features are finite."
    )


if __name__ == "__main__":

    main()