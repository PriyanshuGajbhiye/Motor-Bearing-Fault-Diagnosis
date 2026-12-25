from pathlib import Path

import numpy as np

import pandas as pd

from scipy.io import loadmat

from feature_extraction import extract_features

from prepare_data import FEATURE_COLUMNS


ROOT = Path(__file__).resolve().parent.parent

RAW_DIR = ROOT / "data" / "raw"

FS = 48000

WINDOW_SIZE = 9600


GAINS = [

    0.50,

    0.75,

    1.00,

    1.25,

    1.50

]


# Validation recording identifiers
VALIDATION_KEYS = {

    "normal_load2": "X099_DE_time",

    "inner_load2": "X111_DE_time",

    "outer_load2": "X137_DE_time"

}


def build_gain_datasets(val_df):

    # Check that only validation data is supplied
    if set(val_df["motor_load_hp"]) != {2}:

        raise ValueError(

            "Only the 2 HP validation "

            "recordings are permitted."

        )


    # Load original validation recordings
    recordings = {}

    for name, key in VALIDATION_KEYS.items():

        data = loadmat(

            RAW_DIR / f"{name}.mat"

        )

        recordings[name] = np.asarray(

            data[key],

            dtype=np.float64

        ).ravel()


    gain_datasets = {}


    for gain in GAINS:

        rows = []


        for row in val_df.itertuples():

            signal = recordings[

                row.recording_id

            ]

            start = int(row.start_sample)

            end = start + WINDOW_SIZE

            window = signal[start:end]


            if len(window) != WINDOW_SIZE:

                raise ValueError(

                    "Incomplete validation window."

                )


            # Simulate amplitude variation
            modified_window = gain * window


            # Re-extract all features
            features = extract_features(

                modified_window,

                FS

            )

            rows.append(features)


        features_df = pd.DataFrame(

            rows,

            columns=FEATURE_COLUMNS,

            index=val_df.index

        )


        if not np.isfinite(

            features_df.to_numpy()

        ).all():

            raise ValueError(

                f"Invalid values for gain {gain}"

            )


        gain_datasets[gain] = features_df

        print(

            f"Gain {gain:.2f}x: "

            f"{features_df.shape}"

        )


    # Check that unity gain reproduces
    # our existing validation features
    np.testing.assert_allclose(

        gain_datasets[1.0].to_numpy(),

        val_df[FEATURE_COLUMNS].to_numpy(),

        rtol=1e-6,

        atol=1e-8

    )

    print(

        "PASS: Unity gain reproduces "

        "the original validation features."

    )


    return gain_datasets


if __name__ == "__main__":

    from prepare_data import load_splits

    from feature_groups import (
        GAIN_INVARIANT_FEATURES
    )


    _, val_df, _ = load_splits()


    datasets = build_gain_datasets(

        val_df

    )


    reference = datasets[1.0]


    print(

        "\nChecking theoretical "

        "gain invariance..."

    )


    # Verify amplitude scaling and invariance
    for gain, df in datasets.items():

        rms_error = np.max(

            np.abs(

                df["rms"]

                - gain * reference["rms"]

            )

        )


        invariant_error = np.max(

            np.abs(

                df[GAIN_INVARIANT_FEATURES]

                - reference[GAIN_INVARIANT_FEATURES]

            ).to_numpy()

        )


        print(

            f"Gain {gain:.2f}x | "

            f"RMS scaling error: {rms_error:.2e} | "

            f"Invariant feature error: "

            f"{invariant_error:.2e}"

        )


        np.testing.assert_allclose(

            df["rms"],

            gain * reference["rms"],

            rtol=1e-6,

            atol=1e-8

        )


        np.testing.assert_allclose(

            df[GAIN_INVARIANT_FEATURES],

            reference[GAIN_INVARIANT_FEATURES],

            rtol=1e-6,

            atol=1e-8

        )


    print(

        "\nAll gain invariance tests passed."

    )