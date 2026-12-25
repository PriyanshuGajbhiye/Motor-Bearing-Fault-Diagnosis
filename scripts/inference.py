from pathlib import Path

from time import perf_counter

import argparse

import joblib

import numpy as np

import pandas as pd

from scipy.io import loadmat

from feature_extraction import extract_features


# ==========================
# Project directories
# ==========================

ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = (

    ROOT

    / "models"

    / "bearing_fault_model.joblib"

)


# ==========================
# Load saved model
# ==========================

def load_artifact(model_path=MODEL_PATH):

    model_path = Path(model_path)


    if not model_path.exists():

        raise FileNotFoundError(

            f"Model not found: {model_path}"

        )


    # Load only a trusted model artifact
    artifact = joblib.load(model_path)


    required_keys = {

        "model",

        "model_name",

        "features",

        "sampling_frequency",

        "window_size",

        "class_names"

    }


    if not required_keys.issubset(

        artifact.keys()

    ):

        raise ValueError(

            "Invalid model artifact."

        )


    return artifact


# ==========================
# Read MATLAB vibration data
# ==========================

def read_mat_signal(

    source,

    variable_name=None

):

    data = loadmat(source)


    matching_keys = [

        key for key in data

        if key.endswith("_DE_time")

    ]


    # Explicitly provided variable
    if variable_name is not None:

        if variable_name not in matching_keys:

            raise ValueError(

                f"Invalid drive-end variable: "

                f"{variable_name}. "

                f"Available keys: {matching_keys}"

            )

        selected_key = variable_name


    # Automatically select unique key
    elif len(matching_keys) == 1:

        selected_key = matching_keys[0]


    else:

        raise ValueError(

            "Cannot uniquely identify the "

            "drive-end signal. "

            f"Available keys: {matching_keys}. "

            "Specify the correct variable."

        )


    raw = np.asarray(

        data[selected_key]

    )


    if np.iscomplexobj(raw):

        raise ValueError(

            "Complex-valued signal not supported."

        )


    if raw.ndim > 2 or (

        raw.ndim == 2

        and 1 not in raw.shape

    ):

        raise ValueError(

            "Expected a single-channel signal."

        )


    signal = raw.astype(

        np.float64

    ).ravel()


    if not np.isfinite(signal).all():

        raise ValueError(

            "Signal contains invalid values."

        )


    return signal, selected_key


# ==========================
# Extract window features
# ==========================

def extract_recording_features(

    signal,

    artifact,

    sampling_frequency

):

    required_fs = artifact[

        "sampling_frequency"

    ]


    if sampling_frequency != required_fs:

        raise ValueError(

            f"Expected {required_fs} Hz sampling "

            f"frequency, received "

            f"{sampling_frequency} Hz."

        )


    signal = np.asarray(signal)


    if np.iscomplexobj(signal):

        raise ValueError(

            "Complex-valued signal not supported."

        )


    if signal.ndim != 1:

        raise ValueError(

            "Expected a one-dimensional signal."

        )


    signal = signal.astype(np.float64)


    if not np.isfinite(signal).all():

        raise ValueError(

            "Invalid signal measurements."

        )


    window_size = artifact["window_size"]

    features = artifact["features"]


    if len(signal) < window_size:

        raise ValueError(

            f"At least {window_size} samples "

            "are required."

        )


    rows = []

    starts = []


    # Use non-overlapping windows
    for start in range(

        0,

        len(signal) - window_size + 1,

        window_size

    ):

        end = start + window_size

        window = signal[start:end]


        extracted = extract_features(

            window,

            sampling_frequency

        )


        rows.append({

            feature: extracted[feature]

            for feature in features

        })


        starts.append(start)


    X = pd.DataFrame(

        rows,

        columns=features

    )


    if not np.isfinite(

        X.to_numpy()

    ).all():

        raise ValueError(

            "Non-finite extracted features."

        )


    metadata = pd.DataFrame({

        "window_id": np.arange(len(rows)),

        "start_sample": starts,

        "start_time_seconds":

            np.asarray(starts)

            / sampling_frequency,

        "end_time_seconds":

            (

                np.asarray(starts)

                + window_size

            )

            / sampling_frequency

    })


    return X, metadata


# ==========================
# Predict a complete signal
# ==========================

def predict_signal(

    signal,

    artifact,

    sampling_frequency

):

    pipeline_start = perf_counter()


    # Extract features
    feature_start = perf_counter()


    X, metadata = extract_recording_features(

        signal,

        artifact,

        sampling_frequency

    )


    feature_time_ms = (

        perf_counter() - feature_start

    ) * 1000


    # Run classifier
    prediction_start = perf_counter()


    predictions = artifact["model"].predict(

        X

    )


    prediction_time_ms = (

        perf_counter() - prediction_start

    ) * 1000


    class_names = artifact["class_names"]


    result = metadata.copy()


    result["predicted_label"] = predictions


    result["predicted_class"] = [

        class_names[int(label)]

        for label in predictions

    ]


    # Count predicted classes
    label_counts = pd.Series(

        predictions

    ).value_counts()


    max_votes = int(

        label_counts.max()

    )


    winners = [

        int(label)

        for label, count in label_counts.items()

        if count == max_votes

    ]


    # Avoid silently resolving a recording-level tie
    if len(winners) == 1:

        final_prediction = class_names[

            winners[0]

        ]

        final_label = winners[0]

    else:

        final_prediction = "Inconclusive - tied votes"

        final_label = None


    counts = {

        name: int(

            label_counts.get(label, 0)

        )

        for label, name in class_names.items()

    }


    total_time_ms = (

        perf_counter() - pipeline_start

    ) * 1000


    summary = {

        "model": artifact["model_name"],

        "predicted_condition": final_prediction,

        "predicted_label": final_label,

        "total_samples": len(signal),

        "total_windows": len(result),

        "discarded_samples":

            len(signal)

            - len(result) * artifact["window_size"],

        "class_counts": counts,

        "majority_vote_share":

            max_votes / len(result),

        "feature_extraction_ms":

            feature_time_ms,

        "classifier_prediction_ms":

            prediction_time_ms,

        "pipeline_time_ms":

            total_time_ms,

        "pipeline_ms_per_window":

            total_time_ms / len(result)

    }


    return result, X, summary


# ==========================
# Command-line interface
# ==========================

def main():

    parser = argparse.ArgumentParser(

        description="Motor bearing fault diagnosis"

    )


    parser.add_argument(

        "file",

        help="Path to MATLAB vibration file"

    )


    parser.add_argument(

        "--variable",

        default=None,

        help="MATLAB drive-end variable name"

    )


    parser.add_argument(

        "--fs",

        type=int,

        required=True,

        help="Input sampling frequency in Hz"

    )


    args = parser.parse_args()


    artifact = load_artifact()


    signal, variable = read_mat_signal(

        args.file,

        args.variable

    )


    predictions, _, summary = predict_signal(

        signal,

        artifact,

        args.fs

    )


    print("\nSelected MATLAB variable:", variable)

    print("\nBearing Diagnosis Results:")

    print("-" * 50)


    for key, value in summary.items():

        print(f"{key}: {value}")


    output_path = (

        ROOT

        / "results"

        / "inference_demo.csv"

    )


    output_path.parent.mkdir(

        exist_ok=True

    )


    predictions.to_csv(

        output_path,

        index=False

    )


    print("\nPredictions saved to:")

    print(output_path)


if __name__ == "__main__":

    main()