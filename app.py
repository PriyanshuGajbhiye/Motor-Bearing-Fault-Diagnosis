import sys
import io
import json
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

from scipy.io import whosmat


# ============================================================
# 1. Project paths and imports
# ============================================================

ROOT = Path(__file__).resolve().parent

sys.path.insert(0, str(ROOT / "scripts"))

from inference import (
    load_artifact,
    read_mat_signal,
    predict_signal
)

RAW_DIR = ROOT / "data" / "raw"
MODEL_PATH = ROOT / "models" / "bearing_fault_model.joblib"
METRICS_PATH = ROOT / "results" / "final_test_metrics.json"

CLASS_NAMES = [
    "Healthy",
    "Inner Race Fault",
    "Outer Race Fault"
]

CLASS_COLORS = {
    "Healthy": "#16a34a",
    "Inner Race Fault": "#f59e0b",
    "Outer Race Fault": "#dc2626"
}


# ============================================================
# 2. Page configuration
# ============================================================

st.set_page_config(
    page_title="BearingSense",
    page_icon="⚙️",
    layout="wide"
)

st.title("BearingSense")
st.subheader("Intelligent Motor Bearing Fault Diagnosis")

st.write(
    "Analyse motor vibration recordings using signal "
    "processing and machine learning."
)


# ============================================================
# 3. Load trained model
# ============================================================

@st.cache_resource
def get_model():
    return load_artifact(MODEL_PATH)


try:
    artifact = get_model()

except Exception as error:
    st.error(f"Unable to load trained model: {error}")
    st.stop()


expected_fs = int(artifact["sampling_frequency"])
window_size = int(artifact["window_size"])
selected_features = artifact["features"]


# ============================================================
# 4. Sidebar — Model information
# ============================================================

with st.sidebar:

    st.header("Model Information")

    st.success("Trained model loaded")

    st.write("**Algorithm:**", artifact["model_name"])

    st.write(
        "**Input features:**",
        len(selected_features)
    )

    st.write(
        "**Sampling frequency:**",
        f"{expected_fs:,} Hz"
    )

    st.write(
        "**Window duration:**",
        f"{window_size / expected_fs:.2f} seconds"
    )

    st.divider()

    st.subheader("Benchmark Performance")

    if METRICS_PATH.exists():

        with open(METRICS_PATH, "r") as file:
            metrics = json.load(file)

        st.metric(
            "Held-out test accuracy",
            f"{metrics['test_accuracy']:.2%}"
        )

        st.metric(
            "Test macro F1-score",
            f"{metrics['test_macro_f1']:.3f}"
        )

        st.metric(
            "Saved model size",
            f"{metrics['model_file_size_bytes'] / 1024:.2f} KiB"
        )

        st.caption(
            "Benchmark results: 150 windows from three "
            "CWRU recordings at 3 HP."
        )

    st.divider()

    with st.expander("Selected Features"):

        for feature in selected_features:
            st.write("- " + feature.replace("_", " ").title())

    st.caption(
        "Research prototype. Not validated for "
        "industrial safety-critical decisions."
    )


# ============================================================
# 5. Input source selection
# ============================================================

st.header("1. Select Vibration Recording")

sample_files = sorted(RAW_DIR.glob("*.mat"))

source_options = ["Upload a MATLAB file"]

if sample_files:
    source_options.append("Use a sample recording")

source = st.radio(
    "Data source",
    source_options,
    horizontal=True
)

raw_data = None
file_name = None

if source == "Upload a MATLAB file":

    uploaded_file = st.file_uploader(
        "Upload a vibration recording",
        type=["mat"]
    )

    if uploaded_file is not None:
        raw_data = uploaded_file.getvalue()
        file_name = uploaded_file.name

else:

    sample_file = st.selectbox(
        "Select a sample recording",
        sample_files,
        format_func=lambda path: path.name
    )

    raw_data = sample_file.read_bytes()
    file_name = sample_file.name


if raw_data is None:

    st.info(
        "Upload a MATLAB file or select a sample "
        "recording to begin diagnosis."
    )

    st.stop()


# ============================================================
# 6. Detect available MATLAB variables
# ============================================================

try:

    variables = whosmat(io.BytesIO(raw_data))

    signal_variables = [
        name
        for name, shape, dtype in variables
        if name.endswith("_DE_time")
    ]

except Exception as error:

    st.error(f"Unable to read MATLAB file: {error}")
    st.stop()


if not signal_variables:

    st.error(
        "No drive-end vibration variable ending in "
        "'_DE_time' was found in this file."
    )

    st.stop()


col1, col2 = st.columns(2)

with col1:

    variable_name = st.selectbox(
        "Drive-end vibration variable",
        signal_variables
    )

with col2:

    sampling_frequency = st.number_input(
        "Sampling frequency (Hz)",
        min_value=1,
        value=expected_fs,
        step=1000
    )


st.caption(
    "Confirm the actual sampling frequency from the "
    "dataset documentation. It is not automatically "
    "verified from the MATLAB file."
)

sampling_frequency = int(sampling_frequency)


# Identify the selected input so that previous results
# are not displayed for a different file or variable.

input_id = (
    file_name,
    hashlib.sha256(raw_data).hexdigest(),
    variable_name,
    sampling_frequency
)


# ============================================================
# 7. Execute diagnosis
# ============================================================

if st.button("Run Bearing Diagnosis", type="primary"):

    st.session_state.pop("diagnosis", None)

    try:

        with st.spinner("Analysing vibration signal..."):

            signal, selected_key = read_mat_signal(
                io.BytesIO(raw_data),
                variable_name
            )

            signal = np.asarray(
                signal,
                dtype=np.float64
            ).reshape(-1)

            if not np.all(np.isfinite(signal)):
                raise ValueError(
                    "Signal contains invalid values."
                )

            if len(signal) < window_size:
                raise ValueError(
                    f"Recording must contain at least "
                    f"{window_size} samples."
                )

            if np.ptp(signal) == 0:
                raise ValueError(
                    "Constant signal detected. "
                    "A valid vibration recording is required."
                )

            predictions, features, summary = predict_signal(
                signal,
                artifact,
                sampling_frequency
            )

            st.session_state["diagnosis"] = {
                "input_id": input_id,
                "signal": signal,
                "predictions": predictions,
                "features": features,
                "summary": summary
            }

    except Exception as error:

        st.error(f"Diagnosis failed: {error}")

        with st.expander("Technical error details"):
            st.exception(error)


diagnosis = st.session_state.get("diagnosis")

if diagnosis is None or diagnosis["input_id"] != input_id:

    st.info("Click Run Bearing Diagnosis to analyse this input.")
    st.stop()


signal = diagnosis["signal"]
predictions = diagnosis["predictions"]
features = diagnosis["features"]
summary = diagnosis["summary"]


# ============================================================
# 8. Recording-level diagnosis
# ============================================================

st.divider()

st.header("2. Diagnosis Results")

condition = summary["predicted_condition"]

if condition == "Healthy":

    st.success("Predicted Condition: Healthy Bearing")

elif condition == "Inner Race Fault":

    st.warning("Predicted Condition: Inner Race Fault")

elif condition == "Outer Race Fault":

    st.error("Predicted Condition: Outer Race Fault")

else:

    st.warning(f"Predicted Condition: {condition}")


if (
    condition == "Healthy"
    and (
        predictions["predicted_class"] != "Healthy"
    ).any()
):

    st.warning(
        "Although Healthy was the predominant prediction, "
        "some windows were classified as faulty."
    )


col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Analysed windows",
    summary["total_windows"]
)

col2.metric(
    "Top-class vote share",
    f"{summary['majority_vote_share']:.1%}"
)

col3.metric(
    "Recording duration",
    f"{len(signal) / sampling_frequency:.2f} s"
)

col4.metric(
    "Processing time",
    f"{summary['pipeline_time_ms']:.2f} ms"
)

st.caption(
    "Vote share represents agreement among window predictions. "
    "It is not a calibrated probability or model confidence."
)

st.write(
    "**Recording:**", file_name,
    " | **MATLAB variable:**", variable_name
)

if summary["discarded_samples"] > 0:

    st.caption(
        f"Trailing samples excluded from classification: "
        f"{summary['discarded_samples']:,}. "
        "Only complete windows are classified."
    )


# ============================================================
# 9. Time-domain and frequency-domain visualization
# ============================================================

st.header("3. Vibration Signal Analysis")

tab1, tab2 = st.tabs([
    "Time Domain",
    "Frequency Domain"
])

with tab1:

    display_duration = st.slider(
        "Waveform duration (seconds)",
        min_value=0.02,
        max_value=1.0,
        value=0.10,
        step=0.02
    )

    n_samples = min(
        int(display_duration * sampling_frequency),
        len(signal)
    )

    time_axis = (
        np.arange(n_samples) / sampling_frequency
    )

    fig, ax = plt.subplots(figsize=(12, 4))

    ax.plot(
        time_axis,
        signal[:n_samples],
        color="#2563eb",
        linewidth=0.8
    )

    ax.set_title("Motor Bearing Vibration Waveform")
    ax.set_xlabel("Time (seconds)")
    ax.set_ylabel("Vibration amplitude")
    ax.grid(alpha=0.25)

    fig.tight_layout()

    st.pyplot(fig)

    plt.close(fig)


with tab2:

    segment = signal[:window_size]

    segment = segment - np.mean(segment)

    hann_window = np.hanning(len(segment))

    fft_values = np.fft.rfft(
        segment * hann_window
    )

    frequencies = np.fft.rfftfreq(
        len(segment),
        d=1.0 / sampling_frequency
    )

    power = np.abs(fft_values) ** 2

    if len(power) > 2:
        power[1:-1] *= 2

    relative_power = power / max(
        np.sum(power),
        1e-20
    )

    max_frequency = st.selectbox(
        "Display frequency range",
        [1000, 5000, 10000, expected_fs // 2],
        index=1
    )

    fig, ax = plt.subplots(figsize=(12, 4))

    ax.plot(
        frequencies,
        relative_power,
        color="#7c3aed",
        linewidth=0.9
    )

    ax.set_xlim(0, max_frequency)
    ax.set_title("Relative Power Spectrum — First Window")
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Relative power per frequency bin")
    ax.grid(alpha=0.25)

    fig.tight_layout()

    st.pyplot(fig)

    plt.close(fig)


# ============================================================
# 10. Window-wise prediction analysis
# ============================================================

st.header("4. Window-wise Fault Classification")

counts = (
    predictions["predicted_class"]
    .value_counts()
    .reindex(CLASS_NAMES, fill_value=0)
)

left, right = st.columns([1, 2])

with left:

    fig, ax = plt.subplots(figsize=(5, 4))

    bars = ax.bar(
        CLASS_NAMES,
        counts.values,
        color=[
            CLASS_COLORS[name]
            for name in CLASS_NAMES
        ]
    )

    ax.bar_label(bars)

    ax.set_title("Prediction Distribution")
    ax.set_ylabel("Number of windows")

    plt.setp(
        ax.get_xticklabels(),
        rotation=20,
        ha="right"
    )

    fig.tight_layout()

    st.pyplot(fig)

    plt.close(fig)


with right:

    fig, ax = plt.subplots(figsize=(9, 4))

    for label, class_name in enumerate(CLASS_NAMES):

        class_rows = predictions[
            predictions["predicted_class"] == class_name
        ]

        ax.scatter(
            class_rows["start_time_seconds"],
            np.full(len(class_rows), label),
            color=CLASS_COLORS[class_name],
            s=22
        )

    ax.set_yticks([0, 1, 2])
    ax.set_yticklabels(CLASS_NAMES)

    ax.set_ylim(-0.5, 2.5)

    ax.set_xlabel("Window start time (seconds)")
    ax.set_title("Fault Classification Timeline")
    ax.grid(alpha=0.25)

    fig.tight_layout()

    st.pyplot(fig)

    plt.close(fig)


distribution = pd.DataFrame({
    "Condition": CLASS_NAMES,
    "Windows": counts.values,
    "Percentage": (
        counts.values / len(predictions) * 100
    ).round(2)
})

st.dataframe(
    distribution,
    hide_index=True
)


# ============================================================
# 11. Processing performance
# ============================================================

st.header("5. Processing Performance")

col1, col2, col3 = st.columns(3)

col1.metric(
    "Feature extraction",
    f"{summary['feature_extraction_ms']:.2f} ms"
)

col2.metric(
    "Classifier prediction",
    f"{summary['classifier_prediction_ms']:.2f} ms"
)

col3.metric(
    "Pipeline per window",
    f"{summary['pipeline_ms_per_window']:.3f} ms"
)


# ============================================================
# 12. Results and feature table
# ============================================================

st.header("6. Detailed Results")

detailed_results = pd.concat(
    [
        predictions.reset_index(drop=True),
        features.reset_index(drop=True)
    ],
    axis=1
)

with st.expander("View extracted features and predictions"):

    st.dataframe(detailed_results)

csv_data = detailed_results.to_csv(
    index=False
).encode("utf-8")

st.download_button(
    label="Download Diagnosis Results (CSV)",
    data=csv_data,
    file_name=(
        Path(file_name).stem + "_diagnosis.csv"
    ),
    mime="text/csv"
)

st.divider()

st.caption(
    "BearingSense | Motor Bearing Fault Diagnosis | "
    "Signal Processing and Machine Learning"
)