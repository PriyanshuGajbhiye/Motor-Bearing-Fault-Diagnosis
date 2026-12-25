from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent.parent

csv_path = (
    ROOT
    / "results"
    / "outer_load3_diagnosis.csv"
)

if not csv_path.exists():
    raise FileNotFoundError(
        f"Diagnosis export not found: {csv_path}"
    )

df = pd.read_csv(csv_path)

expected_features = [
    "crest_factor",
    "kurtosis",
    "spectral_centroid",
    "low_band_power_ratio",
    "mid_band_power_ratio"
]

required_columns = [
    "window_id",
    "start_sample",
    "start_time_seconds",
    "end_time_seconds",
    "predicted_label",
    "predicted_class"
] + expected_features


print("Verifying application export...")
print()

assert all(
    column in df.columns
    for column in required_columns
), "Required columns missing"

print("PASS: All required columns present.")


assert len(df) == 50, "Unexpected number of windows"

print("PASS: Correct number of windows.")


assert df["predicted_class"].eq(
    "Outer Race Fault"
).all(), "Unexpected predicted class"

print("PASS: All windows classified as Outer Race Fault.")


assert np.isfinite(
    df[expected_features].to_numpy(dtype=float)
).all(), "Invalid feature values"

print("PASS: All selected feature values are finite.")


assert np.allclose(
    df["end_time_seconds"] - df["start_time_seconds"],
    0.2
), "Incorrect window duration"

print("PASS: Correct window duration.")


assert np.allclose(
    np.diff(df["start_time_seconds"]),
    0.2
), "Incorrect window spacing"

print("PASS: Correct non-overlapping window spacing.")


print()
print("Prediction distribution:")
print(df["predicted_class"].value_counts())

print()
print("All application export tests passed.")