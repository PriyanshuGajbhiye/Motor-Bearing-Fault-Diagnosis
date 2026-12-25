import numpy as np

from feature_extraction import extract_features


# Sampling frequency
fs = 48000

# Generate 0.2 seconds of a sine wave
t = np.arange(9600) / fs

signal = 2 * np.sin(
    2 * np.pi * 1000 * t
)

# Extract features
features = extract_features(
    signal,
    fs
)

print("Extracted features:\n")

for name, value in features.items():

    print(f"{name:25s}: {value:.6f}")


# Check expected RMS
expected_rms = 2 / np.sqrt(2)

assert np.isclose(
    features["rms"],
    expected_rms,
    atol=1e-6
)

# Check dominant frequency
assert np.isclose(
    features["dominant_frequency"],
    1000
)

# Check the sum of band power ratios
ratio_sum = (
    features["low_band_power_ratio"]
    + features["mid_band_power_ratio"]
    + features["high_band_power_ratio"]
)

assert np.isclose(
    ratio_sum,
    1.0
)

# Check number of features
assert len(features) == 13

# Verify that all features are finite
assert np.isfinite(
    list(features.values())
).all()

print("\nAll feature extraction tests passed.")