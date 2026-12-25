import numpy as np

from scipy.stats import skew, kurtosis


# Small constant for numerical stability
EPSILON = 1e-12


def extract_time_features(signal):

    # Convert the input into a 1D numerical array
    signal = np.asarray(
        signal,
        dtype=np.float64
    ).ravel()

    # Validate input
    if len(signal) < 4:
        raise ValueError("Signal is too short.")

    if not np.isfinite(signal).all():
        raise ValueError(
            "Signal contains NaN or infinite values."
        )

    # Basic amplitude statistics
    mean = np.mean(signal)

    std = np.std(signal)

    rms = np.sqrt(
        np.mean(signal ** 2)
    )

    peak = np.max(
        np.abs(signal)
    )

    peak_to_peak = np.ptp(signal)

    # Prevent division by zero
    crest_factor = peak / max(
        rms,
        EPSILON
    )

    # Validate variation before higher-order statistics
    if std < EPSILON:
        raise ValueError(
            "Signal has almost no variation."
        )

    # Higher-order statistics
    skewness = skew(
        signal,
        bias=False
    )

    kurt = kurtosis(
        signal,
        fisher=False,
        bias=False
    )

    # Return extracted features
    features = {
        "mean": mean,
        "std": std,
        "rms": rms,
        "peak": peak,
        "peak_to_peak": peak_to_peak,
        "crest_factor": crest_factor,
        "skewness": skewness,
        "kurtosis": kurt
    }

    return features


def extract_frequency_features(signal, fs):

    signal = np.asarray(
        signal,
        dtype=np.float64
    ).ravel()

    # Remove the DC component
    centered_signal = (
        signal - np.mean(signal)
    )

    # Apply a Hann window
    window = np.hanning(
        len(centered_signal)
    )

    windowed_signal = (
        centered_signal * window
    )

    # Compute FFT
    fft_values = np.fft.rfft(
        windowed_signal
    )

    frequencies = np.fft.rfftfreq(
        len(windowed_signal),
        d=1 / fs
    )

    # Calculate spectral power weights
    power = np.abs(fft_values) ** 2

    # Account for negative-frequency counterparts
    if len(signal) % 2 == 0:

        power[1:-1] *= 2

    else:

        power[1:] *= 2

    # Exclude the DC component
    power[0] = 0

    total_power = np.sum(power)

    if total_power <= EPSILON:

        raise ValueError(
            "Signal has negligible spectral power."
        )

    # Dominant frequency
    dominant_freq = frequencies[
        np.argmax(power)
    ]

    # Power-weighted average frequency
    spectral_centroid = (
        np.sum(frequencies * power)
        / total_power
    )

    # Frequency-band masks
    low_mask = frequencies < 1000

    mid_mask = (
        (frequencies >= 1000)
        & (frequencies < 5000)
    )

    high_mask = frequencies >= 5000

    # Relative power in each frequency band
    low_ratio = (
        np.sum(power[low_mask])
        / total_power
    )

    mid_ratio = (
        np.sum(power[mid_mask])
        / total_power
    )

    high_ratio = (
        np.sum(power[high_mask])
        / total_power
    )

    # Return frequency-domain features
    features = {
        "dominant_frequency": dominant_freq,
        "spectral_centroid": spectral_centroid,
        "low_band_power_ratio": low_ratio,
        "mid_band_power_ratio": mid_ratio,
        "high_band_power_ratio": high_ratio
    }

    return features


def extract_features(signal, fs):

    # Time-domain features
    time_features = extract_time_features(
        signal
    )

    # Frequency-domain features
    frequency_features = (
        extract_frequency_features(signal, fs)
    )

    # Combine dictionaries
    all_features = {
        **time_features,
        **frequency_features
    }

    return all_features