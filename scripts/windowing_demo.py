import numpy as np


def segment_signal(signal, window_size, stride):

    windows = []

    for start in range(
        0,
        len(signal) - window_size + 1,
        stride
    ):

        end = start + window_size

        window = signal[start:end]

        windows.append(window)

    return np.array(windows)


# Example signal
signal = np.arange(1, 13)

print("Original signal:")
print(signal)


# Non-overlapping windows
print("\nNon-overlapping windows:")

windows = segment_signal(
    signal,
    window_size=4,
    stride=4
)

print(windows)

print("Shape:", windows.shape)


# Overlapping windows
print("\n50% overlapping windows:")

windows = segment_signal(
    signal,
    window_size=4,
    stride=2
)

print(windows)

print("Shape:", windows.shape)