import numpy as np
import matplotlib.pyplot as plt


# Sampling frequency
fs = 1000

# Duration in seconds
duration = 1

# Create time values
t = np.arange(0, duration, 1 / fs)


# Generate a combination of two sine waves
signal = (
    np.sin(2 * np.pi * 50 * t)
    + 0.5 * np.sin(2 * np.pi * 120 * t)
)


# Compute FFT
fft_values = np.fft.rfft(signal)

# Corresponding frequencies
frequencies = np.fft.rfftfreq(
    len(signal),
    d=1 / fs
)

# Calculate single-sided amplitude spectrum
amplitude = np.abs(fft_values) / len(signal)

# Double frequency bins except DC and Nyquist
amplitude[1:-1] *= 2


# Plot results
fig, axes = plt.subplots(2, 1, figsize=(11, 7))

# Time-domain plot
axes[0].plot(t, signal, color="blue")

axes[0].set_xlim(0, 0.15)

axes[0].set_title("Time Domain")

axes[0].set_xlabel("Time (seconds)")

axes[0].set_ylabel("Amplitude")

axes[0].grid(True)


# Frequency-domain plot
axes[1].plot(
    frequencies,
    amplitude,
    color="green"
)

axes[1].set_xlim(0, 200)

axes[1].set_title("Frequency Domain")

axes[1].set_xlabel("Frequency (Hz)")

axes[1].set_ylabel("Amplitude")

axes[1].grid(True)

plt.tight_layout()

plt.savefig(
    "results/fft_demonstration.png",
    dpi=200
)

plt.show()