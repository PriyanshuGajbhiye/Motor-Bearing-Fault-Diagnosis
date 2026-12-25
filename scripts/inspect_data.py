import numpy as np
import matplotlib.pyplot as plt

from scipy.io import loadmat

# Sampling frequency
fs = 48000

# Load the MATLAB file
file_path = "data/raw/normal_load0.mat"

data = loadmat(file_path)

# Automatically find the drive-end signal
de_key = next(
    key for key in data.keys()
    if key.endswith("_DE_time")
)

# Extract the vibration signal
signal = data[de_key].ravel()

# Basic information
print("Selected variable:", de_key)
print("Shape:", signal.shape)
print("Number of samples:", len(signal))
print("Sampling frequency:", fs, "Hz")
print("Duration:", len(signal) / fs, "seconds")

print("\nFirst 10 samples:")
print(signal[:10])

# Select the first 0.1 seconds
num_samples = int(0.1 * fs)

selected_signal = signal[:num_samples]

# Create the time axis
time = np.arange(len(selected_signal)) / fs

# Plot the vibration signal
plt.figure(figsize=(12, 4))

plt.plot(time, selected_signal, color="blue")

plt.title("Healthy Bearing Vibration Signal")
plt.xlabel("Time (seconds)")
plt.ylabel("Vibration amplitude")
plt.grid(True)

plt.tight_layout()

# Save the plot
plt.savefig(
    "results/healthy_signal.png",
    dpi=200
)

plt.show()