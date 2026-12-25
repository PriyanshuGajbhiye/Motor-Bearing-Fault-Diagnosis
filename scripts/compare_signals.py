from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from scipy.io import loadmat


# Project directories
ROOT = Path(__file__).resolve().parent.parent

RAW_DIR = ROOT / "data" / "raw"

RESULTS_DIR = ROOT / "results"

RESULTS_DIR.mkdir(exist_ok=True)


# Signal configuration
FS = 48000

DURATION = 0.1

NUM_SAMPLES = int(FS * DURATION)


# File names and corresponding MATLAB variables
recordings = [
    (
        "Healthy Bearing",
        "normal_load0.mat",
        "X097_DE_time",
        "green"
    ),
    (
        "Inner Race Fault",
        "inner_load0.mat",
        "X109_DE_time",
        "orange"
    ),
    (
        "Outer Race Fault",
        "outer_load0.mat",
        "X135_DE_time",
        "red"
    )
]


# Create subplots
fig, axes = plt.subplots(
    3, 1,
    figsize=(12, 9),
    sharex=True,
    sharey=True
)


# Plot the three bearing conditions
for ax, recording in zip(axes, recordings):

    label, filename, variable, color = recording

    data = loadmat(
        RAW_DIR / filename
    )

    signal = data[variable].ravel()

    selected_signal = signal[:NUM_SAMPLES]

    time = np.arange(
        len(selected_signal)
    ) / FS

    rms = np.sqrt(
        np.mean(selected_signal ** 2)
    )

    ax.plot(
        time,
        selected_signal,
        color=color,
        linewidth=0.8
    )

    ax.set_title(
        f"{label} | RMS: {rms:.4f}"
    )

    ax.set_ylabel(
        "Vibration amplitude"
    )

    ax.grid(
        True,
        alpha=0.3
    )

    print("\nCondition:", label)

    print("Selected variable:", variable)

    print("Total samples:", len(signal))

    print("Displayed samples:", len(selected_signal))

    print("RMS of displayed segment:", rms)


axes[-1].set_xlabel(
    "Time (seconds)"
)

fig.suptitle(
    "Motor Bearing Vibration Comparison — 0 HP Load",
    fontsize=16
)

plt.tight_layout()


# Save the result
output_path = (
    RESULTS_DIR / "bearing_signal_comparison.png"
)

plt.savefig(
    output_path,
    dpi=200,
    bbox_inches="tight"
)

print("\nFigure saved to:")

print(output_path)

plt.show()