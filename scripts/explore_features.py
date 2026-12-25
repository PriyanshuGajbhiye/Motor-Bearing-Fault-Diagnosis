from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


# Project paths
ROOT = Path(
    __file__
).resolve().parent.parent

DATA_PATH = (
    ROOT
    / "data"
    / "processed"
    / "bearing_features.csv"
)

RESULTS_DIR = ROOT / "results"

RESULTS_DIR.mkdir(
    exist_ok=True
)


# Read CSV dataset
df = pd.read_csv(DATA_PATH)

# Use training recordings for exploration
train_df = df[
    df["motor_load_hp"].isin([0, 1])
].copy()


print("Complete dataset shape:", df.shape)

print("Training subset shape:", train_df.shape)

print("\nFirst five training rows:")

print(train_df.head().to_string())

print("\nNumerical statistics:")

print(train_df.describe().to_string())


# Set plot appearance
sns.set_theme(style="whitegrid")

class_order = [
    "Healthy",
    "Inner Race Fault",
    "Outer Race Fault"
]


# ==========================
# Feature distributions
# ==========================

selected_features = [
    "rms",
    "kurtosis",
    "crest_factor",
    "spectral_centroid"
]

fig, axes = plt.subplots(
    2, 2,
    figsize=(12, 9)
)

for ax, feature in zip(
    axes.ravel(),
    selected_features
):

    sns.boxplot(
        data=train_df,
        x="class_name",
        y=feature,
        order=class_order,
        ax=ax
    )

    ax.set_title(feature)

    ax.set_xlabel("")

    ax.tick_params(
        axis="x",
        rotation=15
    )

plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "feature_distributions.png",
    dpi=200
)

plt.show()


# ==========================
# Scatter plot
# ==========================

plt.figure(figsize=(10, 6))

sns.scatterplot(
    data=train_df,
    x="rms",
    y="kurtosis",
    hue="class_name",
    hue_order=class_order,
    alpha=0.75
)

plt.title(
    "RMS vs Kurtosis — Training Data"
)

plt.xlabel("RMS")

plt.ylabel("Kurtosis")

plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "feature_scatter.png",
    dpi=200
)

plt.show()


# ==========================
# Correlation heatmap
# ==========================

feature_columns = [
    "mean",
    "std",
    "rms",
    "peak",
    "peak_to_peak",
    "crest_factor",
    "skewness",
    "kurtosis",
    "dominant_frequency",
    "spectral_centroid",
    "low_band_power_ratio",
    "mid_band_power_ratio",
    "high_band_power_ratio"
]

correlation_matrix = (
    train_df[feature_columns].corr()
)

plt.figure(figsize=(13, 10))

sns.heatmap(
    correlation_matrix,
    annot=True,
    fmt=".2f",
    cmap="coolwarm",
    vmin=-1,
    vmax=1
)

plt.title(
    "Feature Correlation Matrix — Training Data"
)

plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "feature_correlation.png",
    dpi=200
)

plt.show()