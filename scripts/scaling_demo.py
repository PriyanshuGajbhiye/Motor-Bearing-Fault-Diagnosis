from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.preprocessing import StandardScaler

from prepare_data import (
    load_splits,
    get_xy,
    FEATURE_COLUMNS
)


ROOT = Path(__file__).resolve().parent.parent

RESULTS_DIR = ROOT / "results"


# Load dataset
train_df, val_df, _ = load_splits()

X_train, y_train = get_xy(train_df)

X_val, y_val = get_xy(val_df)


# Create scaler
scaler = StandardScaler()


# Learn training statistics
X_train_scaled = scaler.fit_transform(
    X_train
)


# Apply training statistics to validation data
X_val_scaled = scaler.transform(
    X_val
)


# Convert back into DataFrames
train_scaled_df = pd.DataFrame(
    X_train_scaled,
    columns=FEATURE_COLUMNS
)

val_scaled_df = pd.DataFrame(
    X_val_scaled,
    columns=FEATURE_COLUMNS
)


# Compare statistics
summary = pd.DataFrame({

    "original_mean":
        X_train.mean(),

    "original_std":
        X_train.std(ddof=0),

    "scaled_train_mean":
        train_scaled_df.mean(),

    "scaled_train_std":
        train_scaled_df.std(ddof=0),

    "scaled_validation_mean":
        val_scaled_df.mean()
})


print("\nFeature scaling summary:\n")

print(
    summary.round(5).to_string()
)


# Verify training feature means
assert np.allclose(
    train_scaled_df.mean(),
    0,
    atol=1e-8
)


# Identify nonconstant features
nonconstant = scaler.var_ > 0


# Verify training standard deviations
assert np.allclose(
    train_scaled_df.std(ddof=0).to_numpy()[nonconstant],
    1,
    atol=1e-8
)


print(
    "\nPASS: Scaler fitted using "
    "training data only."
)

print(
    "PASS: Standardization checks passed."
)


# Save statistics
summary.to_csv(
    RESULTS_DIR / "scaling_summary.csv"
)

print(
    "\nScaling summary saved successfully."
)