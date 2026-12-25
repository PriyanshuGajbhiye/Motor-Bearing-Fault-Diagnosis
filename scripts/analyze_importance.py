from pathlib import Path

import pandas as pd

import matplotlib.pyplot as plt

import seaborn as sns


from prepare_data import (

    load_splits,

    get_xy,

    FEATURE_COLUMNS

)


from model_factory import make_models


ROOT = Path(__file__).resolve().parent.parent

RESULTS_DIR = ROOT / "results"


# Load training data
train_df, _, _ = load_splits()

X_train, y_train = get_xy(
    train_df
)


# Create Random Forest
models = make_models()

forest = models["Random Forest"]


# Train model
forest.fit(

    X_train,

    y_train

)


# Extract feature importance
importance_values = (

    forest.feature_importances_

)


# Create importance table
importance_df = pd.DataFrame({

    "feature": FEATURE_COLUMNS,

    "importance": importance_values

})


importance_df = importance_df.sort_values(

    by="importance",

    ascending=False

)


print("\nRandom Forest Feature Importance:\n")

print(

    importance_df.round(6).to_string(

        index=False

    )

)


print(

    "\nTotal feature importance:",

    importance_df["importance"].sum()

)


# Save CSV file
importance_df.to_csv(

    RESULTS_DIR
    / "random_forest_feature_importance.csv",

    index=False

)


# Generate feature importance plot
sns.set_theme(
    style="whitegrid"
)


plt.figure(
    figsize=(11, 8)
)


sns.barplot(

    data=importance_df,

    x="importance",

    y="feature",

    color="steelblue"

)


plt.title(

    "Random Forest — Feature Importance"

)

plt.xlabel(
    "Normalized impurity-based importance"
)

plt.ylabel("")

plt.tight_layout()


plt.savefig(

    RESULTS_DIR
    / "random_forest_feature_importance.png",

    dpi=200

)


print("\nFeature importance results saved.")

print("Test data was not evaluated.")

plt.show()