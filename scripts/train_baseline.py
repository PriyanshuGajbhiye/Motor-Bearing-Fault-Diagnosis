from pathlib import Path

import pandas as pd

import matplotlib.pyplot as plt

from sklearn.dummy import DummyClassifier

from sklearn.tree import (
    DecisionTreeClassifier,
    export_text,
    plot_tree
)

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report
)

from prepare_data import (
    load_splits,
    get_xy,
    CLASS_NAMES
)


ROOT = Path(__file__).resolve().parent.parent

RESULTS_DIR = ROOT / "results"


# ==========================
# Load data
# ==========================

train_df, val_df, _ = load_splits()

X_train, y_train = get_xy(train_df)

X_val, y_val = get_xy(val_df)


# ==========================
# Baseline 1: Dummy model
# ==========================

dummy = DummyClassifier(
    strategy="most_frequent"
)

dummy.fit(
    X_train,
    y_train
)

dummy_train_pred = dummy.predict(
    X_train
)

dummy_val_pred = dummy.predict(
    X_val
)


# ==========================
# Baseline 2: RMS-only tree
# ==========================

tree = DecisionTreeClassifier(
    max_depth=2,
    random_state=42
)


# Use only the RMS feature
X_train_rms = X_train[["rms"]]

X_val_rms = X_val[["rms"]]


# Train the tree
tree.fit(
    X_train_rms,
    y_train
)


# Generate predictions
tree_train_pred = tree.predict(
    X_train_rms
)

tree_val_pred = tree.predict(
    X_val_rms
)


# ==========================
# Compare performances
# ==========================

results = [

    {
        "model": "Dummy Classifier",

        "training_accuracy":
            accuracy_score(
                y_train,
                dummy_train_pred
            ),

        "validation_accuracy":
            accuracy_score(
                y_val,
                dummy_val_pred
            ),

        "validation_macro_f1":
            f1_score(
                y_val,
                dummy_val_pred,
                average="macro",
                zero_division=0
            )
    },

    {
        "model": "RMS-only Decision Tree",

        "training_accuracy":
            accuracy_score(
                y_train,
                tree_train_pred
            ),

        "validation_accuracy":
            accuracy_score(
                y_val,
                tree_val_pred
            ),

        "validation_macro_f1":
            f1_score(
                y_val,
                tree_val_pred,
                average="macro",
                zero_division=0
            )
    }

]


results_df = pd.DataFrame(
    results
)


print("\nBaseline model comparison:\n")

print(
    results_df.round(4).to_string(
        index=False
    )
)


# ==========================
# Decision tree rules
# ==========================

print("\nLearned decision rules:\n")

rules = export_text(
    tree,
    feature_names=["rms"]
)

print(rules)


# ==========================
# Classification report
# ==========================

print(
    "\nDecision Tree Validation Report:\n"
)

print(
    classification_report(
        y_val,
        tree_val_pred,
        labels=[0, 1, 2],
        target_names=CLASS_NAMES,
        zero_division=0
    )
)


# ==========================
# Save decision tree diagram
# ==========================

plt.figure(
    figsize=(12, 7)
)

plot_tree(
    tree,
    feature_names=["RMS"],
    class_names=CLASS_NAMES,
    filled=True,
    rounded=True,
    fontsize=10
)

plt.title(
    "RMS-only Bearing Fault Classifier"
)

plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "baseline_decision_tree.png",
    dpi=200,
    bbox_inches="tight"
)


# Save comparison
results_df.to_csv(
    RESULTS_DIR / "baseline_validation.csv",
    index=False
)

print("\nBaseline results saved successfully.")

print(
    "Final test dataset has not been evaluated."
)

plt.show()