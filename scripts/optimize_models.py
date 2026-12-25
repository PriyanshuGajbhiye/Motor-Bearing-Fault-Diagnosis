from pathlib import Path

import json

import numpy as np

import pandas as pd

import matplotlib.pyplot as plt

import seaborn as sns


from sklearn.model_selection import (

    GridSearchCV,

    LeaveOneGroupOut

)


from sklearn.metrics import (

    accuracy_score,

    f1_score,

    make_scorer

)


from sklearn.tree import DecisionTreeClassifier

from prepare_data import load_splits

from model_factory import make_models

from feature_groups import FEATURE_GROUPS

from gain_robustness_data import build_gain_datasets


# ==========================
# Project directories
# ==========================

ROOT = Path(__file__).resolve().parent.parent

RESULTS_DIR = ROOT / "results"

RESULTS_DIR.mkdir(exist_ok=True)


LABELS = [0, 1, 2]


# ==========================
# Hyperparameter grids
# ==========================

PARAM_GRIDS = {

    "Logistic Regression": {

        "classifier__C": [0.1, 1.0, 10.0]

    },

    "Linear SVM": {

        "classifier__C": [0.1, 1.0, 10.0]

    },

    "RBF SVM": {

        "classifier__C": [0.1, 1.0, 10.0],

        "classifier__gamma": ["scale", 0.1]

    },

    "Random Forest": {

        "max_depth": [3, 6],

        "min_samples_leaf": [1, 2]

    }

}


# Macro F1 scoring function
scorer = make_scorer(

    f1_score,

    labels=LABELS,

    average="macro",

    zero_division=0

)


# ==========================
# Evaluate trained model
# ==========================

def evaluate_model(

    name,

    group_name,

    model,

    features,

    parameters,

    cv_score,

    train_df,

    val_df,

    gain_datasets

):

    train_pred = model.predict(

        train_df[features]

    )


    y_val = val_df["label"]


    gain_rows = []


    for gain, dataset in gain_datasets.items():

        predictions = model.predict(

            dataset[features]

        )


        accuracy = accuracy_score(

            y_val,

            predictions

        )


        macro_f1 = f1_score(

            y_val,

            predictions,

            labels=LABELS,

            average="macro",

            zero_division=0

        )


        gain_rows.append({

            "model": name,

            "feature_group": group_name,

            "gain": gain,

            "accuracy": accuracy,

            "macro_f1": macro_f1

        })


    clean = next(

        row for row in gain_rows

        if row["gain"] == 1.0

    )


    gain_scores = [

        row["macro_f1"]

        for row in gain_rows

    ]


    summary = {

        "model": name,

        "feature_group": group_name,

        "n_features": len(features),

        "cv_macro_f1": cv_score,

        "training_accuracy": accuracy_score(

            train_df["label"],

            train_pred

        ),

        "validation_accuracy":

            clean["accuracy"],

        "validation_macro_f1":

            clean["macro_f1"],

        "mean_gain_macro_f1":

            float(np.mean(gain_scores)),

        "worst_gain_macro_f1":

            float(np.min(gain_scores)),

        "parameters": json.dumps(parameters),

        "features": json.dumps(features)

    }


    return summary, gain_rows


# ==========================
# Main optimization
# ==========================

def main():

    # Keep the final test data unused
    train_df, val_df, _ = load_splits()


    y_train = train_df["label"]


    # Group by motor load
    groups = train_df["motor_load_hp"]


    cv = LeaveOneGroupOut()


    print("Grouped cross-validation folds:")


    for train_idx, val_idx in cv.split(

        train_df,

        y_train,

        groups

    ):

        internal_train = train_df.iloc[train_idx]

        internal_val = train_df.iloc[val_idx]

        print(

            "Train loads:",

            internal_train[

                "motor_load_hp"

            ].unique().tolist(),

            "| Validation loads:",

            internal_val[

                "motor_load_hp"

            ].unique().tolist()

        )


    # Construct robustness datasets once
    print("\nPreparing gain experiments...")


    gain_datasets = build_gain_datasets(

        val_df

    )


    summaries = []

    all_gain_rows = []

    all_cv_rows = []


    # =======================
    # Feature group experiments
    # =======================

    for group_name, features in FEATURE_GROUPS.items():

        print("\n" + "=" * 60)

        print("Feature group:", group_name)

        print("Number of features:", len(features))

        print("=" * 60)


        models = make_models()


        for name, model in models.items():

            search = GridSearchCV(

                estimator=model,

                param_grid=PARAM_GRIDS[name],

                scoring=scorer,

                cv=cv,

                refit=True,

                n_jobs=1,

                error_score="raise",

                return_train_score=True

            )


            # Tune using training recordings only
            search.fit(

                train_df[features],

                y_train,

                groups=groups

            )


            cv_results = pd.DataFrame(

                search.cv_results_

            )


            cv_results["model"] = name

            cv_results["feature_group"] = group_name


            all_cv_rows.append(

                cv_results

            )


            # Evaluate best configuration
            summary, gain_rows = evaluate_model(

                name,

                group_name,

                search.best_estimator_,

                features,

                search.best_params_,

                search.best_score_,

                train_df,

                val_df,

                gain_datasets

            )


            summaries.append(summary)

            all_gain_rows.extend(gain_rows)


            print(

                f"\n{name}"

                f"\nParameters: {search.best_params_}"

                f"\nCV F1: {search.best_score_:.4f}"

                f"\nClean validation F1: "

                f"{summary['validation_macro_f1']:.4f}"

                f"\nWorst gain F1: "

                f"{summary['worst_gain_macro_f1']:.4f}"

                f"\nMean gain F1: "

                f"{summary['mean_gain_macro_f1']:.4f}"

            )


    # =======================
    # RMS baseline
    # =======================

    rms_tree = DecisionTreeClassifier(

        max_depth=2,

        random_state=42

    )


    rms_tree.fit(

        train_df[["rms"]],

        y_train

    )


    summary, gain_rows = evaluate_model(

        "RMS-only Decision Tree",

        "RMS Only",

        rms_tree,

        ["rms"],

        {

            "max_depth": 2,

            "random_state": 42

        },

        np.nan,

        train_df,

        val_df,

        gain_datasets

    )


    summaries.append(summary)

    all_gain_rows.extend(gain_rows)


    # =======================
    # Save and rank results
    # =======================

    results_df = pd.DataFrame(

        summaries

    )


    # Prefer simpler classifiers if other
    # selection criteria are identical
    preference = {

        "RMS-only Decision Tree": 0,

        "Logistic Regression": 1,

        "Linear SVM": 2,

        "RBF SVM": 3,

        "Random Forest": 4

    }


    results_df["preference"] = (

        results_df["model"].map(preference)

    )


    # Model-selection policy:
    # 1. Clean validation F1
    # 2. Worst-case gain F1
    # 3. Mean gain F1
    # 4. Number of features
    # 5. Simpler classifier preference
    sort_columns = [

        "validation_macro_f1",

        "worst_gain_macro_f1",

        "mean_gain_macro_f1",

        "n_features",

        "preference"

    ]


    # Round scores to avoid floating-point
    # tie-breaking artifacts
    for column in sort_columns[:3]:

        results_df[column] = (

            results_df[column].round(10)

        )


    results_df = results_df.sort_values(

        by=sort_columns,

        ascending=[False, False, False, True, True],

        kind="stable"

    ).reset_index(drop=True)


    gain_df = pd.DataFrame(

        all_gain_rows

    )


    results_df.to_csv(

        RESULTS_DIR

        / "optimization_results.csv",

        index=False

    )


    gain_df.to_csv(

        RESULTS_DIR

        / "gain_robustness_results.csv",

        index=False

    )


    pd.concat(

        all_cv_rows,

        ignore_index=True

    ).to_csv(

        RESULTS_DIR

        / "hyperparameter_search_results.csv",

        index=False

    )


    # Display ranked results
    display_columns = [

        "model",

        "feature_group",

        "n_features",

        "cv_macro_f1",

        "validation_macro_f1",

        "worst_gain_macro_f1",

        "mean_gain_macro_f1"

    ]


    print("\n" + "=" * 60)

    print("FINAL MODEL RANKING")

    print("=" * 60)


    print(

        results_df[display_columns]

        .round(4)

        .to_string(index=False)

    )


    # =======================
    # Select candidate model
    # =======================

    best = results_df.iloc[0]


    selected = {

        "model": best["model"],

        "feature_group": best["feature_group"],

        "features": json.loads(

            best["features"]

        ),

        "parameters": json.loads(

            best["parameters"]

        ),

        "validation_macro_f1": float(

            best["validation_macro_f1"]

        ),

        "worst_gain_macro_f1": float(

            best["worst_gain_macro_f1"]

        ),

        "mean_gain_macro_f1": float(

            best["mean_gain_macro_f1"]

        )

    }


    config_path = (

        RESULTS_DIR

        / "selected_model_config.json"

    )


    config_path.write_text(

        json.dumps(

            selected,

            indent=4

        ),

        encoding="utf-8"

    )


    print("\nSelected model configuration:\n")

    print(

        json.dumps(selected, indent=4)

    )


    # =======================
    # Feature ablation plot
    # =======================

    ablation_df = results_df[

        results_df["feature_group"] != "RMS Only"

    ]


    heatmap_data = ablation_df.pivot(

        index="model",

        columns="feature_group",

        values="validation_macro_f1"

    )


    heatmap_data = heatmap_data.reindex(

        columns=list(FEATURE_GROUPS.keys())

    )


    plt.figure(figsize=(13, 5))


    sns.heatmap(

        heatmap_data,

        annot=True,

        fmt=".3f",

        cmap="YlGnBu",

        vmin=0,

        vmax=1

    )


    plt.title(

        "Feature Ablation — Clean Validation F1"

    )


    plt.xticks(rotation=15)

    plt.tight_layout()


    plt.savefig(

        RESULTS_DIR

        / "feature_ablation.png",

        dpi=200

    )


    # =======================
    # Robustness comparison
    # =======================

    # Choose the highest-ranked model
    # from every feature group
    representatives = (

        results_df

        .drop_duplicates("feature_group")

    )


    plt.figure(figsize=(11, 7))


    for row in representatives.itertuples():

        subset = gain_df[

            (gain_df["model"] == row.model)

            &

            (

                gain_df["feature_group"]

                == row.feature_group

            )

        ].sort_values("gain")


        plt.plot(

            subset["gain"],

            subset["macro_f1"],

            marker="o",

            linewidth=1.8,

            label=(

                f"{row.feature_group}: "

                f"{row.model}"

            )

        )


    plt.axvline(

        1.0,

        color="gray",

        linestyle="--",

        alpha=0.6

    )


    plt.title(

        "Validation Robustness to Sensor Gain"

    )

    plt.xlabel("Simulated gain factor")

    plt.ylabel("Macro F1-score")

    plt.xticks(sorted(gain_df["gain"].unique()))

    plt.ylim(0, 1.05)

    plt.grid(alpha=0.3)

    plt.legend(fontsize=8)

    plt.tight_layout()


    plt.savefig(

        RESULTS_DIR

        / "gain_robustness.png",

        dpi=200

    )


    print("\nOptimization results saved.")

    print("Final 3 HP test data was not evaluated.")

    plt.show()


if __name__ == "__main__":

    main()