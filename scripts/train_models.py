from pathlib import Path

from time import perf_counter

import numpy as np

import pandas as pd

import matplotlib.pyplot as plt

import seaborn as sns


from sklearn.metrics import (

    accuracy_score,

    precision_score,

    recall_score,

    f1_score,

    confusion_matrix,

    classification_report

)


from prepare_data import (

    load_splits,

    get_xy,

    CLASS_NAMES

)


from model_factory import make_models


# ==========================
# Project directories
# ==========================

ROOT = Path(__file__).resolve().parent.parent

RESULTS_DIR = ROOT / "results"

RESULTS_DIR.mkdir(
    exist_ok=True
)

LABELS = [0, 1, 2]


# ==========================
# Inference benchmark
# ==========================

def benchmark_prediction(
    model,
    X,
    repeats=30
):

    # Warm-up prediction
    model.predict(X)

    times = []

    for _ in range(repeats):

        start_time = perf_counter()

        model.predict(X)

        end_time = perf_counter()

        times.append(
            end_time - start_time
        )

    median_seconds = np.median(times)

    batch_time_ms = (
        median_seconds * 1000
    )

    time_per_window_ms = (
        batch_time_ms / len(X)
    )

    return batch_time_ms, time_per_window_ms


# ==========================
# Model training
# ==========================

def main():

    # Load training and validation data only
    train_df, val_df, _ = load_splits()

    X_train, y_train = get_xy(
        train_df
    )

    X_val, y_val = get_xy(
        val_df
    )


    print("Training dataset:", X_train.shape)

    print("Validation dataset:", X_val.shape)


    # Create models
    models = make_models()

    results = []

    confusion_matrices = {}

    prediction_tables = []

    reports = []


    for name, model in models.items():

        print("\n" + "=" * 65)

        print("Training:", name)

        print("=" * 65)


        # Measure training time
        start_time = perf_counter()

        model.fit(
            X_train,
            y_train
        )

        training_time_ms = (

            perf_counter() - start_time

        ) * 1000


        # Generate predictions
        train_pred = model.predict(
            X_train
        )

        val_pred = model.predict(
            X_val
        )


        # Measure inference time
        batch_time_ms, window_time_ms = (
            benchmark_prediction(
                model,
                X_val
            )
        )


        # Training metrics
        train_accuracy = accuracy_score(
            y_train,
            train_pred
        )


        # Validation metrics
        val_accuracy = accuracy_score(
            y_val,
            val_pred
        )


        val_precision = precision_score(

            y_val,

            val_pred,

            labels=LABELS,

            average="macro",

            zero_division=0

        )


        val_recall = recall_score(

            y_val,

            val_pred,

            labels=LABELS,

            average="macro",

            zero_division=0

        )


        val_f1 = f1_score(

            y_val,

            val_pred,

            labels=LABELS,

            average="macro",

            zero_division=0

        )


        # Save model result
        result = {

            "model": name,

            "training_accuracy": train_accuracy,

            "validation_accuracy": val_accuracy,

            "validation_macro_precision": val_precision,

            "validation_macro_recall": val_recall,

            "validation_macro_f1": val_f1,

            "training_time_ms": training_time_ms,

            "validation_batch_time_ms": batch_time_ms,

            "inference_ms_per_window": window_time_ms

        }

        results.append(result)


        # Classification report
        report = classification_report(

            y_val,

            val_pred,

            labels=LABELS,

            target_names=CLASS_NAMES,

            zero_division=0

        )


        reports.append(
            f"{name}\n{report}\n"
        )


        # Confusion matrix
        cm = confusion_matrix(

            y_val,

            val_pred,

            labels=LABELS

        )

        confusion_matrices[name] = cm


        # Save individual predictions
        predictions = val_df[

            [
                "recording_id",
                "window_id",
                "motor_load_hp"
            ]

        ].copy()


        predictions["model"] = name

        predictions["true_label"] = (
            y_val.to_numpy()
        )

        predictions["predicted_label"] = (
            val_pred
        )

        predictions["correct"] = (

            predictions["true_label"]

            == predictions["predicted_label"]

        )

        prediction_tables.append(
            predictions
        )


        # Display results
        print(
            f"Training accuracy: "
            f"{train_accuracy:.4f}"
        )

        print(
            f"Validation accuracy: "
            f"{val_accuracy:.4f}"
        )

        print(
            f"Validation macro F1: "
            f"{val_f1:.4f}"
        )

        print(
            f"Training time: "
            f"{training_time_ms:.3f} ms"
        )

        print(
            f"Amortized inference time: "
            f"{window_time_ms:.6f} ms/window"
        )

        print("\nClassification report:\n")

        print(report)

        print("Confusion matrix:")

        print(cm)


    # ==========================
    # Save model comparison
    # ==========================

    results_df = pd.DataFrame(
        results
    )

    results_df = results_df.sort_values(

        by="validation_macro_f1",

        ascending=False

    )


    print("\n" + "=" * 65)

    print("FINAL VALIDATION COMPARISON")

    print("=" * 65)

    print(
        results_df.round(6).to_string(
            index=False
        )
    )


    results_df.to_csv(

        RESULTS_DIR
        / "model_validation_comparison.csv",

        index=False

    )


    all_predictions = pd.concat(

        prediction_tables,

        ignore_index=True

    )


    all_predictions.to_csv(

        RESULTS_DIR
        / "validation_predictions.csv",

        index=False

    )


    report_path = (

        RESULTS_DIR
        / "validation_classification_reports.txt"

    )


    report_path.write_text(

        "\n".join(reports),

        encoding="utf-8"

    )


    # ==========================
    # Confusion matrix plots
    # ==========================

    sns.set_theme(
        style="whitegrid"
    )


    fig, axes = plt.subplots(

        2, 2,

        figsize=(13, 10),

        layout="constrained"

    )


    short_names = [

        "Healthy",

        "Inner Race",

        "Outer Race"

    ]


    for ax, (name, cm) in zip(

        axes.ravel(),

        confusion_matrices.items()

    ):

        sns.heatmap(

            cm,

            annot=True,

            fmt="d",

            cmap="Blues",

            vmin=0,

            vmax=50,

            cbar=False,

            xticklabels=short_names,

            yticklabels=short_names,

            ax=ax

        )

        ax.set_title(name)

        ax.set_xlabel("Predicted class")

        ax.set_ylabel("Actual class")


    fig.suptitle(

        "Model Comparison — Validation at 2 HP",

        fontsize=16

    )


    fig.savefig(

        RESULTS_DIR
        / "validation_confusion_matrices.png",

        dpi=200

    )


    # ==========================
    # Model accuracy comparison
    # ==========================

    comparison = results_df[

        [
            "model",
            "training_accuracy",
            "validation_accuracy"
        ]

    ].copy()


    # Include previous baseline models
    baseline_path = (

        RESULTS_DIR / "baseline_validation.csv"

    )


    if baseline_path.exists():

        baseline_df = pd.read_csv(

            baseline_path

        )

        comparison = pd.concat(

            [

                baseline_df[comparison.columns],

                comparison

            ],

            ignore_index=True

        )


    comparison = comparison.set_index(
        "model"
    )


    ax = comparison.plot(

        kind="bar",

        figsize=(12, 6),

        color=["steelblue", "seagreen"]

    )


    ax.set_title(

        "Training and Validation Accuracy"

    )

    ax.set_ylabel("Accuracy")

    ax.set_xlabel("")

    ax.set_ylim(0, 1.12)

    ax.tick_params(
        axis="x",
        rotation=20
    )


    for container in ax.containers:

        ax.bar_label(

            container,

            fmt="%.2f",

            padding=3

        )


    plt.tight_layout()


    plt.savefig(

        RESULTS_DIR
        / "model_accuracy_comparison.png",

        dpi=200

    )


    # ==========================
    # Completion
    # ==========================

    print("\nResults saved successfully.")

    print(

        "Final test dataset has not "

        "been evaluated."

    )

    plt.show()


if __name__ == "__main__":

    main()