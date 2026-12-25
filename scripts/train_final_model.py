from pathlib import Path

from time import perf_counter

import json

import joblib

import numpy as np

import pandas as pd

import matplotlib.pyplot as plt

import seaborn as sns

import sklearn


from sklearn.tree import DecisionTreeClassifier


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

    CLASS_NAMES,

    FEATURE_COLUMNS

)


from model_factory import make_models


from inference import (

    load_artifact,

    read_mat_signal,

    predict_signal

)


# ==========================
# Project configuration
# ==========================

ROOT = Path(__file__).resolve().parent.parent

RAW_DIR = ROOT / "data" / "raw"

RESULTS_DIR = ROOT / "results"

MODELS_DIR = ROOT / "models"


FS = 48000

WINDOW_SIZE = 9600

LABELS = [0, 1, 2]


TEST_RECORDINGS = {

    "normal_load3": "X100_DE_time",

    "inner_load3": "X112_DE_time",

    "outer_load3": "X138_DE_time"

}


# ==========================
# Main final training
# ==========================

def main():

    RESULTS_DIR.mkdir(exist_ok=True)

    MODELS_DIR.mkdir(exist_ok=True)


    # Load frozen model configuration
    config_path = (

        RESULTS_DIR / "final_model_config.json"

    )


    config = json.loads(

        config_path.read_text(

            encoding="utf-8"

        )

    )


    features = config["features"]

    model_name = config["model"]


    if (

        not features

        or len(set(features)) != len(features)

        or not set(features).issubset(FEATURE_COLUMNS)

    ):

        raise ValueError(

            "Invalid selected feature list."

        )


    # Load dataset splits
    train_df, val_df, test_df = load_splits()


    # Combine training and validation
    development_df = pd.concat(

        [train_df, val_df],

        ignore_index=True

    )


    development_ids = set(

        development_df["recording_id"]

    )


    test_ids = set(

        test_df["recording_id"]

    )


    assert development_ids.isdisjoint(

        test_ids

    )


    assert set(

        development_df["motor_load_hp"]

    ) == {0, 1, 2}


    assert set(

        test_df["motor_load_hp"]

    ) == {3}


    X_train = development_df[features]

    y_train = development_df["label"]


    # Create selected model
    if model_name == "RMS-only Decision Tree":

        model = DecisionTreeClassifier()


    else:

        model = make_models()[model_name]


    # Apply selected hyperparameters
    model.set_params(

        **config["parameters"]

    )


    print("Final selected model:", model_name)

    print("Feature group:", config["feature_group"])

    print("Features:", features)

    print("Final training shape:", X_train.shape)

    print("Test windows:", len(test_df))


    # =======================
    # Train final classifier
    # =======================

    start = perf_counter()


    model.fit(

        X_train,

        y_train

    )


    training_time_ms = (

        perf_counter() - start

    ) * 1000


    train_predictions = model.predict(

        X_train

    )


    train_accuracy = accuracy_score(

        y_train,

        train_predictions

    )


    print(

        f"\nFinal training accuracy: "

        f"{train_accuracy:.4f}"

    )


    print(

        f"Training time: "

        f"{training_time_ms:.3f} ms"

    )


    # =======================
    # Serialize trained model
    # =======================

    artifact = {

        "model": model,

        "model_name": model_name,

        "features": features,

        "sampling_frequency": FS,

        "window_size": WINDOW_SIZE,

        "class_names": {

            i: name

            for i, name in enumerate(CLASS_NAMES)

        },

        "configuration": config,

        "training_loads": [0, 1, 2],

        "sklearn_version": sklearn.__version__

    }


    model_path = (

        MODELS_DIR / "bearing_fault_model.joblib"

    )


    joblib.dump(

        artifact,

        model_path,

        compress=3

    )


    # Reload to verify serialization
    loaded = load_artifact(

        model_path

    )


    reloaded_predictions = loaded["model"].predict(

        X_train

    )


    np.testing.assert_array_equal(

        train_predictions,

        reloaded_predictions

    )


    model_size_bytes = model_path.stat().st_size


    print("\nPASS: Model serialization verified.")

    print("Model file size:", model_size_bytes, "bytes")

    print("Model saved to:", model_path)


    # =======================
    # Final independent testing
    # =======================

    print("\n" + "=" * 60)

    print("FINAL TEST EVALUATION - 3 HP")

    print("=" * 60)


    prediction_tables = []

    recording_summaries = []

    total_pipeline_ms = 0.0


    for recording, reference in test_df.groupby(

        "recording_id",

        sort=True

    ):

        reference = reference.sort_values(

            "window_id"

        ).reset_index(drop=True)


        raw_path = (

            RAW_DIR / f"{recording}.mat"

        )


        signal, variable = read_mat_signal(

            raw_path,

            TEST_RECORDINGS[recording]

        )


        predictions, X_raw, summary = (

            predict_signal(

                signal,

                loaded,

                FS

            )

        )


        # Verify window alignment
        np.testing.assert_array_equal(

            predictions["start_sample"].to_numpy(),

            reference["start_sample"].to_numpy()

        )


        # Verify raw inference features agree
        # with the original feature CSV
        np.testing.assert_allclose(

            X_raw[features].to_numpy(),

            reference[features].to_numpy(),

            rtol=1e-6,

            atol=1e-8

        )


        # Verify the recording has one true class
        assert reference["label"].nunique() == 1


        predictions["recording_id"] = recording


        predictions["true_label"] = (

            reference["label"].to_numpy()

        )


        predictions["true_class"] = [

            CLASS_NAMES[int(label)]

            for label in predictions["true_label"]

        ]


        predictions["correct"] = (

            predictions["true_label"]

            == predictions["predicted_label"]

        )


        prediction_tables.append(

            predictions

        )


        true_label = int(

            reference["label"].iloc[0]

        )


        recording_summaries.append({

            "recording_id": recording,

            "actual_condition":

                CLASS_NAMES[true_label],

            "predicted_condition":

                summary["predicted_condition"],

            "windows":

                summary["total_windows"],

            "window_accuracy": float(

                predictions["correct"].mean()

            ),

            "recording_correct":

                summary["predicted_label"]

                == true_label,

            "vote_share":

                summary["majority_vote_share"],

            "pipeline_time_ms":

                summary["pipeline_time_ms"],

            "feature_extraction_ms":

                summary["feature_extraction_ms"],

            "classifier_prediction_ms":

                summary["classifier_prediction_ms"]

        })


        total_pipeline_ms += (

            summary["pipeline_time_ms"]

        )


        print("\nRecording:", recording)

        print("MATLAB variable:", variable)

        print("Actual class:", CLASS_NAMES[true_label])

        print(

            "Predicted condition:",

            summary["predicted_condition"]

        )

        print(

            "Correct windows:",

            int(predictions["correct"].sum()),

            "/",

            len(predictions)

        )

        print(

            "Vote share:",

            summary["majority_vote_share"]

        )


    # =======================
    # Aggregate final results
    # =======================

    test_predictions = pd.concat(

        prediction_tables,

        ignore_index=True

    )


    recording_df = pd.DataFrame(

        recording_summaries

    )


    y_true = test_predictions["true_label"]

    y_pred = test_predictions["predicted_label"]


    test_accuracy = accuracy_score(

        y_true,

        y_pred

    )


    macro_precision = precision_score(

        y_true,

        y_pred,

        labels=LABELS,

        average="macro",

        zero_division=0

    )


    macro_recall = recall_score(

        y_true,

        y_pred,

        labels=LABELS,

        average="macro",

        zero_division=0

    )


    macro_f1 = f1_score(

        y_true,

        y_pred,

        labels=LABELS,

        average="macro",

        zero_division=0

    )


    recording_accuracy = recording_df[

        "recording_correct"

    ].mean()


    report = classification_report(

        y_true,

        y_pred,

        labels=LABELS,

        target_names=CLASS_NAMES,

        zero_division=0

    )


    cm = confusion_matrix(

        y_true,

        y_pred,

        labels=LABELS

    )


    metrics = {

        "model": model_name,

        "feature_group": config["feature_group"],

        "number_of_features": len(features),

        "training_windows": len(development_df),

        "training_recordings": len(development_ids),

        "test_windows": len(test_predictions),

        "test_recordings": len(recording_df),

        "training_accuracy": float(train_accuracy),

        "test_accuracy": float(test_accuracy),

        "test_macro_precision": float(macro_precision),

        "test_macro_recall": float(macro_recall),

        "test_macro_f1": float(macro_f1),

        "recording_level_accuracy":

            float(recording_accuracy),

        "training_time_ms":

            float(training_time_ms),

        "model_file_size_bytes":

            model_size_bytes,

        "pipeline_ms_per_window":

            float(

                total_pipeline_ms

                / len(test_predictions)

            )

    }


    print("\n" + "=" * 60)

    print("FINAL TEST METRICS")

    print("=" * 60)


    print(json.dumps(metrics, indent=4))


    print("\nClassification report:\n")

    print(report)


    print("\nConfusion matrix:\n")

    print(cm)


    # =======================
    # Save final evaluation
    # =======================

    test_predictions.to_csv(

        RESULTS_DIR / "final_test_predictions.csv",

        index=False

    )


    recording_df.to_csv(

        RESULTS_DIR

        / "final_test_recording_summary.csv",

        index=False

    )


    (

        RESULTS_DIR / "final_test_metrics.json"

    ).write_text(

        json.dumps(metrics, indent=4),

        encoding="utf-8"

    )


    (

        RESULTS_DIR

        / "final_test_classification_report.txt"

    ).write_text(

        report,

        encoding="utf-8"

    )


    # =======================
    # Plot final test matrix
    # =======================

    plt.figure(figsize=(8, 6))


    sns.heatmap(

        cm,

        annot=True,

        fmt="d",

        cmap="Blues",

        vmin=0,

        vmax=50,

        xticklabels=CLASS_NAMES,

        yticklabels=CLASS_NAMES

    )


    plt.title(

        f"Final Test Confusion Matrix - 3 HP\n"

        f"{model_name} | Accuracy: "

        f"{test_accuracy:.2%}"

    )


    plt.xlabel("Predicted condition")

    plt.ylabel("Actual condition")

    plt.tight_layout()


    plt.savefig(

        RESULTS_DIR

        / "final_test_confusion_matrix.png",

        dpi=200,

        bbox_inches="tight"

    )


    print("\nFinal evaluation saved successfully.")

    print("PASS: Raw signal features verified.")

    print("PASS: Model serialization verified.")

    print("Model training and testing completed.")


    plt.show()


if __name__ == "__main__":

    main()