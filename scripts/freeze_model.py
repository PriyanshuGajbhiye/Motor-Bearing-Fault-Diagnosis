from pathlib import Path

import json

import pandas as pd


ROOT = Path(__file__).resolve().parent.parent

RESULTS_DIR = ROOT / "results"


# Load optimization results
results = pd.read_csv(

    RESULTS_DIR / "optimization_results.csv"

)


# Revised selection policy
# 1. Clean validation F1
# 2. Worst-case gain F1
# 3. Mean gain F1
# 4. Fewer features
# 5. Grouped cross-validation F1
# 6. Simpler classifier preference

ranking = results.sort_values(

    by=[

        "validation_macro_f1",

        "worst_gain_macro_f1",

        "mean_gain_macro_f1",

        "n_features",

        "cv_macro_f1",

        "preference"

    ],

    ascending=[

        False,

        False,

        False,

        True,

        False,

        True

    ],

    na_position="last",

    kind="stable"

).reset_index(drop=True)


best = ranking.iloc[0]


config = {

    "model": best["model"],

    "feature_group": best["feature_group"],

    "features": json.loads(

        best["features"]

    ),

    "parameters": json.loads(

        best["parameters"]

    ),

    "cv_macro_f1": (

        None

        if pd.isna(best["cv_macro_f1"])

        else float(best["cv_macro_f1"])

    ),

    "validation_macro_f1": float(

        best["validation_macro_f1"]

    ),

    "worst_gain_macro_f1": float(

        best["worst_gain_macro_f1"]

    ),

    "mean_gain_macro_f1": float(

        best["mean_gain_macro_f1"]

    ),

    "selection_policy": [

        "Highest clean validation macro F1",

        "Highest worst-case gain macro F1",

        "Highest mean gain macro F1",

        "Fewest input features",

        "Highest grouped cross-validation macro F1",

        "Simpler classifier preference"

    ]

}


output_path = (

    RESULTS_DIR / "final_model_config.json"

)


output_path.write_text(

    json.dumps(

        config,

        indent=4

    ),

    encoding="utf-8"

)


ranking.to_csv(

    RESULTS_DIR / "final_model_ranking.csv",

    index=False

)


print("Final model configuration frozen:\n")

print(

    json.dumps(config, indent=4)

)

print("\nConfiguration saved to:")

print(output_path)

print("\nFinal test recordings remain unevaluated.")