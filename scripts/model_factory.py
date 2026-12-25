from sklearn.pipeline import Pipeline

from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LogisticRegression

from sklearn.svm import SVC

from sklearn.ensemble import RandomForestClassifier


def make_models():

    models = {

        # Model 1: Logistic Regression
        "Logistic Regression": Pipeline([

            (
                "scaler",
                StandardScaler()
            ),

            (
                "classifier",
                LogisticRegression(
                    C=1.0,
                    solver="lbfgs",
                    max_iter=2000,
                    random_state=42
                )
            )

        ]),


        # Model 2: Linear SVM
        "Linear SVM": Pipeline([

            (
                "scaler",
                StandardScaler()
            ),

            (
                "classifier",
                SVC(
                    kernel="linear",
                    C=1.0
                )
            )

        ]),


        # Model 3: RBF SVM
        "RBF SVM": Pipeline([

            (
                "scaler",
                StandardScaler()
            ),

            (
                "classifier",
                SVC(
                    kernel="rbf",
                    C=1.0,
                    gamma="scale"
                )
            )

        ]),


        # Model 4: Random Forest
        "Random Forest": RandomForestClassifier(

            n_estimators=100,

            max_depth=6,

            min_samples_leaf=2,

            max_features="sqrt",

            bootstrap=True,

            random_state=42,

            n_jobs=1

        )

    }

    return models