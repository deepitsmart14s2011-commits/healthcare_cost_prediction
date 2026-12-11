import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import (
    RandomForestRegressor,
    GradientBoostingRegressor
)

from src.config import (
    RAW_DATA_PATH,
    MODEL_DIR
)

from src.preprocessing import (
    clean_data,
    create_preprocessor,
    NUMERIC_FEATURES,
    CATEGORICAL_FEATURES,
    TARGET
)


def train_models():

    # Load and clean data
    df = pd.read_csv(RAW_DATA_PATH)

    df = clean_data(df)

    # Separate features and target
    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]

    y = df[TARGET]

    # Split dataset
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42
    )

    print("Training records:", len(X_train))
    print("Testing records:", len(X_test))

    # Define models
    models = {

        "Linear Regression": LinearRegression(),

        "Decision Tree": DecisionTreeRegressor(
            max_depth=5,
            random_state=42
        ),

        "Random Forest": RandomForestRegressor(
            n_estimators=200,
            max_depth=8,
            random_state=42,
            n_jobs=-1
        ),

        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=150,
            learning_rate=0.05,
            max_depth=2,
            random_state=42
        )
    }

    results = {}

    best_score = float("-inf")
    best_model = None
    best_model_name = None

    for name, estimator in models.items():

        pipeline = Pipeline(
            steps=[
                ("preprocessor", create_preprocessor()),
                ("model", estimator)
            ]
        )

        pipeline.fit(X_train, y_train)

        score = pipeline.score(X_test, y_test)

        results[name] = {
            "R2 Score": score,
            "Pipeline": pipeline
        }

        print(f"{name}: R2 = {score:.4f}")

        if score > best_score:

            best_score = score
            best_model = pipeline
            best_model_name = name

    # Save best model
    model_path = MODEL_DIR / "healthcare_cost_model.joblib"

    joblib.dump(best_model, model_path)

    # Save split information for evaluation
    split_path = MODEL_DIR / "test_data.joblib"

    joblib.dump(
        {
            "X_test": X_test,
            "y_test": y_test
        },
        split_path
    )

    print("\nBest model:", best_model_name)
    print("Best R2 score:", round(best_score, 4))
    print("Model saved at:", model_path)


if __name__ == "__main__":
    train_models()