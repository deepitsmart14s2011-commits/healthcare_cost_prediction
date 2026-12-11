import json
import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from src.config import (
    MODEL_DIR,
    METRICS_DIR,
    PROCESSED_DATA_DIR
)


def evaluate_model():

    # Load model and test data
    model = joblib.load(
        MODEL_DIR / "healthcare_cost_model.joblib"
    )

    test_data = joblib.load(
        MODEL_DIR / "test_data.joblib"
    )

    X_test = test_data["X_test"]
    y_test = test_data["y_test"]

    # Predict
    predictions = model.predict(X_test)

    # Metrics
    mae = mean_absolute_error(
        y_test,
        predictions
    )

    rmse = np.sqrt(
        mean_squared_error(
            y_test,
            predictions
        )
    )

    r2 = r2_score(
        y_test,
        predictions
    )

    print("\nMODEL EVALUATION")
    print("--------------------------")
    print(f"MAE:  ${mae:,.2f}")
    print(f"RMSE: ${rmse:,.2f}")
    print(f"R2 Score: {r2:.4f}")

    # Save metrics
    metrics = {
        "MAE": float(mae),
        "RMSE": float(rmse),
        "R2 Score": float(r2)
    }

    with open(
        METRICS_DIR / "model_metrics.json",
        "w"
    ) as file:

        json.dump(metrics, file, indent=4)

    # Save actual and predicted values
    comparison = pd.DataFrame({
        "Actual Charges": y_test.values,
        "Predicted Charges": predictions,
        "Absolute Error": np.abs(
            y_test.values - predictions
        )
    })

    comparison.to_csv(
        PROCESSED_DATA_DIR / "predictions.csv",
        index=False
    )

    print("\nEvaluation files saved successfully!")


from sklearn.inspection import permutation_importance
import matplotlib.pyplot as plt

from src.config import FIGURES_DIR


def plot_feature_importance():

    model = joblib.load(
        MODEL_DIR / "healthcare_cost_model.joblib"
    )

    test_data = joblib.load(
        MODEL_DIR / "test_data.joblib"
    )

    X_test = test_data["X_test"]
    y_test = test_data["y_test"]

    result = permutation_importance(
        model,
        X_test,
        y_test,
        n_repeats=10,
        random_state=42,
        scoring="r2"
    )

    importance = pd.DataFrame({
        "Feature": X_test.columns,
        "Importance": result.importances_mean
    })

    importance = importance.sort_values(
        "Importance",
        ascending=True
    )

    plt.figure(figsize=(9, 5))

    plt.barh(
        importance["Feature"],
        importance["Importance"]
    )

    plt.title("Permutation Feature Importance")
    plt.xlabel("Mean decrease in R2 after shuffling")

    plt.tight_layout()

    plt.savefig(
        FIGURES_DIR / "feature_importance.png"
    )

    plt.close()

    print(importance.sort_values(
        "Importance",
        ascending=False
    ))


if __name__ == "__main__":
    evaluate_model()
    plot_feature_importance()


