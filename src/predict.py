import joblib
import pandas as pd

from src.config import MODEL_DIR


def predict_healthcare_cost(
    age,
    sex,
    bmi,
    children,
    smoker,
    region
):

    model_path = MODEL_DIR / "healthcare_cost_model.joblib"

    model = joblib.load(model_path)

    # Create input DataFrame
    customer = pd.DataFrame([{
        "age": age,
        "sex": sex,
        "bmi": bmi,
        "children": children,
        "smoker": smoker,
        "region": region
    }])

    prediction = model.predict(customer)[0]

    return float(prediction)


if __name__ == "__main__":

    estimated_cost = predict_healthcare_cost(
        age=35,
        sex="male",
        bmi=28.5,
        children=1,
        smoker="no",
        region="southeast"
    )

    print(
        f"Estimated healthcare cost: ${estimated_cost:,.2f}"
    )