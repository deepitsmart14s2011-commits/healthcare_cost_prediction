import sys
from pathlib import Path

import streamlit as st

# Add project root to Python path
BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from src.predict import predict_healthcare_cost


st.set_page_config(
    page_title="Healthcare Cost Prediction",
    page_icon="🏥",
    layout="wide"
)

st.title("Healthcare Cost Prediction System")

st.write(
    "Enter the beneficiary details to estimate "
    "healthcare costs using a trained ML model."
)

st.divider()

col1, col2 = st.columns(2)

with col1:

    age = st.number_input(
        "Age",
        min_value=18,
        max_value=100,
        value=35
    )

    sex = st.selectbox(
        "Sex",
        ["male", "female"]
    )

    bmi = st.number_input(
        "BMI",
        min_value=10.0,
        max_value=70.0,
        value=28.5,
        step=0.1
    )

with col2:

    children = st.number_input(
        "Number of dependents",
        min_value=0,
        max_value=10,
        value=1
    )

    smoker = st.selectbox(
        "Smoking status",
        ["no", "yes"]
    )

    region = st.selectbox(
        "Region",
        [
            "northeast",
            "northwest",
            "southeast",
            "southwest"
        ]
    )

st.divider()

if st.button(
    "Predict Healthcare Cost",
    type="primary"
):

    try:

        prediction = predict_healthcare_cost(
            age=age,
            sex=sex,
            bmi=bmi,
            children=children,
            smoker=smoker,
            region=region
        )


        



        st.success("Prediction completed!")

        st.metric(
            label="Estimated Healthcare Cost",
            value=f"${prediction:,.2f}"
        )

        st.caption(
            "Educational estimate based on the public "
            "US medical-cost dataset. Not a medical "
            "assessment or an insurance quote."
        )

    except FileNotFoundError:

        st.error(
            "Trained model not found. Run python -m src.train first."
        )

# -----------------------------------
# EDA VISUALIZATION DASHBOARD
# -----------------------------------

st.divider()

st.header("Healthcare Cost Analysis Dashboard")

st.write(
    "Explore the relationships between customer "
    "characteristics and healthcare costs."
)

FIGURES_DIR = BASE_DIR / "reports" / "figures"


# Chart configuration

charts = [

    (
        "1. Healthcare Charges Distribution",
        "charges_distribution.png"
    ),

    (
        "2. Age vs Healthcare Charges",
        "age_vs_charges.png"
    ),

    (
        "3. BMI vs Healthcare Charges",
        "bmi_vs_charges.png"
    ),

    (
        "4. Smoking Status vs Healthcare Charges",
        "smoker_vs_charges.png"
    ),

    (
        "5. Region vs Healthcare Charges",
        "region_vs_charges.png"
    ),

    (
        "6. Model Feature Importance",
        "feature_importance.png"
    )

]


# Display charts in two columns

for i in range(0, len(charts), 2):

    col1, col2 = st.columns(2)

    for col, (title, filename) in zip(
        [col1, col2],
        charts[i:i + 2]
    ):

        image_path = FIGURES_DIR / filename

        with col:

            st.subheader(title)

            if image_path.exists():

                st.image(
                    str(image_path),
                    use_container_width=True
                )

            else:

                st.info(
                    f"{filename} not generated yet."
                )


st.divider()

st.caption(
    "Healthcare Cost Prediction | Machine Learning Project"
)
