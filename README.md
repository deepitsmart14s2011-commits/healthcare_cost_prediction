
# Healthcare Cost Prediction

## Project Overview

A Machine Learning regression project that estimates individual
medical insurance charges using demographic and lifestyle features.

## Objective

Predict healthcare costs using:

- Age
- Sex
- BMI
- Number of dependents
- Smoking status
- Region

## Technologies

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Streamlit
- Pytest

## Machine Learning Algorithms

1. Linear Regression
2. Decision Tree Regressor
3. Random Forest Regressor
4. Gradient Boosting Regressor

## Evaluation Metrics

- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- R2 Score

## Project Structure

```text
healthcare_cost_prediction/
├── data/
├── notebooks/
├── src/
├── models/
├── reports/
├── app/
├── tests/
├── requirements.txt
└── README.md
```

## How to Run

Install dependencies:

```bash
pip install -r requirements.txt
```

Train the models:

```bash
python -m src.train
```

Evaluate:

```bash
python -m src.evaluate
```

Run tests:

```bash
python -m pytest -v
```

Launch the application:

```bash
streamlit run app/streamlit_app.py
```

## Dataset

Medical Cost Personal Dataset, originally published on Kaggle.

The dataset represents US medical insurance charges in USD.

## Limitations

This is an educational model trained on a small public dataset.
It is not a clinical decision system, a validated actuarial model,
or an actual insurance premium calculator.


# Project Screenshots

## 1. Healthcare Cost Prediction Dashboard

![Prediction Dashboard](docs/images/01_prediction_dashboard.png)

## 2. Healthcare Charges Distribution

![Charges Distribution](docs/images/02_charges_distribution.png)

## 3. Age Analysis

![Age Analysis](docs/images/03_age_analysis.png)

## 4. BMI Analysis

![BMI Analysis](docs/images/04_bmi_analysis.png)

## 5. Smoking Analysis

![Smoking Analysis](docs/images/05_smoking_analysis.png)

## 6. Region Analysis

![Region Analysis](docs/images/06_region_analysis.png)

## 7. Feature Importance

![Feature Importance](docs/images/07_feature_importance.png)

## 8. Model Evaluation

![Model Evaluation](docs/images/08_model_evaluation.png)

## 9. Pytest Results

![Pytest Results](docs/images/09_pytest_results.png)

## 10. Project Structure

![Project Structure](docs/images/10_project_structure.png)
