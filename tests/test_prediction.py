import pytest

from src.predict import predict_healthcare_cost


def test_prediction_returns_number():

    result = predict_healthcare_cost(
        age=35,
        sex="male",
        bmi=28.5,
        children=1,
        smoker="no",
        region="southeast"
    )

    assert isinstance(result, float)


def test_prediction_is_positive():

    result = predict_healthcare_cost(
        age=40,
        sex="female",
        bmi=25.0,
        children=2,
        smoker="no",
        region="northwest"
    )

    assert result > 0


def test_prediction_handles_smoker():

    result = predict_healthcare_cost(
        age=45,
        sex="male",
        bmi=30.0,
        children=2,
        smoker="yes",
        region="southwest"
    )

    assert result > 0