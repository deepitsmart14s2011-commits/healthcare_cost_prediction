import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from src.config import RAW_DATA_PATH, CLEANED_DATA_PATH


NUMERIC_FEATURES = [
    "age",
    "bmi",
    "children"
]

CATEGORICAL_FEATURES = [
    "sex",
    "smoker",
    "region"
]

TARGET = "charges"


def clean_data(df):

    df = df.copy()

    # Standardize column names
    df.columns = df.columns.str.strip().str.lower()

    # Remove exact duplicate records
    df = df.drop_duplicates()

    # Convert numeric columns
    for column in NUMERIC_FEATURES + [TARGET]:
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

    # Invalid values
    df.loc[df["age"] <= 0, "age"] = pd.NA
    df.loc[df["bmi"] <= 0, "bmi"] = pd.NA
    df.loc[df["children"] < 0, "children"] = pd.NA
    df.loc[df["charges"] <= 0, "charges"] = pd.NA

    # Normalize categorical text
    for column in CATEGORICAL_FEATURES:
        df[column] = (
            df[column]
            .astype("string")
            .str.strip()
            .str.lower()
        )

    # Remove rows where target is missing
    df = df.dropna(subset=[TARGET])

    # Save cleaned dataset
    df.to_csv(CLEANED_DATA_PATH, index=False)

    print("Data cleaning completed!")
    print("Cleaned shape:", df.shape)
    print("\nMissing values:")
    print(df.isnull().sum())

    return df


def create_preprocessor():

    numeric_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy="median")
            ),
            (
                "scaler",
                StandardScaler()
            )
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy="most_frequent")
            ),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore")
            )
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numeric",
                numeric_pipeline,
                NUMERIC_FEATURES
            ),
            (
                "categorical",
                categorical_pipeline,
                CATEGORICAL_FEATURES
            )
        ]
    )

    return preprocessor


if __name__ == "__main__":

    df = pd.read_csv(RAW_DATA_PATH)

    cleaned_df = clean_data(df)

    print("\nCleaned dataset saved at:")
    print(CLEANED_DATA_PATH)