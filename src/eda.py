import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from src.config import (
    RAW_DATA_PATH,
    FIGURES_DIR
)

from src.preprocessing import clean_data


def run_eda():

    df = pd.read_csv(RAW_DATA_PATH)

    df = clean_data(df)

    sns.set_theme(style="whitegrid")

    # 1. Charges distribution
    plt.figure(figsize=(9, 5))

    sns.histplot(
        data=df,
        x="charges",
        kde=True
    )

    plt.title("Distribution of Healthcare Charges")
    plt.xlabel("Healthcare Charges (USD)")
    plt.ylabel("Number of Customers")

    plt.tight_layout()

    plt.savefig(
        FIGURES_DIR / "charges_distribution.png"
    )

    plt.close()

    # 2. Age vs charges
    plt.figure(figsize=(9, 5))

    sns.scatterplot(
        data=df,
        x="age",
        y="charges",
        hue="smoker"
    )

    plt.title("Age vs Healthcare Charges")

    plt.tight_layout()

    plt.savefig(
        FIGURES_DIR / "age_vs_charges.png"
    )

    plt.close()

    # 3. BMI vs charges
    plt.figure(figsize=(9, 5))

    sns.scatterplot(
        data=df,
        x="bmi",
        y="charges",
        hue="smoker"
    )

    plt.title("BMI vs Healthcare Charges")

    plt.tight_layout()

    plt.savefig(
        FIGURES_DIR / "bmi_vs_charges.png"
    )

    plt.close()

    # 4. Smoker vs charges
    plt.figure(figsize=(8, 5))

    sns.boxplot(
        data=df,
        x="smoker",
        y="charges"
    )

    plt.title("Smoking Status vs Healthcare Charges")

    plt.tight_layout()

    plt.savefig(
        FIGURES_DIR / "smoker_vs_charges.png"
    )

    plt.close()

    # 5. Region vs charges
    plt.figure(figsize=(9, 5))

    sns.barplot(
        data=df,
        x="region",
        y="charges",
        errorbar=None
    )

    plt.title("Average Charges by Region")

    plt.tight_layout()

    plt.savefig(
        FIGURES_DIR / "region_vs_charges.png"
    )

    plt.close()

    print("EDA completed!")
    print("Charts saved in:", FIGURES_DIR)

    print("\nAverage charges by smoking status:")
    print(df.groupby("smoker")["charges"].mean())


if __name__ == "__main__":
    run_eda()