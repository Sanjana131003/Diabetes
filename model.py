import pickle

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


DATA_FILE = "diabetes.csv"
MODEL_FILE = "diabetes_model.pkl"
TARGET_COLUMN = "Outcome"

FEATURE_COLUMNS = [
    "Pregnancies",
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
    "DiabetesPedigreeFunction",
    "Age",
]

ZERO_AS_MISSING_COLUMNS = [
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
]


def load_data(file_path=DATA_FILE):
    """Load the diabetes dataset and validate the expected columns."""
    data = pd.read_csv(file_path)
    required_columns = FEATURE_COLUMNS + [TARGET_COLUMN]
    missing_columns = [column for column in required_columns if column not in data.columns]

    if missing_columns:
        raise ValueError(f"Missing required columns: {', '.join(missing_columns)}")

    return data[required_columns].copy()


def clean_data(data):
    """Replace invalid medical zero values with missing values."""
    cleaned_data = data.copy()
    cleaned_data[ZERO_AS_MISSING_COLUMNS] = cleaned_data[ZERO_AS_MISSING_COLUMNS].replace(
        0, np.nan
    )
    return cleaned_data


def build_model():
    """Create a beginner-friendly preprocessing and Logistic Regression pipeline."""
    preprocessing = ColumnTransformer(
        transformers=[
            (
                "numeric",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                FEATURE_COLUMNS,
            )
        ]
    )

    return Pipeline(
        steps=[
            ("preprocessing", preprocessing),
            ("classifier", LogisticRegression(max_iter=1000, random_state=42)),
        ]
    )


def train_model():
    """Train, evaluate, and save the diabetes prediction model."""
    data = clean_data(load_data())
    X = data[FEATURE_COLUMNS]
    y = data[TARGET_COLUMN]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    model = build_model()
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    matrix = confusion_matrix(y_test, y_pred)

    with open(MODEL_FILE, "wb") as file:
        pickle.dump(model, file)

    return accuracy, matrix


if __name__ == "__main__":
    try:
        accuracy, matrix = train_model()
        print("Model trained successfully.")
        print(f"Accuracy: {accuracy:.2f}")
        print("Confusion Matrix:")
        print(matrix)
    except Exception as error:
        print(f"Training failed: {error}")
