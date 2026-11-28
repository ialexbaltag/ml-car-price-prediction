from pathlib import Path

import joblib
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, OrdinalEncoder

from sklearn.model_selection import train_test_split


# file paths
INPUT_DATA_PATH = "data/cars_data_featured.csv"
OUTPUT_DATA_DIR = Path("data/processed")
MODEL_DIR = Path("models")

X_TRAIN_PATH = OUTPUT_DATA_DIR / "X_train.csv"
X_TEST_PATH = OUTPUT_DATA_DIR / "X_test.csv"

Y_TRAIN_PATH = OUTPUT_DATA_DIR / "y_train.csv"
Y_TEST_PATH = OUTPUT_DATA_DIR / "y_test.csv"

PREPROCESSOR_PATH = MODEL_DIR / "preprocessor.joblib"


# target variable

TARGET_COLUMN = "priceusd"

# numerical features

NUMERICAL_FEATURES = [
    "car_age",
    "mileage_kilometers",
    "mileage_per_year",
    # "engine_volume_liters",
    "is_newer_car",
    "is_high_mileage"
]



# categorical features

CATEGORICAL_FEATURES = [
    "brand_model",
    "condition",
    "fuel_type",
    "color",
    "transmission",
    "drive_unit",
    "segment"
]

def get_all_feature_columns()->list[str]:
    return NUMERICAL_FEATURES+CATEGORICAL_FEATURES



# separate features and target

def _separate_features_target(
    df: pd.DataFrame
) -> tuple[pd.DataFrame, pd.Series]:

    X = df[get_all_feature_columns()].copy()

    y = df[TARGET_COLUMN].copy()

    return X, y



# numerical preprocessing pipeline

def _create_numerical_pipeline() -> Pipeline:

    numerical_pipeline = Pipeline(
        steps=[
            ("imputer",SimpleImputer(strategy="median")),
            ("scaler",StandardScaler())
        ]
    )

    return numerical_pipeline



# categorical preprocessing pipeline

def _create_categorical_pipeline() -> Pipeline:

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer",SimpleImputer(strategy="constant", fill_value="unknown")),
            ("encoder",OneHotEncoder(handle_unknown="ignore",sparse_output=True))
        ]
    )

    return categorical_pipeline


# create ColumnTransformer
def _create_preprocessor() -> ColumnTransformer:

    numerical_pipeline = _create_numerical_pipeline()

    categorical_pipeline = _create_categorical_pipeline()

    preprocessor = ColumnTransformer(
        transformers=[
            ("numerical", numerical_pipeline, NUMERICAL_FEATURES),
            ("categorical", categorical_pipeline, CATEGORICAL_FEATURES)
        ],
        remainder="drop"
    )

    return preprocessor

