from pathlib import Path

import joblib
import pandas as pd
from sklearn.linear_model import LinearRegression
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



# split dataset into train and test

print("Splitting data into training and test sets...")
def _split_dataset(X: pd.DataFrame,y: pd.Series):

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    return X_train, X_test, y_train, y_test

# liniar regression
model_pipeline = Pipeline(
    steps=[
        ("preprocessor",_create_preprocessor()),
        ("regressor", LinearRegression())
    ]
)


# build preprocessing pipeline and training model
print("Creating pipeline and training model...")

def preprocess(df: pd.DataFrame):

    X, y = _separate_features_target(df)

    X_train, X_test, y_train, y_test = _split_dataset(X,y)

    preprocessor = _create_preprocessor()

    # Fit only on training data
    X_train_processed = preprocessor.fit_transform(X_train)

    # Transform test data using training parameters
    X_test_processed = preprocessor.transform(X_test)

    return (
        X_train_processed,
        X_test_processed,
        y_train,
        y_test,
        preprocessor
    )
    
    
    
# main

def main() -> None:

    print("Loading feature-engineered dataset...")

    df = pd.read_csv(INPUT_DATA_PATH)

    print("\nDataset shape:")
    print(df.shape)

    print("\nStarting preprocessing...")

    (
        X_train,
        X_test,
        y_train,
        y_test,
        preprocessor
    ) = preprocess(df)

    # Create output directories
    OUTPUT_DATA_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    print("\nSaving processed datasets...")

    # Save processed matrices as CSV
    feature_names = preprocessor.get_feature_names_out()

    X_train_df = pd.DataFrame(
        X_train.toarray() if hasattr(X_train, "toarray") else X_train,
        columns=feature_names
    )

    X_test_df = pd.DataFrame(
        X_test.toarray() if hasattr(X_test, "toarray") else X_test,
        columns=feature_names
    )

    X_train_df.to_csv(X_TRAIN_PATH, index=False)
    X_test_df.to_csv(X_TEST_PATH, index=False)

    y_train.to_csv(Y_TRAIN_PATH, index=False)
    y_test.to_csv(Y_TEST_PATH, index=False)

    # Save fitted preprocessor
    joblib.dump(preprocessor, PREPROCESSOR_PATH)

    print("\nPreprocessing completed successfully!")

    print("\nTraining data shape:", X_train.shape)
    print("Testing data shape:", X_test.shape)

    print("\nNumber of processed features:")
    print(len(feature_names))

    print("\nSaved files:")
    print(X_TRAIN_PATH)
    print(X_TEST_PATH)
    print(Y_TRAIN_PATH)
    print(Y_TEST_PATH)
    print(PREPROCESSOR_PATH)


if __name__ == "__main__":
    main()
    