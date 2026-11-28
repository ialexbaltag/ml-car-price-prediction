import pandas as pd
import joblib

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LinearRegression

from sklearn.tree import DecisionTreeRegressor

from sklearn.ensemble import (
    RandomForestRegressor,
    GradientBoostingRegressor
)

# Importăm funcțiile din preprocessing.py
from src.data_preprocessing import (
    _separate_features_target,
    _create_preprocessor
)


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

DATA_PATH = Path("data/cars_data_featured.csv")

MODELS_DIR = Path("models")

PROCESSED_DIR = Path("data/processed")

TARGET_COLUMN = "priceusd"

TEST_SIZE = 0.2

RANDOM_STATE = 42


# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

def load_data():

    print("\nLoading dataset...")

    df = pd.read_csv(DATA_PATH)

    print(f"Dataset shape: {df.shape}")

    return df


# --------------------------------------------------
# SPLIT DATA
# --------------------------------------------------

def split_data(df):

    print("\nSeparating features and target...")

    X, y = _separate_features_target(df)

    print(f"Features shape: {X.shape}")
    print(f"Target shape: {y.shape}")

    print("\nSplitting dataset into training and testing...")

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE
    )

    print(f"Training samples: {X_train.shape[0]}")
    print(f"Testing samples: {X_test.shape[0]}")

    return X_train, X_test, y_train, y_test


# --------------------------------------------------
# CREATE MODELS
# --------------------------------------------------

def create_models():

    models = {

        "Linear Regression": LinearRegression(),

        "Decision Tree": DecisionTreeRegressor(
            random_state=RANDOM_STATE
        ),

        "Random Forest": RandomForestRegressor(
            n_estimators=100,
            random_state=RANDOM_STATE,
            n_jobs=-1
        ),

        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=100,
            learning_rate=0.1,
            max_depth=3,
            random_state=RANDOM_STATE
        )

    }

    return models


# --------------------------------------------------
# TRAIN SINGLE MODEL
# --------------------------------------------------

def train_model(model, X_train, y_train):

    # Fiecare model primește propriul preprocessor.

    preprocessor = _create_preprocessor()

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("regressor", model)
        ]
    )

    pipeline.fit(X_train, y_train)

    return pipeline


# --------------------------------------------------
# SAVE MODEL
# --------------------------------------------------

def save_model(model, model_name):

    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    file_name = model_name.lower().replace(" ", "_")

    model_path = MODELS_DIR / f"{file_name}.joblib"

    joblib.dump(model, model_path)

    print(f"Model saved: {model_path}")


# --------------------------------------------------
# TRAIN ALL MODELS
# --------------------------------------------------

def train_all_models(X_train, y_train):

    models = create_models()

    trained_models = {}

    for model_name, model in models.items():

        print("\n" + "=" * 50)

        print(f"Training: {model_name}")

        trained_model = train_model(
            model,
            X_train,
            y_train
        )

        trained_models[model_name] = trained_model

        save_model(
            trained_model,
            model_name
        )

        print(f"{model_name} training completed!")

    return trained_models


# --------------------------------------------------
# GENERATE PREDICTIONS
# --------------------------------------------------

def generate_predictions(
    trained_models,
    X_test,
    y_test
):

    print("\nGenerating predictions...")

    predictions_df = pd.DataFrame(
        index=X_test.index
    )

    predictions_df["actual_priceusd"] = y_test

    for model_name, model in trained_models.items():

        predictions = model.predict(X_test)

        column_name = (
            model_name.lower()
            .replace(" ", "_")
            + "_prediction"
        )

        predictions_df[column_name] = predictions

        print(f"Predictions generated: {model_name}")

    return predictions_df


# --------------------------------------------------
# SAVE PREDICTIONS
# --------------------------------------------------

def save_predictions(predictions_df):

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    predictions_path = PROCESSED_DIR / "predictions.csv"

    predictions_df.to_csv(
        predictions_path,
        index=False
    )

    print(f"\nPredictions saved: {predictions_path}")


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():

    print("\nUSED CAR PRICE PREDICTION")
    print("=" * 50)

    # 1. Load dataset
    df = load_data()

    # 2. Split dataset
    X_train, X_test, y_train, y_test = split_data(df)

    # 3. Train four models
    trained_models = train_all_models(
        X_train,
        y_train
    )

    # 4. Generate predictions
    predictions_df = generate_predictions(
        trained_models,
        X_test,
        y_test
    )

    # 5. Save predictions for evaluation
    save_predictions(predictions_df)

    print("\n" + "=" * 50)
    print("ALL MODELS TRAINED SUCCESSFULLY!")
    print("=" * 50)

    print("\nPrediction preview:")

    print(predictions_df.head(10))


if __name__ == "__main__":
    main()