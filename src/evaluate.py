import pandas as pd

from pathlib import Path

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


# configuration

PREDICTIONS_PATH = Path(
    "data/processed/predictions.csv"
)

RESULTS_PATH = Path(
    "data/processed/model_evaluation.csv"
)

TARGET_COLUMN = "actual_priceusd"



# load predictions
def load_predictions():

    print("\nLoading predictions...")

    df = pd.read_csv(PREDICTIONS_PATH)

    print(f"Predictions shape: {df.shape}")

    return df




# calculate the metrics
def calculate_metrics(y_actual, y_predicted):

    # Mean Absolute Error
    mae = mean_absolute_error(
        y_actual,
        y_predicted
    )

    # Mean Squared Error
    mse = mean_squared_error(
        y_actual,
        y_predicted
    )

    # Root Mean Squared Error
    rmse = mse ** 0.5

    # R-squared
    r2 = r2_score(
        y_actual,
        y_predicted
    )

    return {
        "MAE": mae,
        "MSE": mse,
        "RMSE": rmse,
        "R2": r2
    }



# evaluate all the models
def evaluate_models(df):

    print("\nEvaluating models...")

    prediction_columns = [
        column
        for column in df.columns
        if column.endswith("_prediction")
    ]

    if not prediction_columns:

        raise ValueError(
            "No prediction columns found in predictions.csv"
        )

    results = []

    y_actual = df[TARGET_COLUMN]

    for prediction_column in prediction_columns:

        model_name = (
            prediction_column
            .replace("_prediction", "")
            .replace("_", " ")
            .title()
        )

        y_predicted = df[prediction_column]

        metrics = calculate_metrics(
            y_actual,
            y_predicted
        )

        results.append({

            "Model": model_name,

            "MAE": metrics["MAE"],

            "MSE": metrics["MSE"],

            "RMSE": metrics["RMSE"],

            "R2": metrics["R2"]

        })

        print(f"\nModel: {model_name}")

        print(f"MAE:  {metrics['MAE']:.2f}")

        print(f"MSE:  {metrics['MSE']:.2f}")

        print(f"RMSE: {metrics['RMSE']:.2f}")

        print(f"R2:   {metrics['R2']:.4f}")

    results_df = pd.DataFrame(results)

    return results_df



# models rank

def rank_models(results_df):

    print("\nRanking models...")

    # Sortare după RMSE.
    # Valoarea mai mică indică o eroare mai redusă.

    results_df = results_df.sort_values(
        by="RMSE",
        ascending=True
    ).reset_index(drop=True)

    results_df.insert(
        0,
        "Rank",
        range(1, len(results_df) + 1)
    )

    return results_df


# save the results
def save_results(results_df):

    RESULTS_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    results_df.to_csv(
        RESULTS_PATH,
        index=False
    )

    print(f"\nResults saved to: {RESULTS_PATH}")



# main

def main():

    print("\nUSED CAR PRICE PREDICTION")
    print("=" * 60)

    # Load predictions
    predictions_df = load_predictions()

    # Identify prediction columns
    prediction_columns = [
        column
        for column in predictions_df.columns
        if column.endswith("_prediction")
    ]

    # Validate required columns
    required_columns = [
        TARGET_COLUMN
    ] + prediction_columns

    missing_columns = [
        column
        for column in required_columns
        if column not in predictions_df.columns
    ]

    if missing_columns:

        raise ValueError(
            f"Missing columns: {missing_columns}"
        )

    if not prediction_columns:

        raise ValueError(
            "No prediction columns found."
        )

    # Convert values to numeric
    predictions_df[required_columns] = (
        predictions_df[required_columns]
        .apply(pd.to_numeric, errors="coerce")
    )

    # Remove invalid rows
    predictions_df = predictions_df.dropna(
        subset=required_columns
    )

    if predictions_df.empty:

        raise ValueError(
            "No valid rows available for evaluation."
        )

    # Evaluate models
    results_df = evaluate_models(
        predictions_df
    )

    # Rank models
    results_df = rank_models(
        results_df
    )

    # Save results
    save_results(
        results_df
    )

    # Display results
    print("\n" + "=" * 60)

    print("MODEL EVALUATION RESULTS")

    print("=" * 60)

    print(
        results_df.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}"
        )
    )

    print("\nEvaluation completed successfully!")


if __name__ == "__main__":

    main()