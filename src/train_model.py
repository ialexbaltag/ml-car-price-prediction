# import joblib
# import pandas as pd
# from pathlib import Path
# from sklearn.linear_model import LinearRegression
# from sklearn.model_selection import train_test_split
# from sklearn.pipeline import Pipeline


# from data_preprocessing import(
#     TARGET_COLUMN,
#     _separate_features_target,
#     _create_preprocessor
# )


# INPUT_DATA_PATH = "data/cars_data_featured.csv"

# OUTPUT_DATA_DIR = Path("data/processed")
# MODEL_DIR = Path("models")

# X_TRAIN_PATH = OUTPUT_DATA_DIR / "X_train.csv"
# X_TEST_PATH = OUTPUT_DATA_DIR / "X_test.csv"

# Y_TRAIN_PATH = OUTPUT_DATA_DIR / "y_train.csv"
# Y_TEST_PATH = OUTPUT_DATA_DIR / "y_test.csv"

# PREPROCESSOR_PATH = MODEL_DIR / "preprocessor.joblib"


# print("Loading dataset...")
# df=pd.read_csv(INPUT_DATA_PATH)


# # split dataset into train and test

# print("Splitting features and target...")
# X,y=_separate_features_target(df)
# print(X.shape)
# print(y.shape)


# print("Splitting data into training and test sets...")
# def _split_dataset(X: pd.DataFrame,y: pd.Series):

#     X_train, X_test, y_train, y_test = train_test_split(
#         X,
#         y,
#         test_size=0.2,
#         random_state=42
#     )

#     return X_train, X_test, y_train, y_test

# model_pipeline = Pipeline(
#     steps=[
#         ("preprocessor",_create_preprocessor()),
#         ("regressor", LinearRegression())
#     ]
# )

# # build preprocessing pipeline and training model
# print("Creating pipeline and training model...")

# def preprocess(df: pd.DataFrame):

#     X, y = _separate_features_target(df)

#     X_train, X_test, y_train, y_test = _split_dataset(X,y)

#     preprocessor = _create_preprocessor()

#     # Fit only on training data
#     X_train_processed = preprocessor.fit_transform(X_train)

#     # Transform test data using training parameters
#     X_test_processed = preprocessor.transform(X_test)

#     return (
#         X_train_processed,
#         X_test_processed,
#         y_train,
#         y_test,
#         preprocessor
#     )



# # main function to start from terminal
# def main() -> None:

#     print("Loading feature-engineered dataset...")

#     df = pd.read_csv(INPUT_DATA_PATH)

#     print("\nDataset shape:")
#     print(df.shape)

#     print("\nStarting preprocessing...")

#     (
#         X_train,
#         X_test,
#         y_train,
#         y_test,
#         preprocessor
#     ) = preprocess(df)

#     # Create output directories
#     OUTPUT_DATA_DIR.mkdir(parents=True, exist_ok=True)
#     MODEL_DIR.mkdir(parents=True, exist_ok=True)

#     print("\nSaving processed datasets...")

#     # Save processed matrices as CSV
#     feature_names = preprocessor.get_feature_names_out()

#     X_train_df = pd.DataFrame(
#         X_train.toarray() if hasattr(X_train, "toarray") else X_train,
#         columns=feature_names
#     )

#     X_test_df = pd.DataFrame(
#         X_test.toarray() if hasattr(X_test, "toarray") else X_test,
#         columns=feature_names
#     )

#     X_train_df.to_csv(X_TRAIN_PATH, index=False)
#     X_test_df.to_csv(X_TEST_PATH, index=False)

#     y_train.to_csv(Y_TRAIN_PATH, index=False)
#     y_test.to_csv(Y_TEST_PATH, index=False)

#     # Save fitted preprocessor
#     joblib.dump(preprocessor, PREPROCESSOR_PATH)

#     print("\nPreprocessing completed successfully!")

#     print("\nTraining data shape:", X_train.shape)
#     print("Testing data shape:", X_test.shape)

#     print("\nNumber of processed features:")
#     print(len(feature_names))

#     print("\nSaved files:")
#     print(X_TRAIN_PATH)
#     print(X_TEST_PATH)
#     print(Y_TRAIN_PATH)
#     print(Y_TEST_PATH)
#     print(PREPROCESSOR_PATH)


# if __name__ == "__main__":
#     main()
