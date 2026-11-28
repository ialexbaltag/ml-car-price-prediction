# import pandas as pd
# import joblib
# from sklearn.model_selection import train_test_split
# from pathlib import Path

# from data_preprocessing import( 
#     _separate_features_target
# )

# DATA_PATH="data/cars_data_featured.csv"
# MODEL_PATH="models/preprocessor.joblib"

# print("Loading dataset...")

# df=pd.read_csv(DATA_PATH)


# print("Splitting features and target...")
# X,y=_separate_features_target(df)

# print("Creating the same train/test split...")

# X_train, X_test, y_train, y_test=train_test_split(
#     X,y,test_size=0.2,
#     random_state=42
# )

# print("Loading saved mode...")
# loaded_model=joblib.load(MODEL_PATH)

# print("Selecting random test examples...")

# sample_X=X_test.sample(10, random_state=42)
# sample_y=y_test.loc[sample_X.index]

# print("Making predictions...")
# sample_predictions=loaded_model.predict(sample_X)

# prediction_preview=pd.DataFrame(
#     {
#         "actual_priceusd":sample_y.values,
#         "predicted_priceusd":sample_predictions
#     }
# )

# print(prediction_preview)