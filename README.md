# ML-CAR-PRICE-PREDICTION

Here will be some instructions and infos about this project.
This is a sample of how a machine learning is predicting the prices of cars 
based on data from cars.csv file.
This file contains the columns:
make,model,priceUSD,year,condition,mileage(kilometers),fuel_type,volume(cm3),color,transmission,drive_unit,segment.
After the used script build_features.py it results a file named cars_data_featured.csv. but before that i cleaned the data and results 
I put them in a file named cars_data_cleaned.csv.This file is result of the script file clean_data.py.
After this operations I created data_preprocessing.py. In this file is the code for pre training some models, like
LinearRegression(),  DecisionTreeRegressor(), RandomForestRegressor() and GradientBoostingRegressor().The code in which these 
models are activated is in the script train.py.In same file are the predictions created also.After that I created evaluate.py file
in which i made the comparison between these models.I compared the metrics regression like MAE (Mean Absolute Error), MSE (Mean squared Error), RMSE (Root Mean Squared Error) and R² (Determination Coefficient). 
All the project can be used by execution of the files from src folder like train.py, evaluate.py, build_features.py, clean_data.py
data_preprocessing.py.
The results will apear in data/processed folder and models folder.


