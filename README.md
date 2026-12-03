# ML Car Price Prediction

A machine learning project for estimating the prices of used cars, based on technical and descriptive features from the `cars.csv` dataset.

## Description

This project involves building a complete regression pipeline to predict car prices in USD (`priceUSD`). The pipeline includes data exploration and cleaning, feature engineering, variable preprocessing, training various algorithms, and evaluating their performance.

The initial dataset contains the following columns:

- `make`, `model`, `priceUSD`, `year`, `condition`
- `mileage(kilometers)`, `fuel_type`, `volume(cm3)`
- `color`, `transmission`, `drive_unit`, `segment`

The notebook analyzes the data and compares four models: Linear Regression, Decision Tree Regressor, Random Forest Regressor, and Gradient Boosting Regressor. The primary comparison uses MAE, MSE, RMSE, and R². A confusion matrix can only be used as an additional tool—after grouping prices into categories—since the core task is a regression problem.

## Project structure

```text
ML-CAR-PRICE-PREDICTION/
│
├── data/
│   ├── cars.csv
│   └── processed/
│       ├── cars_data_cleaned.csv
│       └── cars_data_featured.csv
│
├── models/
│
├── notebooks/
│   └── car_price_prediction_analysis.ipynb
│
├── src/
│   ├── clean_data.py
│   ├── build_features.py
│   ├── data_preprocessing.py
│   ├── train.py
│   └── evaluate.py
│
├── README.md
└── requirements.txt
```

The structure above outlines the recommended organization. If the directory or file names in your local copy differ, the commands must be adjusted accordingly.

## Getting Started

### Dependencies

- Python 3.10 or a version compatible with the project's libraries
- Jupyter Notebook / JupyterLab
- pandas
- numpy
- scikit-learn
- matplotlib
- seaborn
- joblib

Installation:

```bash
python -m pip install pandas numpy scikit-learn matplotlib seaborn joblib jupyter
```

If the project includes a `requirements.txt` file, it is recommended to install the dependencies from that file:

```bash
python -m pip install -r requirements.txt
```

### Installing

1. Download or clone the repository.
2. Keep the source file `cars.csv` in the `data/` directory.
3. Verify the directory structure: `src/`, `data/`, `models/`, and `notebooks/`.
4. Create and activate a virtual environment (recommended).

Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

Linux / macOS:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### Executing the program

#### 1. Exploration and experimentation in the notebook

From the project's root directory:

```bash
jupyter notebook
```

Open `notebooks/car_price_prediction_analysis.ipynb` and execute the cells in order, from top to bottom. The notebook examines the data structure, analyzes missing values ​​and distributions, trains the models, and compares the results.

If the notebook is located in a different directory, adjust the `DATA_PATH` variable in the first code section. #### 2. Running the processing pipeline

From the main directory, the scripts can be run individually in the logical order shown below—provided that their implementations do not already orchestrate the steps automatically:

```bash
python src/clean_data.py
python src/build_features.py
python src/data_preprocessing.py
python src/train.py
python src/evaluate.py
```

Check each script to verify the input/output paths and the filenames being used. If `train.py` (or any other script) already invokes the preceding steps, there is no need to execute them twice.

#### 3. Results

Following the pipeline described in the project, processed files are saved to `data/processed/`, and trained models are saved to `models/`. The scripts may also generate files containing predictions or evaluation metrics; the exact filenames depend on the implementation within `src/`.

## Model evaluation

Models are compared using the following:

| Metric | Meaning | Interpretation |
|---|---|---|
| MAE | Mean Absolute Error | The average absolute error; lower is better. |
| MSE | Mean Squared Error | Penalizes large errors more heavily; lower is better. |
| RMSE | Root Mean Squared Error | The error expressed in the same units as the price; lower is better. |
| R² | Coefficient of Determination | The proportion of variance explained by the model; generally, values ​​closer to 1 are better. |

The final model should be selected based on the results obtained on the test data, rather than solely on its performance on the training data. ## Help

### `KeyError: 'priceUSD'`

This error occurs if the DataFrame does not contain a column named exactly `priceUSD`. Check it by running:

```python
print(df.columns.tolist())
```

Ensure that:
- you have loaded the correct file (`cars.csv`);
- the CSV header contains `priceUSD`;
- there are no extra spaces in the column names.

You can normalize the spaces in the header after loading the data:

```python
df.columns = df.columns.str.strip()
```

Do not rename the column without checking and updating all scripts that use it.

### File not found

Check the current directory and the path to the file:

```python
from pathlib import Path
print(Path.cwd())
print(Path("../data/cars.csv").exists())
```

### Other issues

- Verify that all libraries are installed in the active Python environment.
- Run the notebook starting from the first cell to create the necessary variables.
- Check column names and data types before training the models.
- Ensure that output directories exist or are created by the scripts.

## Authors

- Author: Fill in with the author's name.
- Repository: Fill in with the repository link, if the project is public.

## Version History

- **0.2**
- Expanded the notebook to include exploratory analysis, visualizations, and algorithm comparison. 
- Added evaluation using MAE, MSE, RMSE, and R². 
- Added residual analysis and a confusion matrix based on price categories. 
- Restructured the README documentation.
- **0.1**
- Initial version of the car price prediction workflow.

## License

No license is specified in the project materials. Add a `LICENSE` file and update this section if the project is distributed under a license.

## Acknowledgments

- [scikit-learn documentation](https://scikit-learn.org/stable/)
- [pandas documentation](https://pandas.pydata.org/docs/)
- [Matplotlib documentation](https://matplotlib.org/stable/)
- [Seaborn documentation](https://seaborn.pydata.org/)
