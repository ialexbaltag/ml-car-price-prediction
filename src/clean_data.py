from pathlib import Path
import re

import pandas as pd

RAW_DATA_PATH="data/cars.csv"
CLEANED_DATA_PATH="data/cars_data_cleaned.csv"

# standardised the name of columns 
def _standardize_column_names(df: pd.DataFrame) -> pd.DataFrame:
 
    df = df.copy()
 
    new_columns = []
 
    for col in df.columns:
        clean_col = col.strip().lower()
 
        clean_col = clean_col.replace("(", "_")
        clean_col = clean_col.replace(")", "")
        clean_col = clean_col.replace("-", "_")
        clean_col = clean_col.replace("/", "_")
 
        clean_col = re.sub(r"\s+", "_", clean_col)
        clean_col = re.sub(r"[^a-z0-9_]", "", clean_col)
        clean_col = re.sub(r"_+", "_", clean_col)
        clean_col = clean_col.strip("_")
 
        new_columns.append(clean_col)
 
    df.columns = new_columns
 
    return df

# eliminate the empty spaces from column names 
def _strip_string_values(df: pd.DataFrame) -> pd.DataFrame:
 
    df = df.copy()
 
    text_columns = df.select_dtypes(include=["str"]).columns
 
    for col in text_columns:
        df[col] = df[col].astype(str).str.strip()
 
    return df


# replace the missing values with NA
MISSING_LIKE_VALUES = {
    "",
    " ",
    "nan",
    "NaN",
    "NAN",
    "null",
    "Null",
    "NULL",
    "none",
    "None",
    "NONE",
}

def _replace_missing_like_values(df: pd.DataFrame) -> pd.DataFrame:
 
    df = df.copy()
 
    df = df.replace(list(MISSING_LIKE_VALUES), pd.NA)
 
    return df


# convert numeric cloumns
def _convert_numeric_columns(df: pd.DataFrame) -> pd.DataFrame:
 
    df = df.copy()
 
    numeric_columns = [
        "priceusd",
        "year",
        "mileage_kilometers",
        "volume_cm_3",
    ]
 
    for col in numeric_columns:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
 
    return df

#standardised categorial values
def _clean_categorical_values(df: pd.DataFrame) -> pd.DataFrame: 
    df = df.copy() 
    categorical_columns = [ 
    "make", 
    "model", 
    "condition", 
    "fuel_type", 
    "color", 
    "transmission",
    "drive_unit",
     "segment"
    ] 
    
    for col in categorical_columns: 
        if col in df.columns: 
            df[col] = ( 
                df[col] 
                .astype("string") 
                .str.strip() 
                .str.lower() 
            ) 
            
    return df


# remove missing values
def _remove_rows_with_missing_target(df: pd.DataFrame) -> pd.DataFrame:
 
    df = df.copy()
 
    df = df.dropna(subset=["priceusd"])
 
    return df

def _remove_rows_with_missing_target_drive_unit(df: pd.DataFrame) -> pd.DataFrame:
 
    df = df.copy()
 
    df = df.dropna(subset=["drive_unit"])
 
    return df

# standardised values of drive unit column
def _standardize_drive_unit(df: pd.DataFrame) -> pd.DataFrame:

    df = df.copy()

    if "drive_unit" in df.columns:

        drive_unit_mapping = {
            "fwd": "front wheel drive",
            "front wheel drive": "front wheel drive",
            "front-wheel drive": "front wheel drive",
            "front wheel": "front wheel drive",

            "rwd": "rear wheel drive",
            "rear wheel drive": "rear wheel drive",
            "rear-wheel drive": "rear wheel drive",
            "rear wheel": "rear wheel drive",

            "4wd": "four wheel drive",
            "4x4": "four wheel drive",
            "four wheel drive": "four wheel drive",

            "awd": "all wheel drive",
            "all wheel drive": "all wheel drive"
        }

        df["drive_unit"] = (
            df["drive_unit"]
            .astype("string")
            .str.strip()
            .str.lower()
            .replace(drive_unit_mapping)
        )

    return df



def clean(df: pd.DataFrame) -> pd.DataFrame:
 
    df_clean = (
        df
        .pipe(_standardize_column_names)
        .pipe(_strip_string_values)
        .pipe(_replace_missing_like_values)
        .pipe(_convert_numeric_columns)
        .pipe(_clean_categorical_values)
        .pipe(_remove_rows_with_missing_target)
        .pipe(_remove_rows_with_missing_target_drive_unit)
        .pipe(_standardize_drive_unit)   
        .reset_index(drop=True)
    )
 
    return df_clean 


# script start

def main() -> None:
    """Load raw data, clean it, and save the cleaned dataset."""
    print("Loading raw dataset...")
 
    df_raw = pd.read_csv(RAW_DATA_PATH)
 
    print("Cleaning dataset...")
 
    df_cleaned = clean(df_raw)
 
    print("Saving cleaned dataset...")
 
    df_cleaned.to_csv(CLEANED_DATA_PATH, index=False)
 
    print(f"Cleaned dataset saved to: {CLEANED_DATA_PATH}")
   
   
    
if __name__ == "__main__":
    main()