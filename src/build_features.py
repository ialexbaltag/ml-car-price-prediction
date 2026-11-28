import pandas as pd
from pathlib import Path

INPUT_DATA_PATH = "data/cars_data_cleaned.csv"
FEATURES_DATA_PATH = "data/cars_data_featured.csv"



# calculate car age

def _create_car_age(df: pd.DataFrame) -> pd.DataFrame:

    df = df.copy()

    if "year" in df.columns:

        # Convert year column to datetime
        df["year"] = pd.to_datetime(
            df["year"],
            format="%Y",
            errors="coerce"
        )

        # Calculate car age
        current_year = pd.Timestamp.now().year

        df["car_age"] = (
            current_year - df["year"].dt.year
        )

        # Remove invalid negative ages
        df.loc[df["car_age"] < 0, "car_age"] = pd.NA

    return df


# calculate average mileage per year
def _create_mileage_per_year(df: pd.DataFrame) -> pd.DataFrame:

    df = df.copy()

    if "mileage_kilometers" in df.columns and "car_age" in df.columns:

        df["mileage_per_year"] = (
            df["mileage_kilometers"] /
            df["car_age"].replace(0, pd.NA)
        )

    return df


# convert engine volume from cm3 to liters

def _create_engine_volume_liters(df: pd.DataFrame) -> pd.DataFrame:

    df = df.copy()

    if "volume_cm_3" in df.columns:

        df["engine_volume_liters"] = (
            df["volume_cm_3"] / 1000
        )

    return df


# indetify if a car is newer below 5 years

def _create_is_newer_car(df: pd.DataFrame) -> pd.DataFrame:

    df = df.copy()

    if "car_age" in df.columns:

        df["is_newer_car"] = (
            df["car_age"] <= 5
        ).astype("Int64")

    return df


# function for cars with high mileage

def _create_is_high_mileage(df: pd.DataFrame) -> pd.DataFrame:

    df = df.copy()

    if "mileage_kilometers" in df.columns:

        df["is_high_mileage"] = (
            df["mileage_kilometers"] > 200000
        ).astype("Int64")

    return df


#function to combine car's name like make and model

def _create_brand_model(df: pd.DataFrame) -> pd.DataFrame:

    df = df.copy()

    if "make" in df.columns and "model" in df.columns:

        df["brand_model"] = (
            df["make"].astype("string").str.strip()
            + " "
            + df["model"].astype("string").str.strip()
        )

        df["brand_model"] = df["brand_model"].str.strip()

    return df



def build_features(df: pd.DataFrame) -> pd.DataFrame:

    df_features = (
        df
        .pipe(_create_car_age)
        .pipe(_create_mileage_per_year)
        .pipe(_create_engine_volume_liters)
        .pipe(_create_is_newer_car)
        .pipe(_create_is_high_mileage)
        .pipe(_create_brand_model)
        .reset_index(drop=True)
    )

    return df_features

INPUT_DATA_PATH = "data/cars_data_cleaned.csv"
FEATURES_DATA_PATH = "data/cars_data_featured.csv"

def main() -> None:
    """Load cleaned data, build features, and save the feature-engineered dataset."""
    print("Loading cleaned dataset...")
 
    df_cleaned = pd.read_csv(INPUT_DATA_PATH)
 
    print("Building features...")
 
    df_features = build_features(df_cleaned)
 
    print("Saving feature-engineered dataset...")
 
    df_features.to_csv(FEATURES_DATA_PATH, index=False)
 
    print(f"Feature-engineered dataset saved to: {FEATURES_DATA_PATH}")
    
    
if __name__ == "__main__":
    main()