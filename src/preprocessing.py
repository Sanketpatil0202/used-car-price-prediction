import pandas as pd


def clean_data(df):
    df=df.copy()
    df=df.dropna()
    df=df.drop_duplicates()
    df=df.reset_index(drop=True)
    return df

def feature_engineering(df):
    df=df.copy()
    df["engine"] = df["engine"].str.replace(" CC", "").astype(int)

    df["mileage_value"] = df["mileage"].str.extract(
        r"(\d+\.?\d*)", expand=False
    ).astype(float)

    df["max_power"] = pd.to_numeric(
        df["max_power"].str.replace(" bhp", ""),
        errors="coerce"
    )

    df["torque_value"] = df["torque"].str.extract(
        r"(\d+\.?\d*)", expand=False
    ).astype(float)

    mask = df["torque"].str.contains("kgm", case=False, na=False)
    df.loc[mask, "torque_value"] *= 9.80665

    df["brand"] = df["name"].str.split().str[0]
    df["car_age"] = 2020 - df["year"]
    df["mileage_unit"] = df["mileage"].str.split().str[-1]
    df = df.drop(columns=["year", "name", "torque", "mileage"])
    
    return df


from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, MinMaxScaler

def build_preprocessor():
    categorical_cols = ["fuel", "transmission", "seller_type",    "owner", "brand", "mileage_unit"]

    numerical_cols = ["km_driven", "engine", "max_power","seats", "mileage_value", "torque_value", "car_age"]

    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols),
            ("num", MinMaxScaler(), numerical_cols)
        ],
        remainder="drop"
    )
    return preprocessor