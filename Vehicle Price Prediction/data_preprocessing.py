import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

def load_and_clean_data(path="data/dataset.csv"):
    df = pd.read_csv(path)

    # Drop rows with missing target
    df = df.dropna(subset=["price"])

    # Fill missing numeric values with median
    numeric_cols = df.select_dtypes(include=["int64", "float64"]).columns
    for col in numeric_cols:
        df[col] = df[col].fillna(df[col].median())

    # Encode categorical features
    cat_cols = df.select_dtypes(include=["object"]).columns
    encoders = {}
    for col in cat_cols:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))
        encoders[col] = le

    X = df.drop("price", axis=1)
    y = df["price"]

    return train_test_split(X, y, test_size=0.2, random_state=42), encoders