import joblib
import pandas as pd
import numpy as np

def safe_transform(le, value):
    """
    Safely transform a label using LabelEncoder.
    If the label is unseen, extend the encoder's classes_.
    """
    if value in le.classes_:
        return le.transform([value])[0]
    else:
        le.classes_ = np.append(le.classes_, value)
        return le.transform([value])[0]

def predict_price(vehicle_features: dict):
    # Load model and encoders
    model = joblib.load("models/vehicle_price_model.pkl")
    encoders = joblib.load("models/encoders.pkl")

    # Create DataFrame from input
    df = pd.DataFrame([vehicle_features])

    # Add missing columns with default values
    expected_features = model.feature_names_in_
    for col in expected_features:
        if col not in df.columns:
            df[col] = "Unknown" if col in encoders else 0

    # Reorder columns to match training
    df = df[expected_features]

    # Encode categorical columns
    for col, le in encoders.items():
        df[col] = df[col].apply(lambda x: safe_transform(le, str(x)))

    # Predict
    prediction = model.predict(df)[0]
    return round(prediction, 2)

if __name__ == "__main__":
    sample_vehicle = {
        "name": "Toyota Camry LE",
        "description": "Reliable midsize sedan with great fuel economy",
        "make": "Toyota",
        "model": "Camry",
        "year": 2019,
        "engine": "2.5L",
        "cylinders": 4,
        "fuel": "Gasoline",
        "mileage": 30000,
        "transmission": "Automatic",
        "trim": "LE",
        "body": "Sedan",
        "doors": 4,
        "exterior_color": "White",
        "interior_color": "Black",
        "drivetrain": "Front-wheel Drive"
    }

    print("Predicted Price:", predict_price(sample_vehicle))