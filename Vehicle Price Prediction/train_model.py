
import os
os.makedirs("models", exist_ok=True)
import joblib
from sklearn.ensemble import RandomForestRegressor
from data_preprocessing import load_and_clean_data

def train_and_save_model():
    (X_train, X_test, y_train, y_test), encoders = load_and_clean_data()

    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    score = model.score(X_test, y_test)
    print(f"Model R^2 Score: {score:.2f}")

    joblib.dump(model, "models/vehicle_price_model.pkl")
    joblib.dump(encoders, "models/encoders.pkl")

if __name__ == "__main__":
    train_and_save_model()