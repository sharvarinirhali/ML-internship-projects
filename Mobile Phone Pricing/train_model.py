# train_model.py

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.ensemble import RandomForestClassifier

def main():
    # Load dataset
    df = pd.read_csv("dataset.csv")

    # Split features and target
    X = df.drop("price_range", axis=1)
    y = df["price_range"]

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Feature scaling
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Model training
    rf = RandomForestClassifier(random_state=42)
    param_grid = {
        "n_estimators": [100, 200],
        "max_depth": [None, 10],
        "min_samples_split": [2, 5]
    }

    grid = GridSearchCV(rf, param_grid, cv=5, scoring="accuracy", n_jobs=-1)
    grid.fit(X_train_scaled, y_train)
    best_rf = grid.best_estimator_

    # Evaluation
    y_pred = best_rf.predict(X_test_scaled)
    print("Accuracy:", accuracy_score(y_test, y_pred))
    print("\nClassification Report:\n", classification_report(y_test, y_pred))

    # Feature importance
    importances = best_rf.feature_importances_
    feat_names = X.columns
    feat_imp = pd.DataFrame({"Feature": feat_names, "Importance": importances})
    feat_imp = feat_imp.sort_values(by="Importance", ascending=False)

    plt.figure(figsize=(10,6))
    sns.barplot(x="Importance", y="Feature", data=feat_imp)
    plt.title("Feature Importance")
    plt.show()

    # Save model and scaler
    joblib.dump(best_rf, "model.pkl")
    joblib.dump(scaler, "scaler.pkl")
    print("Model and scaler saved successfully!")

if __name__ == "__main__":
    main()