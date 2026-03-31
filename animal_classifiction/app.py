import os
import cv2
import numpy as np
import streamlit as st
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
import joblib

# Parameters
IMG_SIZE = 64
DATASET_PATH = r"C:\Users\Sharvari\OneDrive\Desktop\animal_classifiction\dataset"

# Load dataset
def load_data(dataset_path):
    X, y = [], []
    classes = os.listdir(dataset_path)
    for label, animal in enumerate(classes):
        animal_path = os.path.join(dataset_path, animal)
        for file in os.listdir(animal_path):
            img_path = os.path.join(animal_path, file)
            img = cv2.imread(img_path, cv2.IMREAD_COLOR)
            if img is not None:
                img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
                X.append(img.flatten())
                y.append(label)
    return np.array(X), np.array(y), classes

# Train model (only once, then save)
if not os.path.exists("animal_model.pkl"):
    X, y, classes = load_data(DATASET_PATH)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    clf = SVC(kernel='linear')
    clf.fit(X_train, y_train)
    joblib.dump((clf, classes), "animal_model.pkl")
else:
    clf, classes = joblib.load("animal_model.pkl")

# Streamlit UI
st.title("🐾 Animal Image Classifier")
st.write("Upload an image of an animal, and I’ll predict its class!")

uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])
if uploaded_file is not None:
    # Read image
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    st.image(img, channels="BGR", caption="Uploaded Image", use_column_width=True)

    # Preprocess
    img_resized = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    features = img_resized.flatten().reshape(1, -1)

    # Predict
    prediction = clf.predict(features)[0]
    st.success(f"Prediction: {classes[prediction]}")