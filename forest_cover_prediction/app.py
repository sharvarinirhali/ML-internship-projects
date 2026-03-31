import streamlit as st
import joblib

# Load the trained model
model = joblib.load("forest_cover_model.pkl")

st.title("Forest Cover Type Prediction (Demo)")

# Input fields
elevation = st.number_input("Elevation (m)")
aspect = st.number_input("Aspect (degrees)")
slope = st.number_input("Slope (degrees)")

# Predict button
if st.button("Predict"):
    prediction = model.predict([[elevation, aspect, slope]])[0]
    st.success(f"Predicted Cover Type: {prediction}")