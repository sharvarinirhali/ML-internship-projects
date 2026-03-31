import streamlit as st
from predict import predict_price

st.title("Vehicle Price Prediction")

vehicle = {}
vehicle["make"] = st.text_input("Make")
vehicle["model"] = st.text_input("Model")
vehicle["year"] = st.number_input("Year", min_value=1990, max_value=2026, step=1)
vehicle["engine"] = st.text_input("Engine")
vehicle["cylinders"] = st.number_input("Cylinders", min_value=2, max_value=12, step=1)
vehicle["fuel"] = st.text_input("Fuel Type")
vehicle["mileage"] = st.number_input("Mileage", min_value=0, step=100)
vehicle["transmission"] = st.text_input("Transmission")
vehicle["trim"] = st.text_input("Trim")
vehicle["body"] = st.text_input("Body Style")
vehicle["doors"] = st.number_input("Doors", min_value=2, max_value=5, step=1)
vehicle["exterior_color"] = st.text_input("Exterior Color")
vehicle["interior_color"] = st.text_input("Interior Color")
vehicle["drivetrain"] = st.text_input("Drivetrain")

if st.button("Predict Price"):
    price = predict_price(vehicle)
    st.success(f"Estimated Price: ${price}")