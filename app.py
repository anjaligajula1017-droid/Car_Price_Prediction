
import streamlit as st
import pandas as pd
import joblib

# Load saved files
model = joblib.load("car_price_model.pkl")
scaler = joblib.load("car_price_scaler.pkl")
columns = joblib.load("car_price_columns.pkl")

st.set_page_config(page_title="Car Price Prediction", page_icon="🚗")

st.title("🚗 Car Price Prediction")
st.write("Enter your car details to estimate its price.")

company = st.text_input("Car Company", placeholder="Example: Maruti")
fuel_type = st.selectbox("Fuel Type", ["Petrol", "Diesel", "CNG", "LPG"])
year = st.number_input("Manufacturing Year", min_value=1990, max_value=2026, value=2020)
kms_driven = st.number_input("Kilometers Driven", min_value=0, value=30000)

if st.button("Predict Price"):
    if not company.strip():
        st.error("Please enter the car company.")
    else:
        data = pd.DataFrame({
            "company": [company.strip()],
            "fuel_type": [fuel_type],
            "year": [year],
            "kms_driven": [kms_driven]
        })

        data = pd.get_dummies(data, columns=["company", "fuel_type"])
        data = data.reindex(columns=columns, fill_value=0)
        data = scaler.transform(data)

        prediction = model.predict(data)[0]

        st.success(f"Estimated Car Price: ₹{prediction:,.2f}")
        st.caption("This is a machine-learning estimate, not a guaranteed selling price.")
