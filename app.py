
import streamlit as st
import pandas as pd
import joblib

# Page configuration
st.set_page_config(
    page_title="California Housing Predictor",
    page_icon="🏠",
    layout="wide"
)

# Load model
model = joblib.load("linear_regression_model.pkl")

# Main heading
st.title("🏠 California Housing Price Predictor")
st.write("An ML-powered application built using Linear Regression.")

st.divider()

# Sidebar
st.sidebar.title("About")
st.sidebar.info(
    "This application predicts median house values "
    "using a trained Linear Regression model."
)

st.subheader("Enter House Details")

col1, col2 = st.columns(2)

with col1:
    st.markdown("### 🏡 Property Details")
    med_inc = st.number_input("Median Income", min_value=0.0, value=5.0)
    house_age = st.number_input("House Age", min_value=0.0, value=20.0)
    ave_rooms = st.number_input("Average Rooms", min_value=0.0, value=5.0)
    ave_bedrms = st.number_input("Average Bedrooms", min_value=0.0, value=1.0)

with col2:
    st.markdown("### 📍 Location & Population")
    population = st.number_input("Population", min_value=0.0, value=1000.0)
    ave_occup = st.number_input("Average Occupancy", min_value=0.0, value=3.0)
    latitude = st.number_input("Latitude", value=34.0)
    longitude = st.number_input("Longitude", value=-118.0)

st.divider()

if st.button("🔮 Predict House Price", use_container_width=True):

    input_data = pd.DataFrame([[
        med_inc, house_age, ave_rooms, ave_bedrms,
        population, ave_occup, latitude, longitude
    ]], columns=[
        "MedInc", "HouseAge", "AveRooms", "AveBedrms",
        "Population", "AveOccup", "Latitude", "Longitude"
    ])

    prediction = model.predict(input_data)[0]
    price = prediction * 100000

    st.success(f"Predicted Median House Value: ${price:,.2f}")
