
import streamlit as st
import pandas as pd
import joblib

from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

model = joblib.load("water_quality_model_sourav.pkl")
scaler = joblib.load("water_quality_scaler_sourav.pkl")

st.set_page_config(
    page_title="Water Quality Prediction",
    page_icon="💧"
)

st.title("💧 Water Quality Prediction System")
st.write("Enter the water quality parameters to predict water potability.")

st.subheader("Water Quality Parameters")

ph = st.number_input("pH", value=7.0)
hardness = st.number_input("Hardness", value=200.0)
solids = st.number_input("Solids", value=15000.0)
chloramines = st.number_input("Chloramines", value=7.0)
sulfate = st.number_input("Sulfate", value=300.0)
conductivity = st.number_input("Conductivity", value=400.0)
organic_carbon = st.number_input("Organic Carbon", value=10.0)
trihalomethanes = st.number_input("Trihalomethanes", value=60.0)
turbidity = st.number_input("Turbidity", value=4.0)

if st.button("Predict Water Quality"):

    input_data = pd.DataFrame([[
        ph, hardness, solids, chloramines, sulfate,
        conductivity, organic_carbon, trihalomethanes, turbidity
    ]], columns=[
        "ph", "Hardness", "Solids", "Chloramines",
        "Sulfate", "Conductivity", "Organic_carbon",
        "Trihalomethanes", "Turbidity"
    ])

    if isinstance(model, (
        LogisticRegression,
        KNeighborsClassifier,
        SVC
    )):
        input_data = scaler.transform(input_data)

    prediction = model.predict(input_data)

    st.subheader("Prediction Result")

    if prediction[0] == 1:
        st.success("The model predicts that the water is POTABLE.")
    else:
        st.error("The model predicts that the water is NOT POTABLE.")

    st.warning(
        "This is an educational machine learning prediction. "
        "Laboratory testing is required to confirm drinking-water safety."
    )
