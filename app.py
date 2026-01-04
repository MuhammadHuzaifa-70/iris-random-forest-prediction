import streamlit as st
import numpy as np
import joblib

# Load the trained model
model = joblib.load("iris_random_forest_model.pkl")

# Iris class labels
class_names = ["Setosa", "Versicolor", "Virginica"]

# App title
st.title("🌸 Iris Flower Prediction App")
st.write("Enter the flower measurements to predict the Iris species.")

# Sidebar for inputs
st.sidebar.header("Input Features")

sepal_length = st.sidebar.number_input(
    "Sepal Length (cm)", min_value=0.0, max_value=10.0, value=5.1
)
sepal_width = st.sidebar.number_input(
    "Sepal Width (cm)", min_value=0.0, max_value=10.0, value=3.5
)
petal_length = st.sidebar.number_input(
    "Petal Length (cm)", min_value=0.0, max_value=10.0, value=1.4
)
petal_width = st.sidebar.number_input(
    "Petal Width (cm)", min_value=0.0, max_value=10.0, value=0.2
)

# Prepare input for prediction
input_data = np.array([[sepal_length, sepal_width, petal_length, petal_width]])

# Prediction button
if st.button("Predict"):
    prediction = model.predict(input_data)
    predicted_class = class_names[prediction[0]]

    st.success(f"🌼 Predicted Iris Species: **{predicted_class}**")

