
import streamlit as st
import numpy as np
import tensorflow as tf
from sklearn.preprocessing import StandardScaler,LabelEncoder,OneHotEncoder
import pandas as pd
import pickle

# Load the trained model
model = tf.keras.models.load_model("regression_model.h5")

# Load the encoders and scaler
with open('label_encoder_gender.pkl', 'rb') as file:
    label_encoder_gender = pickle.load(file)

with open('onehot_encoder_geo.pkl', 'rb') as file:
    onehot_encoder_geo = pickle.load(file)

with open('scaler.pkl', 'rb') as file:
    scaler = pickle.load(file)

with open('feature_columns.pkl', 'rb') as file:
    feature_columns = pickle.load(file)

# Streamlit application
st.title("Estimated Salary Prediction")

# User inputs
country = st.selectbox('country',onehot_encoder_geo.categories_[0])
gender = st.selectbox('gender',label_encoder_gender.classes_)
age = st.slider('Age', 18, 92)
balance = st.number_input('Balance', min_value=0.0)
credit_score = st.number_input('Credit Score', min_value=300, max_value=900)
exited = st.selectbox('churn',[0,1])
tenure = st.slider('tenure', 0, 10)
num_of_products = st.slider(' Products_number', 1, 4)
has_cr_card = st.selectbox('Credit_card', [0, 1])
is_active_member = st.selectbox('active_member', [0, 1])

# Prepare input data

input_data = pd.DataFrame({
    'credit_score': [credit_score],
    'gender': [label_encoder_gender.transform([gender])[0]],
    'age': [age],
    'tenure': [tenure],
    'balance': [balance],
    'products_number': [num_of_products],
    'credit_card': [has_cr_card],
    'active_member': [is_active_member],
    'churn': [exited]
})

    

    # One-hot encode Geography
geo_encoded = onehot_encoder_geo.transform([[country]]).toarray()
geo_encoded_df = pd.DataFrame(geo_encoded, columns=onehot_encoder_geo.get_feature_names_out())
    

# Combine encoded columns
input_data = pd.concat(
    [input_data.reset_index(drop=True), geo_encoded_df],
    axis=1
)

# Arrange columns in training order
input_data = input_data[feature_columns]

# Scale input data
input_data_scaled = scaler.transform(input_data)

# Make prediction
prediction = model.predict(input_data_scaled)
prediction_salary = prediction[0][0]

# Display result
st.write(f'predicted Estimated Salary: ${prediction_salary:2f}')
