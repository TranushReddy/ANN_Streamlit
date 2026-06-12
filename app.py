
import streamlit as st
import pandas as pd
import joblib
import tensorflow as tf
import numpy as np

model = tf.keras.models.load_model("model/ann.keras")
scaler = joblib.load("model/scaler.pkl")

st.title("Employee Attrition Predictor using ANN")
up = st.file_uploader("Upload CSV", type=["csv"])

if up:
    df = pd.read_csv(up)
    
    # Drop columns that are constant or identifiers and should not be used as features
    x = df.drop(['Attrition', 'EmployeeCount', 'EmployeeNumber', 'Over18', 'StandardHours'], axis=1, errors='ignore')
    
    # Encode categorical variables using one-hot encoding
    x = pd.get_dummies(x, drop_first=True)
    
    # Feature Scaling
    numerical_features = x.select_dtypes(include=['int64', 'float64']).columns
    x[numerical_features] = scaler.transform(x[numerical_features])
    
    # Make predictions
    p = model.predict(x)
    
    # Create output dataframe
    out = df.copy()
    out["Attrition_Probability"] = p
    out["Prediction"] = ["Yes" if v >= 0.5 else "No" for v in p]
    
    st.subheader("Predictions")
    st.dataframe(out['Prediction'])
    
    st.dataframe(out.head())
    st.download_button("Download Predictions", out.to_csv(index=False), "predictions.csv", "text/csv")
