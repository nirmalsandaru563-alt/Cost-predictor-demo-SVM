import streamlit as st
import pandas as pd
import joblib

# 1. Load the SVM files
model = joblib.load('svm_model.pkl')
scaler = joblib.load('scaler.pkl')
model_columns = joblib.load('model_columns_svm.pkl')

st.title("🏗️ SVM Construction Cost Predictor")

# 2. User Inputs
p_type = st.selectbox("Project Type", ['Residential', 'Commercial', 'Industrial', 'Other'])
area = st.number_input("Floor Area (m²)", value=100.0)
floors = st.number_input("No. of Floors", min_value=1, value=1)

# 3. Create input row
input_df = pd.DataFrame(0, index=[0], columns=model_columns)
input_df['Floor Area (m²)'] = area
input_df['No. of Floors'] = floors
target_col = f"Project Type_{p_type}"
if target_col in input_df.columns:
    input_df[target_col] = 1

# --- THE SVM SECRET SAUCE ---
# 4. Scale the user input using the saved scaler
input_scaled = scaler.transform(input_df)

# 5. Predict
if st.button("Calculate SVM Estimate"):
    prediction = model.predict(input_scaled)[0]
    st.success(f"### SVM Predicted Cost: {prediction:.2f} LKR Million")
