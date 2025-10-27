import streamlit as st
import pandas as pd
import numpy as np
import time
from model import LoanApprovalModel

# Custom UI Styling
st.markdown("""
    <style>
    .stApp {
        background: linear-gradient(135deg, #f0f4f8, #d9e2ef) !important;
        min-height: 100vh;
        padding: 0 30px 60px 30px;
        font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
    }
    header.block-container {
        position: sticky;
        top: 0;
        background: #ffffffcc;
        backdrop-filter: saturate(180%) blur(10px);
        box-shadow: 0 2px 8px rgb(0 0 0 / 0.1);
        z-index: 999;
        padding: 15px 30px;
        border-radius: 0 0 20px 20px;
        margin-bottom: 30px;
    }
    .main-title {
        color: #2c3e50;
        font-weight: 700;
        font-size: 3rem;
        text-align: center;
        margin: 0;
        user-select:none;
    }
    div[data-baseweb="select"] > div {
        background: linear-gradient(90deg, #e0f7fa, #b2ebf2) !important;
        border-radius: 12px !important;
        border: 1px solid #6ec1e4 !important;
        font-size: 1rem !important;
        color: #000 !important;
        overflow: visible !important;
        white-space: nowrap !important;
    }

    div[data-baseweb="select"] > div:hover, input[type="number"]:focus {
        border-color: #27aae1 !important;
        outline: none !important;
        box-shadow: 0 0 5px #27aae1a8 !important;
    }
    div.stButton > button:first-child {
        background-color: #27ae60 !important;
        color: white !important;
        font-size: 1.2rem !important;
        border-radius: 14px !important;
        padding: 12px 40px !important;
        margin-top: 20px !important;
        font-weight: 700 !important;
        box-shadow: 0 6px 10px rgba(39, 174, 96, 0.4);
        transition: background-color 0.3s ease, box-shadow 0.3s ease;
        cursor: pointer;
        user-select:none;
    }
    div.stButton > button:first-child:hover {
        background-color: #2ecc71 !important;
        box-shadow: 0 8px 15px rgba(46, 204, 113, 0.6);
        color: white !important;
    }
    .input-summary {
        box-shadow: 0 8px 20px rgb(0 0 0 / 0.1);
        border-radius: 12px;
        padding: 0.75rem;
        background: white;
        margin-top: 20px;
    }
    .footer {
        text-align: center;
        color: #888;
        font-size: 0.9rem;
        margin-top: 60px;
        user-select:none;
    }
    </style>
""", unsafe_allow_html=True)

# Load the model
model = LoanApprovalModel(csv_path='data/Loan.csv')

st.markdown('<header><h1 class="main-title">🏦 Loan Approval Prediction App</h1></header>', unsafe_allow_html=True)

st.markdown("<p style='text-align: center; color: #34495e; font-size: 1.2rem; margin-bottom: 2rem;'>Fill in the details below and get an instant loan approval prediction powered by machine learning.</p>", unsafe_allow_html=True)

col1, col2 = st.columns(2)

with col1:
    age = st.number_input("Age", min_value=18, max_value=100, step=1)
    dependents = st.number_input("Number of Dependents", min_value=0, max_value=10, step=1)
    savings = st.number_input("Savings Account Balance", min_value=0, step=100)
    loan_purpose = st.selectbox("Loan Purpose", model.le_dict['LoanPurpose'].classes_)
    loan_amount = st.number_input("Loan Amount", min_value=0, step=500)
    employment_status = st.selectbox("Employment Status", model.le_dict['EmploymentStatus'].classes_)
    marital_status = st.selectbox("Marital Status", model.le_dict['MaritalStatus'].classes_)

with col2:
    credit_score = st.number_input("Credit Score", min_value=300, max_value=850, step=1)
    debt_to_income = st.number_input("Debt To Income Ratio", min_value=0.0, max_value=1.0, step=0.01, format="%.2f")
    checking = st.number_input("Checking Account Balance", min_value=0, step=100)
    annual_income = st.number_input("Annual Income", min_value=0, step=500)
    loan_duration = st.number_input("Loan Duration (months)", min_value=1, max_value=360, step=1)
    education_level = st.selectbox("Education Level", model.le_dict['EducationLevel'].classes_)

input_dict = {
    'Age': [age],
    'CreditScore': [credit_score],
    'NumberOfDependents': [dependents],
    'DebtToIncomeRatio': [debt_to_income],
    'SavingsAccountBalance': [savings],
    'CheckingAccountBalance': [checking],
    'LoanPurpose': [loan_purpose],
    'AnnualIncome': [annual_income],
    'LoanAmount': [loan_amount],
    'LoanDuration': [loan_duration],
    'EmploymentStatus': [employment_status],
    'EducationLevel': [education_level],
    'MaritalStatus': [marital_status]
}

input_df = pd.DataFrame(input_dict)

st.markdown("### Your Input Summary:")
st.dataframe(input_df.style.set_table_attributes('class="input-summary"'))

if st.button("Predict Loan Approval"):
    with st.spinner("Predicting..."):
        time.sleep(1)
        prediction, proba = model.predict(input_df)
    prob_percent = proba * 100
    if prediction == 1:
        st.success(f"🎉 Congratulations! Your loan is likely to be approved with probability {prob_percent:.2f}%.")
    else:
        st.error(f"🚫 Sorry, your loan is likely to be denied with probability {(100 - prob_percent):.2f}%.")

st.markdown('<div class="footer">&copy; 2025 Loan Prediction App</div>', unsafe_allow_html=True)
