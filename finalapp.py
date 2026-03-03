import streamlit as st
import pandas as pd
import joblib

# ---------------- LOAD MODEL ----------------
model = joblib.load("loan_pipeline_model.pkl")
columns = joblib.load("model_columns.pkl")

st.set_page_config(page_title="Loan Approval Prediction", layout="wide")

st.title("🏦 Advanced Loan Approval Prediction System")
st.markdown("AI-Powered End-to-End ML Deployment")

# ---------------- CREATE EMPTY DATAFRAME ----------------
user_df = pd.DataFrame(0, index=[0], columns=columns)

# ---------------- NUMERIC INPUTS ----------------
st.header("📊 Financial Information")

Age = st.number_input("Age", 18, 100, 30)
AnnualIncome = st.number_input("Annual Income", 0)
CreditScore = st.number_input("Credit Score", 0)
Experience = st.number_input("Years of Experience", 0)
LoanAmount = st.number_input("Loan Amount", 0)
LoanDuration = st.number_input("Loan Duration (Months)", 0)
NumberOfDependents = st.number_input("Number Of Dependents", 0)
MonthlyDebtPayments = st.number_input("Monthly Debt Payments", 0)
CreditCardUtilizationRate = st.number_input("Credit Card Utilization Rate", 0.0)
NumberOfOpenCreditLines = st.number_input("Open Credit Lines", 0)
NumberOfCreditInquiries = st.number_input("Credit Inquiries", 0)
DebtToIncomeRatio = st.number_input("Debt To Income Ratio", 0.0)
PaymentHistory = st.number_input("Payment History Score", 0.0)
LengthOfCreditHistory = st.number_input("Length Of Credit History", 0)
SavingsAccountBalance = st.number_input("Savings Account Balance", 0)
CheckingAccountBalance = st.number_input("Checking Account Balance", 0)
TotalAssets = st.number_input("Total Assets", 0)
TotalLiabilities = st.number_input("Total Liabilities", 0)
MonthlyIncome = st.number_input("Monthly Income", 0)
UtilityBillsPaymentHistory = st.number_input("Utility Bills Payment History", 0.0)
JobTenure = st.number_input("Job Tenure (Years)", 0)
NetWorth = st.number_input("Net Worth", 0)
ApplicationYear = st.number_input("Application Year", 2024)
ApplicationMonth = st.number_input("Application Month", 1, 12)
ApplicationQuarter = st.number_input("Application Quarter", 1, 4)

# ---------------- CATEGORICAL INPUTS ----------------
st.header("👤 Personal Information")

EmploymentStatus = st.selectbox("Employment Status", ["Self-Employed", "Unemployed"])
EducationLevel = st.selectbox("Education Level", ["High School","Bachelor","Master","Doctorate"])
MaritalStatus = st.selectbox("Marital Status", ["Single","Married","Widowed"])
HomeOwnershipStatus = st.selectbox("Home Ownership", ["Own","Rent","Other"])
LoanPurpose = st.selectbox("Loan Purpose", ["Debt Consolidation","Education","Home","Other"])
BankruptcyHistory = st.selectbox("Bankruptcy History", ["Yes","No"])
PreviousLoanDefaults = st.selectbox("Previous Loan Defaults", ["Yes","No"])

# ---------------- FILL NUMERIC VALUES ----------------
numeric_cols = [
    "Age","AnnualIncome","CreditScore","Experience","LoanAmount","LoanDuration",
    "NumberOfDependents","MonthlyDebtPayments","CreditCardUtilizationRate",
    "NumberOfOpenCreditLines","NumberOfCreditInquiries","DebtToIncomeRatio",
    "PaymentHistory","LengthOfCreditHistory","SavingsAccountBalance",
    "CheckingAccountBalance","TotalAssets","TotalLiabilities","MonthlyIncome",
    "UtilityBillsPaymentHistory","JobTenure","NetWorth",
    "ApplicationYear","ApplicationMonth","ApplicationQuarter"
]

for col in numeric_cols:
    user_df[col] = eval(col)

# ---------------- BINARY ----------------
user_df["BankruptcyHistory"] = 1 if BankruptcyHistory == "Yes" else 0
user_df["PreviousLoanDefaults"] = 1 if PreviousLoanDefaults == "Yes" else 0

# ---------------- ONE HOT ENCODING ----------------
mapping = {
    "EmploymentStatus": {
        "Self-Employed": "EmploymentStatus_Self-Employed",
        "Unemployed": "EmploymentStatus_Unemployed"
    },
    "EducationLevel": {
        "Bachelor": "EducationLevel_Bachelor",
        "Master": "EducationLevel_Master",
        "Doctorate": "EducationLevel_Doctorate",
        "High School": "EducationLevel_High School"
    },
    "MaritalStatus": {
        "Married": "MaritalStatus_Married",
        "Single": "MaritalStatus_Single",
        "Widowed": "MaritalStatus_Widowed"
    },
    "HomeOwnershipStatus": {
        "Own": "HomeOwnershipStatus_Own",
        "Rent": "HomeOwnershipStatus_Rent",
        "Other": "HomeOwnershipStatus_Other"
    },
    "LoanPurpose": {
        "Debt Consolidation": "LoanPurpose_Debt Consolidation",
        "Education": "LoanPurpose_Education",
        "Home": "LoanPurpose_Home",
        "Other": "LoanPurpose_Other"
    }
}

for feature, options in mapping.items():
    selected_value = locals()[feature]
    encoded_column = options[selected_value]
    if encoded_column in user_df.columns:
        user_df[encoded_column] = 1

# ---------------- PREDICTION ----------------
if st.button("🚀 Predict Loan Approval"):

    prediction = model.predict(user_df)
    probability = model.predict_proba(user_df)

    if prediction[0] == 1:
        st.success(f"✅ Loan Approved")
    else:
        st.error(f"❌ Loan Rejected")

    st.info(f"Approval Probability: {round(probability[0][1]*100,2)}%")