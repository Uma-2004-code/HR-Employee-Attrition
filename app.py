import streamlit as st
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder

st.title("💼 HR Attrition Prediction (Live Model)")

# ---------------- LOAD DATA ----------------
df = pd.read_csv(r"C:\Users\Chaithra P\Downloads\HR-Employee-Attrition.csv")

# ---------------- PREPROCESS ----------------
df['Attrition'] = df['Attrition'].map({'Yes':1, 'No':0})

le_gender = LabelEncoder()
le_overtime = LabelEncoder()

df['Gender'] = le_gender.fit_transform(df['Gender'])
df['OverTime'] = le_overtime.fit_transform(df['OverTime'])

X = df[['Age','MonthlyIncome','Gender','OverTime']]
y = df['Attrition']

# ---------------- TRAIN MODEL ----------------
model = RandomForestClassifier()
model.fit(X, y)

# ---------------- UI ----------------
age = st.number_input("Age", 18, 60, 30)
income = st.number_input("Monthly Income", 1000, 50000, 5000)
gender = st.selectbox("Gender", ["Male", "Female"])
overtime = st.selectbox("OverTime", ["Yes", "No"])

# Encode user input
gender_val = le_gender.transform([gender])[0]
overtime_val = le_overtime.transform([overtime])[0]

# ---------------- PREDICT ----------------
if st.button("Predict"):

    input_df = pd.DataFrame({
        'Age':[age],
        'MonthlyIncome':[income],
        'Gender':[gender_val],
        'OverTime':[overtime_val]
    })

    result = model.predict(input_df)[0]

    if result == 1:
        st.error("⚠️ Employee likely to leave")
    else:
        st.success("✅ Employee likely to stay")