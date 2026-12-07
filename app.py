"""Churn risk web app.  Run from the project folder:  streamlit run app.py"""
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).parent

st.title("Customer Churn Risk")
name = st.selectbox("Dataset", ["bank", "telco"])

saved = joblib.load(ROOT / "models" / f"{name}_model.joblib")
data = pd.read_csv(ROOT / "datasets" / "processed" / f"{name}_cleaned.csv").drop(columns="Churn")

st.write("Enter customer details:")
values = {}
for col in data.columns:
    if data[col].dtype.kind in "if":
        if set(data[col].unique()) <= {0, 1}:
            values[col] = st.selectbox(col, [0, 1])
        else:
            values[col] = st.number_input(col, value=float(data[col].median()), min_value=0.0)
    else:
        values[col] = st.selectbox(col, sorted(data[col].unique()))

if st.button("Predict"):
    # same one-hot columns as in training
    row = pd.concat([data, pd.DataFrame([values])], ignore_index=True)
    encoded = pd.get_dummies(row, dtype=int).reindex(columns=saved["columns"], fill_value=0)
    score = saved["model"].predict_proba(encoded.tail(1))[0, 1]
    st.metric("Churn risk score", f"{score:.0%}")
    st.write("High risk" if score >= 0.5 else "Low risk")
