"""Streamlit dashboard for early student grade prediction."""

import json
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from data_preprocessing import load_data, split_features_target
from predict import predict_student

st.set_page_config(page_title="Student Performance Prediction", page_icon="📚", layout="wide")
st.title("Student Mathematics Performance")
st.caption("An early prediction estimate of final Mathematics grade (G3), using student and school context.")

try:
    data = load_data(ROOT / "dataset" / "student-mat.csv")
    metrics = json.loads((ROOT / "outputs" / "metrics.json").read_text(encoding="utf-8"))
except (FileNotFoundError, ValueError) as error:
    st.error(f"Project data or trained model metrics are unavailable: {error}. Run `python main.py` first.")
    st.stop()

st.subheader("Dataset overview")
a, b, c, d = st.columns(4)
a.metric("Students", len(data)); b.metric("Columns", data.shape[1]); c.metric("Missing cells", int(data.isna().sum().sum())); d.metric("Duplicate rows", int(data.duplicated().sum()))
st.caption("Target: G3 (0–20). G1 and G2 are excluded to support an early prediction use case.")

st.subheader("Model performance")
st.write(f"Selected by lowest 5-fold training CV MAE: **{metrics['selected_model']}**")
cols = st.columns(4)
for col, label, key in zip(cols, ["MAE", "MSE", "RMSE", "R²"], ["test_mae", "test_mse", "test_rmse", "test_r2"]):
    col.metric(label, f"{metrics[key]:.3f}")
st.caption(f"Held-out test set: {metrics['test_rows']} students. These are the observed test results.")

st.subheader("Explore the data")
left, right = st.columns(2)
with left:
    st.image(str(ROOT / "outputs" / "grade_distribution.png"), caption="Final grade distribution", use_container_width=True)
    st.image(str(ROOT / "outputs" / "correlation_heatmap.png"), caption="Numeric feature correlations", use_container_width=True)
with right:
    st.image(str(ROOT / "outputs" / "model_comparison.png"), caption="Cross-validation model comparison", use_container_width=True)
    st.image(str(ROOT / "outputs" / "actual_vs_predicted.png"), caption="Held-out actual vs predicted grades", use_container_width=True)

st.subheader("Estimate a student's final grade")
X, _ = split_features_target(data)
numeric = X.select_dtypes(include="number").columns.tolist()
categorical = X.select_dtypes(exclude="number").columns.tolist()
with st.form("student_input"):
    values = {}
    field_columns = st.columns(3)
    for index, feature in enumerate(X.columns):
        with field_columns[index % 3]:
            if feature in numeric:
                minimum, maximum = float(data[feature].min()), float(data[feature].max())
                values[feature] = st.number_input(feature, min_value=minimum, max_value=maximum,
                    value=float(data[feature].median()), step=1.0 if data[feature].dtype.kind in "iu" else 0.1)
                if data[feature].dtype.kind in "iu":
                    values[feature] = int(values[feature])
            else:
                options = sorted(data[feature].dropna().astype(str).unique().tolist())
                values[feature] = st.selectbox(feature, options)
    submitted = st.form_submit_button("Predict final grade", type="primary")

if submitted:
    try:
        estimate = predict_student(values)
        grade = max(0.0, min(20.0, estimate))
        st.success(f"Predicted final grade: **{grade:.1f} / 20**")
        if grade < 10:
            interpretation = "Below the usual passing threshold of 10. Consider offering additional academic support."
        elif grade < 14:
            interpretation = "Around a passing to satisfactory result."
        elif grade < 17:
            interpretation = "A strong predicted result."
        else:
            interpretation = "A very strong predicted result."
        st.write(interpretation)
        st.caption("This is a statistical estimate, not a guarantee or a judgment about a student.")
    except (FileNotFoundError, ValueError) as error:
        st.error(str(error))
