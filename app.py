"""Streamlit app skeleton. Loads saved artifacts; never retrains.

Planned sections:
 1. Input form with validation
 2. Prediction (minutes)
 3. LIME plot + diagnostics (weighted R^2, black-box vs surrogate prediction)
 4. SHAP plot + diagnostics (baseline, reconstructed output, abs error, scale)
 5. Agreement (top-3, directional)
 6. Plain-language interpretation and limitations
"""
import streamlit as st

st.title("Delivery Time Prediction with Explanations")
st.info("App under construction.")
