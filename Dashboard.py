# Streamlit dashboard for Spam Email Classification
import streamlit as st
import joblib
import os
from preprocessing import clean_text, load_vectorizer

MODEL_PATH = os.path.join("Model", "best_model.joblib")
VECT_PATH = os.path.join("Model", "vectorizer.joblib")

st.set_page_config(page_title="Spam Email Classifier", layout="centered")
st.title("Spam Email Classifier")

st.markdown("""
Paste an email (plain text) below and press **Predict**.
""")

text = st.text_area("Email text", height=250)

if st.button("Predict"):
    if not text.strip():
        st.warning("Please paste some email text to predict.")
    else:
        if not os.path.exists(MODEL_PATH) or not os.path.exists(VECT_PATH):
            st.error("Model or vectorizer not found in the Model/ folder. Please run train.py first.")
        else:
            model = joblib.load(MODEL_PATH)
            vectorizer = joblib.load(VECT_PATH)
            cleaned = clean_text(text)
            X = vectorizer.transform([cleaned])
            pred = model.predict(X)[0]
            proba = None
            if hasattr(model, "predict_proba"):
                proba = model.predict_proba(X).max()
            st.write("**Prediction:**", "🔴 Spam" if pred==1 else "✅ Ham (not spam)")
            if proba is not None:
                st.write(f"**Confidence:** {proba:.2%}")
