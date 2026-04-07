# --------------------------------------------
# Suspicious Job Detection - Web App
# --------------------------------------------

import streamlit as st
import pickle
import re

# Load trained model
model = pickle.load(open("model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))


# --------------------------------------------
# ⚠️ Rule-Based Suspicious Detection
# --------------------------------------------

def is_suspicious(text):
    text = text.lower()

    suspicious_patterns = [
        # Scam signals
        "no interview", "guaranteed job", "instant joining",
        "earn money", "work from home without skills",

        # Urgency tricks
        "apply fast", "limited seats", "urgent hiring",
        "whatsapp", "telegram",

        # Money-related
        "registration fee", "processing fee",
        "training fee", "certificate fee", "pay to apply",

        # Internship scams
        "submit tasks", "task submission", "paid certificate",

        # Advanced scam patterns
        "certification required", "license key",
        "third party verification", "provisional offer",
        "before joining"
    ]

    for pattern in suspicious_patterns:
        if pattern in text:
            return True

    # Suspicious email domains
    if any(domain in text for domain in ["gmail.com", "yahoo.com", "outlook.com"]):
        return True

    return False


# --------------------------------------------
# 🧹 Text Cleaning (same as training)
# --------------------------------------------

def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-z0-9@.]', ' ', text)
    return text


# --------------------------------------------
# 🌐 Streamlit UI
# --------------------------------------------

st.set_page_config(page_title="Suspicious Job Detection", layout="centered")

st.title("Suspicious Job Detection System")
st.write("Analyze job descriptions and identify potentially suspicious opportunities using AI.")

user_input = st.text_area("Enter Job Description")

if st.button("Analyze Job"):

    if user_input.strip() == "":
        st.warning("⚠️ Please enter a job description")

    else:
        # Step 1: Rule-based check
        if is_suspicious(user_input):
            st.warning("⚠️ This job appears suspicious. Please verify before applying.")

        else:
            # Step 2: ML prediction
            cleaned = clean_text(user_input)
            vector = vectorizer.transform([cleaned])
            prediction = model.predict(vector)

            if prediction[0] == 1:
                st.warning("⚠️ This job may be suspicious based on AI analysis.")
            else:
                st.success("✅ This job appears genuine.")