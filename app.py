import streamlit as st
import joblib
import os
import numpy as np

# -----------------------------
# Page Config (ONLY ONCE)
# -----------------------------
st.set_page_config(
    page_title="AI Email Spam Detector",
    page_icon="📧",
    layout="centered"
)

# -----------------------------
# Custom Styling
# -----------------------------
st.markdown("""
<style>
.stApp {
    background-color: #0E1117;
    color: white;
}
.result-box {
    padding: 20px;
    border-radius: 10px;
    margin-top: 15px;
    font-size: 18px;
}
.safe {
    background-color: #1f4e2f;
}
.spam {
    background-color: #5a1f1f;
}
.phishing {
    background-color: #5a3f1f;
}
</style>
""", unsafe_allow_html=True)

st.title("📧 AI Email Spam Detection System")
st.caption("Detect Spam, Phishing & Safe Emails using Machine Learning")

# -----------------------------
# Load Model
# -----------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

model = joblib.load(os.path.join(BASE_DIR, "email_model.pkl"))
vectorizer = joblib.load(os.path.join(BASE_DIR, "vectorizer.pkl"))

labels = {
    0: "Safe",
    1: "Spam",
    2: "Phishing"
}

# -----------------------------
# Input Section
# -----------------------------
st.subheader("✍️ Enter Email Details")

subject = st.text_input("Subject")
body = st.text_area("Email Body", height=200)

# -----------------------------
# Predict
# -----------------------------
if st.button("🔍 Analyze Email"):

    if subject.strip() == "" and body.strip() == "":
        st.warning("⚠ Please enter email content!")
    else:
        text = subject + " " + body
        text_vector = vectorizer.transform([text])

        prediction = model.predict(text_vector)[0]
        probabilities = model.predict_proba(text_vector)[0]

        safe_prob = probabilities[0] * 100
        spam_prob = probabilities[1] * 100
        phish_prob = probabilities[2] * 100

        confidence = round(np.max(probabilities) * 100, 2)

        # -----------------------------
        # Result Display (FIXED)
        # -----------------------------
        if prediction == 0:
            st.markdown(f"""
            <div class="result-box safe">
                ✅ <b>This Email is SAFE</b><br>
                Confidence: {confidence:.2f}%
            </div>
            """, unsafe_allow_html=True)

        elif prediction == 1:
            st.markdown(f"""
            <div class="result-box spam">
                ⚠ <b>This Email is SPAM</b><br>
                Confidence: {confidence:.2f}%
            </div>
            """, unsafe_allow_html=True)

        else:
            st.markdown(f"""
            <div class="result-box phishing">
                🚨 <b>This Email is PHISHING</b><br>
                Confidence: {confidence:.2f}%
            </div>
            """, unsafe_allow_html=True)

        # -----------------------------
        # Probability Breakdown
        # -----------------------------
        st.subheader("📊 Probability Breakdown")

        st.progress(int(safe_prob))
        st.write(f"Safe: {safe_prob:.2f}%")

        st.progress(int(spam_prob))
        st.write(f"Spam: {spam_prob:.2f}%")

        st.progress(int(phish_prob))
        st.write(f"Phishing: {phish_prob:.2f}%")

        # -----------------------------
        # Risk Level
        # -----------------------------
        if confidence > 80:
            risk = "🔴 High Risk"
        elif confidence > 50:
            risk = "🟡 Medium Risk"
        else:
            risk = "🟢 Low Risk"

        st.subheader("🚦 Risk Level")
        st.write(risk)
