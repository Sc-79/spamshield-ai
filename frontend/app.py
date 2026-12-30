import streamlit as st
import requests

API_URL = "http://127.0.0.1:8000/predict"

st.set_page_config(page_title="SpamShield AI", page_icon="🛡️", layout="centered")
st.title("🛡️ SpamShield AI")
st.caption("End-to-End NLP Spam Detector powered by TF-IDF + Multinomial Naive Bayes")

message = st.text_area(
    "Enter an SMS or Email message to analyze:",
    height=120,
    placeholder="e.g., Congratulations! You won a free cash prize. Click now!"
)

if st.button("Analyze Message", type="primary"):
    if not message.strip():
        st.warning("Please enter a message first.")
    else:
        try:
            res = requests.post(API_URL, json={"text": message}, timeout=5)
            res.raise_for_status()
            data = res.json()

            if data["is_spam"]:
                st.error(f"🚨 Prediction: **{data['label']}**")
            else:
                st.success(f"✅ Prediction: **{data['label']}**")

            st.metric("Spam Probability", f"{data['spam_probability']}%")
            st.progress(min(max(data["spam_probability"] / 100, 0.0), 1.0))

            with st.expander("See how the machine saw your text (Preprocessing)"):
                st.code(data["cleaned_text"], language="text")
        except Exception as e:
            st.error(f"Could not connect to FastAPI backend: {e}")