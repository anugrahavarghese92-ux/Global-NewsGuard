

import streamlit as st
import joblib

# Load saved model and vectorizer
model = joblib.load("lr_model.pkl")
tfidf = joblib.load("tfidf_vectorizer.pkl")

# Page configuration
st.set_page_config(
    page_title="VeriVox",
    page_icon="📰",
    layout="centered"
)

# Professional VeriVox Theme
st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #0B1026, #17133B);
    color: white;
}
h1, h2, h3, p, label {
    color: white !important;
}
.stTextArea textarea {
    background-color: #20264A;
    color: white;
    border: 1px solid #8B5CF6;
    border-radius: 12px;
}
.stButton button {
    background-color: #7C3AED;
    color: white;
    border-radius: 10px;
    border: none;
    padding: 10px 25px;
}
.stButton button:hover {
    background-color: #6D28D9;
    color: white;
}
</style>
""", unsafe_allow_html=True)

# App Title
st.title("📰 VeriVox")
st.caption("AI-Powered Global News Detection & Verification System")

st.subheader("Give Truth a Voice.")

st.divider()

# News Article Input
news_text = st.text_area(
    "Enter News Article",
    placeholder="Paste your news article here..."
)

# Analyse Button
if st.button("Analyse News"):

    if news_text.strip():

        transformed_text = tfidf.transform([news_text])

        prediction = model.predict(transformed_text)[0]

        probabilities = model.predict_proba(transformed_text)[0]

        confidence = max(probabilities)

        if confidence < 0.75:
            st.warning("Uncertain News")

        elif prediction == "fake":
            st.error("Fake News")

        elif prediction == "real":
            st.success("Real News")

        else:
            st.warning("Uncertain News")

        st.write(f"Model confidence estimate: {confidence:.2%}")

        st.markdown(
            f"""
            <div style="background-color:#20264A; padding:18px;
                        border-radius:12px; border:1px solid #8B5CF6;">
                <h3 style="color:white;">Model Confidence Estimate</h3>
                <h1 style="color:#A78BFA;">{confidence:.2%}</h1>
            </div>
            """,
            unsafe_allow_html=True
        )

        st.caption(
            "This is a model estimate, not proof of whether the news is true."
        )

    else:
        st.warning("Please enter a news article.")
