
import streamlit as st
import joblib
import plotly.express as px
import pandas as pd

# Page configuration
st.set_page_config(
    page_title="VeriVox",
    page_icon="📰",
    layout="wide"
)

# Load Version 2 calibrated SVM model and TF-IDF vectorizer
model = joblib.load("verivox_calibrated_svm_v2.pkl")
tfidf = joblib.load("tfidf_vectorizer_v2.pkl")

# Project information
TOTAL_ARTICLES = 9030
FAKE_ARTICLES = 4810
REAL_ARTICLES = 4220

# Version 2 model comparison results
results = pd.DataFrame({
    "Model": ["Logistic Regression", "Naive Bayes", "SVM"],
    "Accuracy": [96.3455, 95.5150, 98.2281],
    "Precision": [97.7612, 94.3605, 99.0506],
    "Recall": [95.3222, 97.4012, 97.6091],
    "F1 Score": [96.5263, 95.8568, 98.3246]
})

# Styling
st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #0B1026, #17133B);
    color: white;
}
h1, h2, h3, p, label {
    color: white !important;
}
[data-testid="stMetric"] {
    background: #20264A;
    padding: 18px;
    border-radius: 12px;
    border: 1px solid #8B5CF6;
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
    width: 100%;
}
</style>
""", unsafe_allow_html=True)

# Header
st.title("📰 VeriVox")
st.subheader("Give Truth a Voice.")
st.caption("AI-Powered Global News Detection System")
st.divider()

# KPI cards
st.header("News Dataset Overview")

c1, c2, c3 = st.columns(3)
c1.metric("Total Articles", f"{TOTAL_ARTICLES:,}")
c2.metric("Fake Articles", f"{FAKE_ARTICLES:,}")
c3.metric("Real Articles", f"{REAL_ARTICLES:,}")

# Dataset distribution chart
st.subheader("Dataset Distribution")

distribution = pd.DataFrame({
    "Category": ["Fake News", "Real News"],
    "Articles": [FAKE_ARTICLES, REAL_ARTICLES]
})

fig1 = px.pie(
    distribution,
    names="Category",
    values="Articles",
    hole=0.55,
    title="Fake vs Real News"
)
fig1.update_layout(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font_color="white"
)
st.plotly_chart(fig1, use_container_width=True)

# Model comparison
st.header("Machine Learning Model Performance")

st.dataframe(
    results.style.format({
        "Accuracy": "{:.2f}%",
        "Precision": "{:.2f}%",
        "Recall": "{:.2f}%",
        "F1 Score": "{:.2f}%"
    }),
    use_container_width=True,
    hide_index=True
)

fig2 = px.bar(
    results,
    x="Model",
    y=["Accuracy", "Precision", "Recall", "F1 Score"],
    barmode="group",
    title="Model Performance Comparison"
)
fig2.update_layout(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font_color="white",
    yaxis_title="Performance (%)"
)
st.plotly_chart(fig2, use_container_width=True)

# About section
st.header("About VeriVox")
st.write(
    "VeriVox is an NLP and Machine Learning based news classification "
    "system. It uses TF-IDF text features and a calibrated Support "
    "Vector Machine model to classify submitted news articles."
)

# Live news detection
st.header("Live News Detection")

news_text = st.text_area(
    "Enter News Article",
    placeholder="Paste your news article here...",
    height=200
)

if st.button("Analyse News"):

    if news_text.strip():

        transformed_text = tfidf.transform([news_text])
        prediction = model.predict(transformed_text)[0]
        probabilities = model.predict_proba(transformed_text)[0]
        confidence = float(max(probabilities))

        label = str(prediction).strip().lower()

        if confidence < 0.75:
            st.warning("⚠️ Uncertain News")
        elif label in ["fake", "fake news", "0"]:
            st.error("❌ Fake News")
        elif label in ["real", "real news", "1"]:
            st.success("✅ Real News")
        else:
            st.warning("Uncertain News - Please review the model label.")

        st.metric("Model Confidence Estimate", f"{confidence:.2%}")

        st.caption(
            "Confidence is a model estimate, not proof that an article is true."
        )

    else:
        st.warning("Please enter a news article.")

# Disclaimer
st.divider()
st.subheader("Disclaimer")
st.write(
    "VeriVox predicts news categories based on patterns learned from "
    "its training data. It does not independently verify facts or "
    "guarantee that an article is true or false."
)

st.markdown(
    "<center>VeriVox | Give Truth a Voice<br>"
    "Developed by Anugraha</center>",
    unsafe_allow_html=True
)
