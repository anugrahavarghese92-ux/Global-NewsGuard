# VeriVox – AI-Powered Global News Detection System

### Give Truth a Voice.

VeriVox is an AI-powered news classification application that uses Natural Language Processing (NLP) and Machine Learning to analyse news articles and predict whether they are likely to be **Fake News**, **Real News**, or **Uncertain News**.

The system uses TF-IDF text vectorization and a Calibrated Support Vector Machine (SVM) model to generate predictions and confidence estimates.

## Key Features

- Fake and Real News classification
- Confidence-based prediction
- Uncertain News output for low-confidence predictions
- Interactive Streamlit dashboard
- News analytics and distribution visualization
- Machine Learning model performance comparison
- Live news article input and analysis

## Dataset

The project uses Fake and Real news datasets from Mendeley Data.

- Total articles: **9,030**
- Fake News articles: **4,810**
- Real News articles: **4,220**
- English-translated news text was used for model development.

## Technologies Used

- Python
- Pandas
- Scikit-learn
- Natural Language Processing (NLP)
- TF-IDF Vectorization
- Logistic Regression
- Naive Bayes
- Support Vector Machine (SVM)
- Calibrated SVM
- Streamlit
- Plotly
- Joblib

## Machine Learning Model Performance

The following results are from the Version 2 model comparison:

| Model | Accuracy | Precision | Recall | F1 Score |
|---|---:|---:|---:|---:|
| Logistic Regression | 96.35% | 97.76% | 95.32% | 96.53% |
| Naive Bayes | 95.52% | 94.36% | 97.40% | 95.86% |
| SVM | 98.23% | 99.05% | 97.61% | 98.32% |

The final application uses a separately calibrated SVM model.

**Calibrated SVM evaluation:**
- Accuracy: 98.23%
- Precision: 98.64%
- Recall: 98.02%
- F1 Score: 98.33%

## Project Workflow

1. Dataset collection
2. Data cleaning and preprocessing
3. Text vectorization using TF-IDF
4. Training multiple Machine Learning models
5. Model evaluation and comparison
6. Calibration of the final SVM model
7. Saving the trained model and vectorizer
8. Streamlit dashboard development
9. News classification and confidence estimation

## Installation and Setup

Clone the repository:

```bash
git clone https://github.com/anugrahavarghese92-ux/Global-NewsGuard.git
```

Navigate to the project folder:

```bash
cd Global-NewsGuard
```

Install the required packages:

```bash
pip install -r requirements.txt
```

Run the Streamlit application:

```bash
streamlit run app.py
```

## Model Files

The application requires these saved files:

- `verivox_calibrated_svm_v2.pkl`
- `tfidf_vectorizer_v2.pkl`

Keep these files in the project folder alongside `app.py`.

## Disclaimer

VeriVox is an AI-based news classification tool. Its predictions are based on patterns learned from training data. Model confidence is an estimate and does not prove whether an article is factually true.

The system does not independently verify news facts or guarantee authenticity. Always cross-check important information with reliable news sources.

## Author

**Anugraha**

Data Science Project

**VeriVox – Give Truth a Voice.**