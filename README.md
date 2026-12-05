# VeriVox – AI-Powered Global News Detection System

### Give Truth a Voice.

VeriVox is a Machine Learning-based application that analyses news articles and predicts whether they are likely to be Fake News or Real News. It also identifies uncertain predictions when the model's confidence is below the selected threshold.

## Key Features
- AI-powered Fake and Real News classification
- Text preprocessing using TF-IDF
- Logistic Regression-based prediction
- Confidence-based classification
- Uncertain News output for low-confidence predictions
- Interactive Streamlit application

## Dataset
The project uses Fake and Real news datasets containing 9,108 records across 18 languages, with English-translated text used for model development.

## Technologies Used
- Python
- Pandas
- Scikit-learn
- TF-IDF Vectorization
- Logistic Regression
- Naive Bayes
- Linear SVM
- Streamlit
- Joblib

## Project Workflow
1. Dataset collection
2. Data cleaning and preprocessing
3. Text vectorization using TF-IDF
4. Machine Learning model training
5. Model evaluation
6. Saving the trained model
7. Streamlit application development
8. News prediction

## Installation

Clone the repository:

```bash
git clone https://github.com/anugrahavarghese92-ux/Global-NewsGuard.git
```

Install the required packages:

```bash
pip install -r requirements.txt
```

Run the application:

```bash
streamlit run app.py
```

## Disclaimer

VeriVox provides machine-learning-based predictions. Its output is an estimate and does not guarantee the factual accuracy of a news article or replace professional fact-checking.

## Author
Anugraha
