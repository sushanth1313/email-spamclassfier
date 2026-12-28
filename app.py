import os
import pickle
import string

import nltk
import pandas as pd
from flask import Flask, jsonify, render_template, request
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer
from sklearn.feature_extraction.text import CountVectorizer

# Ensure required NLTK data is available
for resource, path in [
    ("punkt", "tokenizers/punkt"),
    ("punkt_tab", "tokenizers/punkt_tab"),
    ("stopwords", "corpora/stopwords"),
]:
    try:
        nltk.data.find(path)
    except LookupError:
        nltk.download(resource, quiet=True)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model.pkl")
DATA_PATH = os.path.join(BASE_DIR, "spam - Copy.csv")

ps = PorterStemmer()
stop_words = set(stopwords.words("english"))


def transform_text(text: str) -> str:
    """Apply the exact text preprocessing pipeline from the ML notebook."""
    text = text.lower()
    tokens = nltk.word_tokenize(text)

    y = [i for i in tokens if i.isalnum()]
    y = [i for i in y if i not in stop_words and i not in string.punctuation]
    y = [ps.stem(i) for i in y]

    return " ".join(y)


def load_pipeline():
    """Load the pre-trained model.pkl and build the matching CountVectorizer."""
    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)

    df = pd.read_csv(DATA_PATH, encoding="latin-1")
    df.drop(columns=df.columns[-3:], inplace=True)
    df.rename(columns={"v1": "target", "v2": "text"}, inplace=True)
    df = df.drop_duplicates(keep="first")

    vectorizer = CountVectorizer()
    vectorizer.fit(df["text"].apply(transform_text))

    return model, vectorizer


model, vectorizer = load_pipeline()

app = Flask(__name__)


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json(silent=True) or {}
    email_text = (data.get("text") or "").strip()

    if not email_text:
        return jsonify({"error": "Please enter an email or message to classify."}), 400

    transformed = transform_text(email_text)
    vector = vectorizer.transform([transformed])
    prediction = int(model.predict(vector)[0])
    probabilities = model.predict_proba(vector)[0]

    label = "Spam" if prediction == 1 else "Not Spam (Ham)"
    confidence = float(probabilities[prediction]) * 100

    return jsonify(
        {
            "prediction": prediction,
            "label": label,
            "is_spam": prediction == 1,
            "confidence": round(confidence, 2),
            "spam_probability": round(float(probabilities[1]) * 100, 2),
            "ham_probability": round(float(probabilities[0]) * 100, 2),
            "transformed_text": transformed,
        }
    )


if __name__ == "__main__":
    app.run(debug=False, host="127.0.0.1", port=5000)
