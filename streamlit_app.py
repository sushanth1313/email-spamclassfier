import os
import pickle
import string

import nltk
import pandas as pd
import streamlit as st
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer
from sklearn.feature_extraction.text import CountVectorizer

st.set_page_config(
    page_title="Email Spam Classifier",
    page_icon="📧",
    layout="centered",
)

# Light theme styling matching the Soft Sky & Indigo palette
st.markdown(
    """
    <style>
    .stApp {
        background: radial-gradient(circle at top, #e0e7ff 0%, #f1f5f9 55%);
        color: #0f172a;
    }
    .stTextArea textarea {
        background-color: #f8fafc;
        color: #0f172a;
        border: 1px solid #cbd5e1;
        border-radius: 10px;
    }
    .stTextArea textarea:focus {
        border-color: #4f46e5;
        box-shadow: 0 0 0 2px rgba(79, 70, 229, 0.15);
    }
    div.stButton > button[kind="primary"] {
        background: linear-gradient(135deg, #4f46e5 0%, #4338ca 100%);
        color: #ffffff;
        border: none;
        border-radius: 10px;
        font-weight: 600;
    }
    .result-card {
        padding: 18px 20px;
        border-radius: 12px;
        margin-top: 12px;
        border: 1px solid;
    }
    .result-spam {
        background-color: #fff1f2;
        border-color: #fecdd3;
        color: #be123c;
    }
    .result-ham {
        background-color: #ecfdf5;
        border-color: #a7f3d0;
        color: #047857;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model.pkl")
DATA_PATH = os.path.join(BASE_DIR, "spam - Copy.csv")

ps = PorterStemmer()


@st.cache_resource
def ensure_nltk_and_load_pipeline():
    """Download missing NLTK resources, load model.pkl, and fit CountVectorizer."""
    for resource, path in [
        ("punkt", "tokenizers/punkt"),
        ("punkt_tab", "tokenizers/punkt_tab"),
        ("stopwords", "corpora/stopwords"),
    ]:
        try:
            nltk.data.find(path)
        except LookupError:
            nltk.download(resource, quiet=True)

    stop_words = set(stopwords.words("english"))

    def _transform(text: str) -> str:
        text = text.lower()
        tokens = nltk.word_tokenize(text)
        y = [i for i in tokens if i.isalnum()]
        y = [i for i in y if i not in stop_words and i not in string.punctuation]
        y = [ps.stem(i) for i in y]
        return " ".join(y)

    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)

    df = pd.read_csv(DATA_PATH, encoding="latin-1")
    df.drop(columns=df.columns[-3:], inplace=True)
    df.rename(columns={"v1": "target", "v2": "text"}, inplace=True)
    df = df.drop_duplicates(keep="first")

    vectorizer = CountVectorizer()
    vectorizer.fit(df["text"].apply(_transform))

    return model, vectorizer, _transform


model, vectorizer, transform_text = ensure_nltk_and_load_pipeline()

st.markdown("#### `ML POWERED • BERNOULLINB`")
st.title("Email Spam Classifier")
st.caption("Paste an email or message below to check whether it is **Spam** or **Not Spam (Ham)**.")

if "email_text" not in st.session_state:
    st.session_state.email_text = ""

col1, col2, col3 = st.columns([1, 1, 2])
with col1:
    if st.button("Spam Sample", use_container_width=True):
        st.session_state.email_text = (
            "URGENT! You have won a FREE $1,000 gift card! "
            "Click the link now to claim your prize before it expires: http://bit.ly/claim-now"
        )
with col2:
    if st.button("Ham Sample", use_container_width=True):
        st.session_state.email_text = (
            "Hi team, just a reminder that our project sync is scheduled for tomorrow "
            "at 10:30 AM. Let me know if you need the agenda beforehand."
        )
with col3:
    if st.button("Clear", use_container_width=True):
        st.session_state.email_text = ""

email_input = st.text_area(
    "Email / Message Content",
    key="email_text",
    height=170,
    placeholder="Paste the email subject and body here...",
)

if st.button("Classify Email", type="primary", use_container_width=True):
    cleaned_input = email_input.strip()
    if not cleaned_input:
        st.warning("Please enter an email or message to classify.")
    else:
        transformed = transform_text(cleaned_input)
        vector = vectorizer.transform([transformed])
        prediction = int(model.predict(vector)[0])
        probabilities = model.predict_proba(vector)[0]

        spam_prob = float(probabilities[1]) * 100
        ham_prob = float(probabilities[0]) * 100
        confidence = float(probabilities[prediction]) * 100

        if prediction == 1:
            st.markdown(
                f'<div class="result-card result-spam">'
                f"<strong>Spam</strong> &nbsp;•&nbsp; {confidence:.2f}% confidence"
                f"</div>",
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f'<div class="result-card result-ham">'
                f"<strong>Not Spam (Ham)</strong> &nbsp;•&nbsp; {confidence:.2f}% confidence"
                f"</div>",
                unsafe_allow_html=True,
            )

        st.write("")
        st.write(f"**Spam Probability:** {spam_prob:.2f}%")
        st.progress(min(max(spam_prob / 100.0, 0.0), 1.0))

        st.write(f"**Ham (Safe) Probability:** {ham_prob:.2f}%")
        st.progress(min(max(ham_prob / 100.0, 0.0), 1.0))

        with st.expander("Preprocessed Tokens"):
            st.code(transformed or "(no valid tokens after preprocessing)", language="text")
