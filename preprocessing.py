import re
import html
from sklearn.feature_extraction.text import TfidfVectorizer
import joblib
import os

URL_RE = re.compile(r'https?://\S+|www\.\S+')
EMAIL_RE = re.compile(r'\S+@\S+')
NON_ALPHA_RE = re.compile(r'[^a-zA-Z0-9\s]')
MULTI_WS = re.compile(r'\s+')

def clean_text(text: str) -> str:
    if not isinstance(text, str):
        text = str(text)
    # unescape HTML entities
    text = html.unescape(text)
    # lower
    text = text.lower()
    # remove urls and emails
    text = URL_RE.sub(' ', text)
    text = EMAIL_RE.sub(' ', text)
    # remove non alpha numeric
    text = NON_ALPHA_RE.sub(' ', text)
    # collapse whitespace
    text = MULTI_WS.sub(' ', text).strip()
    return text

def build_vectorizer(texts, max_features=20000, ngram_range=(1,2)):
    """Build and fit a TF-IDF vectorizer"""
    vect = TfidfVectorizer(max_features=max_features, ngram_range=ngram_range, preprocessor=clean_text)
    vect.fit(texts)
    return vect

def save_vectorizer(vect, path='Model/vectorizer.joblib'):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    joblib.dump(vect, path)

def load_vectorizer(path='Model/vectorizer.joblib'):
    if not os.path.exists(path):
        raise FileNotFoundError('Vectorizer not found. Run train.py to create it.')
    return joblib.load(path)
