# ============================================================
# FEATURE ENGINEERING — NLP
# ============================================================

import numpy as np
import pandas as pd

from sklearn.feature_extraction.text import (
    CountVectorizer,
    TfidfVectorizer
)

# ------------------------------------------------------------
# BAG OF WORDS
# ------------------------------------------------------------
def compute_bow(texts, max_features=1000, stop_words="english"):
    """
    Bag of Words representation
    """
    vectorizer = CountVectorizer(
        max_features=max_features,
        stop_words=stop_words
    )
    X = vectorizer.fit_transform(texts)
    return X, vectorizer


# ------------------------------------------------------------
# TERM FREQUENCY (TF)
# ------------------------------------------------------------
def compute_tf(texts, max_features=1000, stop_words="english"):
    """
    Term Frequency (TF only, no IDF)
    """
    vectorizer = TfidfVectorizer(
        max_features=max_features,
        stop_words=stop_words,
        use_idf=False,
        norm=None
    )
    X = vectorizer.fit_transform(texts)
    return X, vectorizer


# ------------------------------------------------------------
# TF-IDF
# ------------------------------------------------------------
def compute_tfidf(texts, max_features=3000, stop_words="english"):
    """
    TF-IDF representation
    """
    vectorizer = TfidfVectorizer(
        max_features=max_features,
        stop_words=stop_words
    )
    X = vectorizer.fit_transform(texts)
    return X, vectorizer


# ------------------------------------------------------------
# N-GRAMS (UNI / BI / TRI)
# ------------------------------------------------------------
def compute_ngrams(
    texts,
    ngram_range=(1, 2),
    max_features=30,
    stop_words="english"
):
    """
    Compute N-grams using TF-IDF
    """
    vectorizer = TfidfVectorizer(
        ngram_range=ngram_range,
        max_features=max_features,
        stop_words=stop_words
    )
    X = vectorizer.fit_transform(texts)
    scores = np.asarray(X.mean(axis=0)).ravel()

    df = pd.DataFrame({
        "ngram": vectorizer.get_feature_names_out(),
        "score": scores
    }).sort_values("score", ascending=False)

    return df



