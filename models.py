# ============================================================
# MODELS — NLP & MACHINE LEARNING
# ============================================================

import numpy as np
import pandas as pd

from sklearn.cluster import KMeans
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import classification_report
from sklearn.decomposition import LatentDirichletAllocation


# ------------------------------------------------------------
# CLUSTERING
# ------------------------------------------------------------
def cluster_texts(X, n_clusters=5, random_state=42):
    """
    KMeans clustering on text vectors
    """
    model = KMeans(
        n_clusters=n_clusters,
        random_state=random_state
    )
    labels = model.fit_predict(X)
    return labels, model


# ------------------------------------------------------------
# COSINE SIMILARITY
# ------------------------------------------------------------
def compute_similarity_matrix(X):
    """
    Cosine similarity matrix
    """
    return cosine_similarity(X)


def most_similar_documents(sim_matrix, index, top_k=5):
    """
    Get indices of most similar documents
    """
    return (
        sim_matrix[index]
        .argsort()[::-1][1: top_k + 1]
    )


# ------------------------------------------------------------
# TEXT CLASSIFICATION (NAIVE BAYES)
# ------------------------------------------------------------
def train_naive_bayes(X_train, y_train):
    """
    Train Naive Bayes classifier
    """
    clf = MultinomialNB()
    clf.fit(X_train, y_train)
    return clf

# ------------------------------------------------------------
# TOPIC MODELING (LDA)
# ------------------------------------------------------------
def train_lda(X, n_topics=5, random_state=42):
    """
    Train LDA topic model
    """
    lda = LatentDirichletAllocation(
        n_components=n_topics,
        random_state=random_state,
        learning_method="batch"
    )
    lda.fit(X)
    return lda


def extract_topics(lda_model, feature_names, n_words=10):
    """
    Extract top words per topic
    """
    topics = []

    for i, topic in enumerate(lda_model.components_):
        words = [
            feature_names[j]
            for j in topic.argsort()[-n_words:]
        ]
        topics.append({
            "topic": i + 1,
            "words": words
        })

    return topics
