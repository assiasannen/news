
import os
import re
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
from wordcloud import WordCloud, STOPWORDS
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import LatentDirichletAllocation
from feature_engineering import (
    compute_tfidf,
    compute_ngrams,
    
)

from models import (
    cluster_texts,
    compute_similarity_matrix,
    most_similar_documents
)



from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split

# ============================================================
# CONFIG STREAMLIT
# ============================================================
st.set_page_config(page_title="Dashboard News & Maladies Animales", layout="wide")

st.markdown("""
<style>
#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
.badge {
    padding:8px 18px;
    background:#0f9d58;
    color:white;
    border-radius:20px;
    font-weight:bold;
}
</style>
""", unsafe_allow_html=True)

# ============================================================
# LOAD DATA
# ============================================================
CSV_PATH = "/Users/assiasannen/newsdetect/data/clean.csv"
if not os.path.exists(CSV_PATH):
    st.error("❌ Fichier clean.csv introuvable")
    st.stop()

df = pd.read_csv(CSV_PATH, low_memory=False)
df.columns = df.columns.str.lower().str.strip()

REQUIRED_COLS = [
    "contenu","langue_detectee","maladie","animal",
    "lieu","date_publication","url","source"
]
for c in REQUIRED_COLS:
    if c not in df.columns:
        df[c] = ""

# ============================================================
# BASIC CLEANING
# ============================================================
df["contenu"] = df["contenu"].astype(str)
df["date_publication"] = pd.to_datetime(df["date_publication"], errors="coerce", dayfirst=True)
df["nb_mots"] = df["contenu"].apply(lambda x: len(x.split()))
df["nb_caracteres"] = df["contenu"].apply(len)
TOTAL = len(df)

# ============================================================
#  NORMALISATION DES LANGUES 
# ============================================================
def normalize_language(lang):
    if not isinstance(lang, str):
        return "Inconnu"
    lang = lang.lower().strip()
    MAP = {
        "en": "Anglais",
        "fr": "Français",
        "ar": "Arabe",
        "cy": "Arabe",   
        "de": "Allemand",
        "es": "Espagnol"
    }
    return MAP.get(lang, lang.upper())

df["langue_clean"] = df["langue_detectee"].apply(normalize_language)

# ============================================================
# NORMALISATION DES MALADIES — VERSION FINALE PRO
# ============================================================

import re
from unidecode import unidecode

def normalize_disease(val):
    """
    Normalise une chaîne 'maladie' vers des noms médicaux canoniques.
    Retourne une liste (0, 1 ou plusieurs maladies).
    """

    # --------------------------------------------------------
    # 0️⃣ Sécurité
    # --------------------------------------------------------
    if not isinstance(val, str) or val.strip() == "":
        return []

    # --------------------------------------------------------
    # 1️⃣ NORMALISATION FORTE (clé du succès)
    # --------------------------------------------------------
    val = val.lower()
    val = unidecode(val)                 # supprime accents
    val = re.sub(r"\(.*?\)", "", val)    # supprime parenthèses
    val = re.sub(r"[^a-z\s;/,]", " ", val)
    val = re.sub(r"\s+", " ", val).strip()

    if val == "":
        return []

    parts = re.split(r"[;,/]", val)

    # --------------------------------------------------------
    # 2️⃣ DICTIONNAIRE CANONIQUE UNIQUE
    # --------------------------------------------------------
    MAP = {
        # West Nile
        "west nile virus": "West Nile Virus",
        "west nile": "West Nile Virus",
        "wnv": "West Nile Virus",
        "virus du nil": "West Nile Virus",

        # Fièvre catarrhale (bluetongue)
        "bluetongue": "Fièvre catarrhale",
        "langue bleue": "Fièvre catarrhale",
        "fievre catarrhale": "Fièvre catarrhale",

        # Rage
        "rabies": "Rage",
        "rage": "Rage",

        # Fièvre aphteuse
        "foot and mouth": "Fièvre aphteuse",
        "fmd": "Fièvre aphteuse",
        "fievre aphteuse": "Fièvre aphteuse",

        # Autres maladies valides
        "avian influenza": "Grippe aviaire",
        "bird flu": "Grippe aviaire",
        "brucellosis": "Brucellose",
        "brucellose": "Brucellose",
    }

    # --------------------------------------------------------
    # 3️⃣ EXCLUSIONS STRICTES (bruit à éliminer)
    # --------------------------------------------------------
    EXCLUDE = {
        "parasite", "parasites",
        "non detectee", "non detecte",
        "nd", "unknown", "autre",
        "non determine", "non determinee"
    }

    results = set()

    # --------------------------------------------------------
    # 4️⃣ MATCH STRICT (PAS DE FALLBACK)
    # --------------------------------------------------------
    for p in parts:
        p = p.strip()
        if p == "" or p in EXCLUDE:
            continue

        for key, canon in MAP.items():
            if key == p or key in p:
                results.add(canon)
                break

    # ❌ aucun fallback volontairement
    return sorted(results)

all_raw = (
    df["maladie"]
    .dropna()
    .str.lower()
    .value_counts()
)



# Application de la normalisation
df["maladie_list"] = df["maladie"].apply(normalize_disease)

# Explosion + nettoyage final
df_mal = (
    df
    .explode("maladie_list")
    .dropna(subset=["maladie_list"])
    .drop_duplicates(subset=["url", "maladie_list"])
)


# ============================================================
# LOCATION CLEAN
# ============================================================
def clean_location(x):
    if not isinstance(x, str) or x.strip()=="":
        return None
    MAP = {
        "france":"France","tunisie":"Tunisia","maroc":"Morocco",
        "usa":"United States","united states":"United States",
        "chine":"China","espagne":"Spain","allemagne":"Germany"
    }
    return MAP.get(x.lower().strip(), x.strip().capitalize())

df["lieu_clean"] = df["lieu"].apply(clean_location)
df_mal["lieu_clean"] = df_mal["lieu"].apply(clean_location)

df_view = df.copy()
df_mal_view = df_mal.copy()

# ============================================================
# HEADER
# ============================================================
st.markdown("<h1 style='text-align:center'>📊 Dashboard — Maladies Animales</h1>", unsafe_allow_html=True)
st.markdown(f"<div style='text-align:center'><span class='badge'>🔥 {TOTAL}/50 articles chargés</span></div>", unsafe_allow_html=True)
st.markdown("---")

# ============================================================
# KPI
# ============================================================
c1,c2,c3,c4 = st.columns(4)
c1.metric("Articles analysés", TOTAL)
c2.metric("Articles visibles", TOTAL)
c3.metric("Mots / article", int(df_view["nb_mots"].mean()))
c4.metric("Caractères / article", int(df_view["nb_caracteres"].mean()))
# ============================================================
# 📑 TABS — STRUCTURE PROFESSIONNELLE
# ============================================================
tabs = st.tabs([
    "📊 Overview",
    "⏱️ Temporel",
    "🗺️ Géographie",
    "🦠 Maladies & Animaux",
    "📈 Graphiques avancés",
    "🧠 Topics (LDA)",
    "🧬 N-grams",
    "🤖 ML & Clustering",
    "🔗 URLs",
    "📁 Données"
])

# ============================================================
# 📊 OVERVIEW GLOBAL
# ============================================================
with tabs[0]:

    st.subheader("📌 Vue d’ensemble du dataset")

    # =========================
    # KPI GLOBAUX
    # =========================
    k1, k2, k3, k4 = st.columns(4)

    k1.metric("📰 Articles", len(df_view))
    k2.metric("📝 Mots (moyenne)", int(df_view["nb_mots"].mean()))
    k3.metric("📏 Caractères (moyenne)", int(df_view["nb_caracteres"].mean()))
    k4.metric("🌍 Pays distincts", df_view["lieu_clean"].nunique())

    st.markdown("---")

    # =========================
    # LANGUES
    # =========================
    st.subheader("🌍 Répartition des articles par langue")

    lang = (
        df_view["langue_clean"]
        .value_counts()
        .reset_index()
    )
    lang.columns = ["Langue", "Articles"]

    c1, c2 = st.columns(2)

    c1.plotly_chart(
        px.bar(
            lang,
            x="Langue",
            y="Articles",
            text="Articles",
            title="Articles par langue"
        ),
        use_container_width=True
    )

    c2.plotly_chart(
        px.pie(
            lang,
            names="Langue",
            values="Articles",
            hole=0.45,
            title="Part relative des langues"
        ),
        use_container_width=True
    )

    st.markdown("---")

    # =========================
    # SOURCES
    # =========================
    st.subheader("📰 Sources des publications")

    src = (
        df_view["source"]
        .replace("", np.nan)
        .dropna()
        .value_counts()
        .reset_index()
    )
    src.columns = ["Source", "Articles"]

    st.plotly_chart(
        px.bar(
            src,
            x="Articles",
            y="Source",
            orientation="h",
            text="Articles",
            title="Répartition des articles par source"
        ),
        use_container_width=True
    )

    st.markdown("---")

    # =========================
    # TAILLE DES ARTICLES
    # =========================
    st.subheader("📏 Taille des articles")

    c3, c4 = st.columns(2)

    c3.plotly_chart(
        px.box(
            df_view,
            y="nb_mots",
            title="Distribution du nombre de mots par article"
        ),
        use_container_width=True
    )

    c4.plotly_chart(
        px.histogram(
            df_view,
            x="nb_mots",
            nbins=30,
            title="Histogramme de la longueur des articles"
        ),
        use_container_width=True
    )

    st.markdown("---")

    # =========================
    # TOP MALADIES (RAPIDE)
    # =========================
    st.subheader("🦠 Maladies les plus citées")

    top_mal = (
        df_mal_view["maladie_list"]
        .value_counts()
        .head(10)
          .astype(str)
    .str.lower()                 # tout en minuscule
    .str.strip()                 # supprime espaces début/fin
    .str.replace(r"\s+", " ", regex=True)
        .reset_index()
        
    )
    top_mal.columns = ["Maladie", "Articles"]

    st.plotly_chart(
        px.bar(
            top_mal,
            x="Maladie",
            y="Articles",
            text="Articles",
            title="Top 10 des maladies"
        ),
        use_container_width=True
    )

    st.markdown("### 📋 Résumé numérique")
    st.dataframe(
        top_mal,
        use_container_width=True
    )



# ============================================================
# ⏱️ ANALYSE TEMPORELLE — VERSION PRO
# ============================================================
with tabs[1]:
    st.header("⏱️ Analyse temporelle des articles")

    # --------------------------------------------------------
    # 1️⃣ PRÉPARATION DES DONNÉES
    # --------------------------------------------------------
    dft = df_view.dropna(subset=["date_publication"]).copy()

    if dft.empty:
        st.info("Aucune date de publication exploitable.")
    else:
        dft["month"] = dft["date_publication"].dt.to_period("M").astype(str)

        ts = (
            dft.groupby("month")
            .size()
            .reset_index(name="Nombre d'articles")
            .sort_values("month")
        )

        # ----------------------------------------------------
        # 2️⃣ ÉVOLUTION MENSUELLE (AREA CHART)
        # ----------------------------------------------------
        st.subheader("📈 Évolution mensuelle du nombre d’articles")

        fig_area = px.area(
            ts,
            x="month",
            y="Nombre d'articles",
            markers=True,
            title="Volume d’articles par mois"
        )

        fig_area.update_layout(
            xaxis_title="Mois",
            yaxis_title="Nombre d’articles",
            hovermode="x unified"
        )

        st.plotly_chart(fig_area, use_container_width=True)

        st.markdown("---")

        # ----------------------------------------------------
        # 3️⃣ COURBE CUMULATIVE
        # ----------------------------------------------------
        ts["Cumul"] = ts["Nombre d'articles"].cumsum()

        st.subheader("📊 Cumul des articles dans le temps")

        fig_cum = px.line(
            ts,
            x="month",
            y="Cumul",
            markers=True,
            title="Cumul des articles publiés"
        )

        fig_cum.update_layout(
            xaxis_title="Mois",
            yaxis_title="Articles cumulés"
        )

        st.plotly_chart(fig_cum, use_container_width=True)

        st.markdown("---")

        # ----------------------------------------------------
        # 4️⃣ STATISTIQUES TEMPORELLES
        # ----------------------------------------------------
        st.subheader("📋 Statistiques temporelles")

        col1, col2, col3 = st.columns(3)

        col1.metric("Mois le plus actif", ts.loc[ts["Nombre d'articles"].idxmax(), "month"])
        col2.metric("Max articles / mois", int(ts["Nombre d'articles"].max()))
        col3.metric("Moyenne / mois", round(ts["Nombre d'articles"].mean(), 2))

        st.markdown("---")

        # ----------------------------------------------------
        # 5️⃣ TABLEAU SYNTHÈSE
        # ----------------------------------------------------
        st.subheader("🗂️ Détails mensuels")

        st.dataframe(
            ts.rename(columns={
                "month": "Mois",
                "Nombre d'articles": "Articles publiés"
            })
        )


# ============================================================
# GEO
# ============================================================
with tabs[2]:
    geo=df_mal_view["lieu_clean"].dropna().value_counts().reset_index()
    geo.columns=["lieu_clean","count"]
    st.plotly_chart(px.choropleth(
        geo,locations="lieu_clean",locationmode="country names",
        color="count",color_continuous_scale="Viridis"),
        use_container_width=True)

# ============================================================
# 🦠 MALADIES & ANIMAUX — ANALYSES AVANCÉES
# ============================================================
with tabs[3]:
    st.header("🦠 Analyse des maladies et des animaux")

    # ========================================================
    # 1️⃣ TOP MALADIES (BAR + PIE)
    # ========================================================
    mal = df_mal_view["maladie_list"].value_counts().reset_index()
    mal.columns = ["Maladie", "Nombre d'articles"]

    c1, c2 = st.columns(2)

    c1.plotly_chart(
        px.bar(
            mal,
            x="Maladie",
            y="Nombre d'articles",
            title="Top maladies animales"
        ),
        use_container_width=True
    )

    c2.plotly_chart(
        px.pie(
            mal,
            names="Maladie",
            values="Nombre d'articles",
            hole=0.5,
            title="Répartition des maladies"
        ),
        use_container_width=True
    )

    st.markdown("---")
  # ========================================================
    # 🔍 MALADIES BRUTES (AVANT NORMALISATION)
    # ========================================================
    with st.expander("🔍 Voir les maladies brutes avant normalisation"):
        all_raw = (
            df["maladie"]
            .dropna()
            .str.lower()
            .value_counts()
            .reset_index()
        )
        all_raw.columns = ["Maladie brute", "Occurrences"]

        st.write("Maladies telles qu’extraites des articles (avant nettoyage)")
        st.dataframe(all_raw, use_container_width=True)

    st.markdown("---")

    # ========================================================
    # 1️⃣ TOP MALADIES (APRÈS NORMALISATION)
    # ========================================================
    mal = df_mal_view["maladie_list"].value_counts().reset_index()
    mal.columns = ["Maladie", "Nombre d'articles"]
    # ========================================================
    # 2️⃣ RELATION MALADIE → ANIMAL (SUNBURST)
    # ========================================================
    st.subheader("🐾 Relation Maladie → Animal")

    rel = (
        df_mal_view
        .dropna(subset=["animal"])
        .groupby(["maladie_list", "animal"])
        .size()
        .reset_index(name="count")
    )

    if not rel.empty:
        st.plotly_chart(
            px.sunburst(
                rel,
                path=["maladie_list", "animal"],
                values="count",
                title="Relations Maladie → Animal"
            ),
            use_container_width=True
        )

    st.markdown("---")

    

    # ========================================================
    # 4️⃣ ÉVOLUTION TEMPORELLE DES MALADIES
    # ========================================================
    st.subheader("📆 Évolution temporelle des maladies")

    df_time = (
        df_mal_view
        .dropna(subset=["date_publication"])
        .copy()
    )
    df_time["month"] = df_time["date_publication"].dt.to_period("M").astype(str)

    ts_mal = (
        df_time
        .groupby(["month", "maladie_list"])
        .size()
        .reset_index(name="count")
    )

    st.plotly_chart(
        px.line(
            ts_mal,
            x="month",
            y="count",
            color="maladie_list",
            markers=True,
            title="Évolution mensuelle des maladies"
        ),
        use_container_width=True
    )

    st.markdown("---")

    # ========================================================
    # 5️⃣ TABLEAU SYNTHÈSE MALADIES
    # ========================================================
    st.subheader("📋 Tableau de synthèse des maladies")

    summary = (
        df_mal_view
        .groupby("maladie_list")
        .agg(
            Articles=("url", "nunique"),
            Pays=("lieu_clean", "nunique"),
            Animaux=("animal", "nunique")
        )
        .reset_index()
        .sort_values("Articles", ascending=False)
    )

    st.dataframe(summary)





# ============================================================
# 📈 GRAPHES AVANCÉS — ANALYSES NLP & STATISTIQUES
# ============================================================
with tabs[4]:
    st.header("📈 Analyses avancées des contenus")

    # ========================================================
    # 1️⃣ WORDCLOUD GLOBAL
    # ========================================================
    st.subheader("☁️ Nuage de mots global")

    text_all = " ".join(df_view["contenu"].astype(str))
    wc = WordCloud(
        width=1200,
        height=450,
        stopwords=STOPWORDS,
        background_color="white"
    ).generate(text_all)

    st.image(wc.to_array(), caption="Nuage de mots — ensemble des articles")

    st.markdown("---")

    # ========================================================
    # 2️⃣ DISTRIBUTION DE LA LONGUEUR DES ARTICLES
    # ========================================================
    st.subheader("📦 Longueur des articles")

    c1, c2 = st.columns(2)

    c1.plotly_chart(
        px.box(
            df_view,
            y="nb_mots",
            title="Distribution du nombre de mots"
        ),
        use_container_width=True
    )

    c2.plotly_chart(
        px.histogram(
            df_view,
            x="nb_mots",
            nbins=30,
            title="Histogramme — nombre de mots"
        ),
        use_container_width=True
    )

    st.markdown("---")

    # ========================================================
    # 3️⃣ TOP MOTS TF-IDF (MOTS INFORMATIFS)
    # ========================================================
    st.subheader("🧠 Mots les plus informatifs (TF-IDF)")

    vec = TfidfVectorizer(
        max_features=20,
        stop_words="english"
    )
    X = vec.fit_transform(df_view["contenu"])

    tfidf_df = pd.DataFrame({
        "Mot": vec.get_feature_names_out(),
        "Score": np.asarray(X.mean(axis=0)).ravel()
    }).sort_values("Score", ascending=False)

    st.plotly_chart(
        px.bar(
            tfidf_df,
            x="Mot",
            y="Score",
            title="Top mots TF-IDF"
        ),
        use_container_width=True
    )

    st.markdown("---")

    # ========================================================
    # 4️⃣ SOURCES DES ARTICLES
    # ========================================================
    st.subheader("📰 Répartition des sources")

    src = (
        df_view["source"]
        .replace("", np.nan)
        .dropna()
        .value_counts()
        .reset_index()
    )
    src.columns = ["Source", "Nombre d’articles"]

    st.plotly_chart(
        px.bar(
            src,
            x="Nombre d’articles",
            y="Source",
            orientation="h",
            title="Articles par source"
        ),
        use_container_width=True
    )

    st.markdown("---")

    # ========================================================
    # 5️⃣ RELATION SOURCE → MALADIE (TREEMAP)
    # ========================================================
    st.subheader("🧩 Relation Source → Maladie")

    tree = (
        df_mal_view
        .dropna(subset=["source", "maladie_list"])
        .groupby(["source", "maladie_list"])
        .size()
        .reset_index(name="count")
    )

    if not tree.empty:
        st.plotly_chart(
            px.treemap(
                tree,
                path=["source", "maladie_list"],
                values="count",
                title="Treemap — Source → Maladie"
            ),
            use_container_width=True
        )

    st.markdown("---")

    

# 
# ============================================================
# 🧠 TOPIC MODELING (LDA) — VERSION PRO
# ============================================================
with tabs[5]:
    st.header("🧠 Topic Modeling (LDA)")

    # --------------------------------------------------------
    # PARAMÈTRES UTILISATEUR
    # --------------------------------------------------------
    col1, col2, col3 = st.columns(3)

    with col1:
        n_topics = st.slider(
            "Nombre de topics",
            min_value=2,
            max_value=10,
            value=5
        )

    with col2:
        n_words = st.slider(
            "Nombre de mots par topic",
            min_value=5,
            max_value=20,
            value=10
        )

    with col3:
        scope = st.selectbox(
            "Portée de l’analyse",
            ["Globale", "Par maladie"]
        )

    # --------------------------------------------------------
    # SÉLECTION DU TEXTE
    # --------------------------------------------------------
    if scope == "Par maladie":
        disease_selected = st.selectbox(
            "Maladie",
            sorted(df_mal_view["maladie_list"].unique())
        )

        urls = df_mal_view[
            df_mal_view["maladie_list"] == disease_selected
        ]["url"].unique()

        texts = df_view[df_view["url"].isin(urls)]["contenu"]

        if len(texts) < 3:
            st.warning("Pas assez d’articles pour cette maladie.")
            st.stop()
    else:
        texts = df_view["contenu"]

    # --------------------------------------------------------
    # VECTORISATION TF-IDF
    # --------------------------------------------------------
    vec = TfidfVectorizer(
        max_features=4000,
        stop_words="english"
    )
    X = vec.fit_transform(texts)

    # --------------------------------------------------------
    # MODÈLE LDA
    # --------------------------------------------------------
    lda = LatentDirichletAllocation(
        n_components=n_topics,
        random_state=42,
        learning_method="batch"
    )
    lda.fit(X)

    feature_names = vec.get_feature_names_out()

    # --------------------------------------------------------
    # AFFICHAGE DES TOPICS
    # --------------------------------------------------------
    for i, topic in enumerate(lda.components_):
        st.subheader(f"🧩 Topic {i+1}")

        topic_df = pd.DataFrame({
            "Mot": [feature_names[j] for j in topic.argsort()[-n_words:]],
            "Poids": topic[topic.argsort()[-n_words:]]
        }).sort_values("Poids", ascending=False)

        # Bar chart
        st.plotly_chart(
            px.bar(
                topic_df,
                x="Poids",
                y="Mot",
                orientation="h",
                title=f"Mots clés — Topic {i+1}"
            ),
            use_container_width=True
        )

        # Tableau
        st.dataframe(topic_df, use_container_width=True)

    # --------------------------------------------------------
    # EXPORT
    # --------------------------------------------------------
    export_df = []
    for i, topic in enumerate(lda.components_):
        for j in topic.argsort()[-n_words:]:
            export_df.append({
                "Topic": i + 1,
                "Mot": feature_names[j],
                "Poids": topic[j]
            })

    export_df = pd.DataFrame(export_df)

    st.download_button(
        "📥 Télécharger les topics (CSV)",
        export_df.to_csv(index=False).encode("utf-8"),
        "topics_lda.csv",
        "text/csv"
    )


# ============================================================
# 🧬 N-GRAMS — VERSION AVANCÉE
# ============================================================
with tabs[6]:
    st.header("🧬 Analyse N-grams (Unigrams & Bigrams)")

    # --------------------------------------------------------
    # PARAMÈTRES UTILISATEUR
    # --------------------------------------------------------
    col1, col2, col3 = st.columns(3)

    with col1:
        ngram_type = st.selectbox(
            "Type de N-gram",
            ["Unigrams (1 mot)", "Bigrams (2 mots)"]
        )

    with col2:
        scope = st.selectbox(
            "Analyse",
            ["Globale", "Par langue", "Par maladie"]
        )

    with col3:
        top_k = st.slider(
            "Top N-grams",
            min_value=5,
            max_value=30,
            value=15
        )

    ngram_range = (1, 1) if "Unigrams" in ngram_type else (2, 2)

    # --------------------------------------------------------
    # FONCTION N-GRAMS
    # --------------------------------------------------------
    def compute_ngrams(texts, top_k=15):
        vec = TfidfVectorizer(
            ngram_range=ngram_range,
            max_features=top_k,
            stop_words="english"
        )
        X = vec.fit_transform(texts)
        scores = np.asarray(X.mean(axis=0)).ravel()
        return pd.DataFrame({
            "N-gram": vec.get_feature_names_out(),
            "Score": scores
        }).sort_values("Score", ascending=False)

    # --------------------------------------------------------
    # 🔹 CAS 1 — ANALYSE GLOBALE
    # --------------------------------------------------------
    if scope == "Globale":
        st.subheader("🌍 N-grams globaux")

        ng_df = compute_ngrams(df_view["contenu"], top_k)

        st.plotly_chart(
            px.bar(
                ng_df,
                x="Score",
                y="N-gram",
                orientation="h",
                title="Top N-grams globaux (TF-IDF)"
            ),
            use_container_width=True
        )

       
    # --------------------------------------------------------
    # 🔹 CAS 2 — PAR LANGUE
    # --------------------------------------------------------
    elif scope == "Par langue":
        st.subheader("🌐 N-grams par langue")

        lang_selected = st.selectbox(
            "Langue",
            sorted(df_view["langue_clean"].unique())
        )

        sub = df_view[df_view["langue_clean"] == lang_selected]

        if len(sub) < 2:
            st.warning("Pas assez de textes pour cette langue.")
        else:
            ng_df = compute_ngrams(sub["contenu"], top_k)

            st.plotly_chart(
                px.bar(
                    ng_df,
                    x="Score",
                    y="N-gram",
                    orientation="h",
                    title=f"N-grams ({lang_selected})"
                ),
                use_container_width=True
            )

         

    # --------------------------------------------------------
    # 🔹 CAS 3 — PAR MALADIE
    # --------------------------------------------------------
    elif scope == "Par maladie":
        st.subheader("🦠 N-grams par maladie")

        disease_selected = st.selectbox(
            "Maladie",
            sorted(df_mal_view["maladie_list"].unique())
        )

        sub_urls = df_mal_view[
            df_mal_view["maladie_list"] == disease_selected
        ]["url"].unique()

        sub = df_view[df_view["url"].isin(sub_urls)]

        if len(sub) < 2:
            st.warning("Pas assez de textes pour cette maladie.")
        else:
            ng_df = compute_ngrams(sub["contenu"], top_k)

            st.plotly_chart(
                px.bar(
                    ng_df,
                    x="Score",
                    y="N-gram",
                    orientation="h",
                    title=f"N-grams — {disease_selected}"
                ),
                use_container_width=True
            )

           

with tabs[7]:

    st.header("🤖 Machine Learning — Clustering, Classification & Similarité")

    # ========================================================
    # 1️⃣ VECTORISATION TF-IDF
    # ========================================================
    st.subheader("🔎 Vectorisation TF-IDF")

    X, vectorizer = compute_tfidf(df_view["contenu"])
    st.success(f"TF-IDF calculé — {X.shape[0]} documents, {X.shape[1]} features")

    st.markdown("---")

    # ========================================================
    # 2️⃣ CLUSTERING NON SUPERVISÉ (KMEANS)
    # ========================================================
    st.subheader("🧩 Clustering des articles (KMeans)")

    k = st.slider("Nombre de clusters", 2, 10, 5)

    labels, model_kmeans = cluster_texts(X, n_clusters=k)
    df_view["cluster"] = labels

    st.plotly_chart(
        px.scatter(
            df_view,
            x="nb_mots",
            y="nb_caracteres",
            color="cluster",
            title="Clustering des articles (KMeans)",
            hover_data=["url"]
        ),
        use_container_width=True
    )

    st.markdown(
        """
        **Interprétation :**
        - Chaque point représente un article  
        - Les clusters regroupent des articles lexicalement similaires  
        - Méthode non supervisée (aucune étiquette utilisée)
        """
    )

    st.markdown("---")

    # ========================================================
    # 3️⃣ CLASSIFICATION SUPERVISÉE — NAIVE BAYES
    # ========================================================
    st.subheader("🧪 Classification supervisée — Naive Bayes")

    from sklearn.model_selection import train_test_split
    from sklearn.metrics import classification_report
    from sklearn.naive_bayes import MultinomialNB

    # Données supervisées
    df_sup = df_mal_view.dropna(subset=["contenu", "maladie_list"]).copy()

    # 🔒 Suppression des classes rares (< 2 articles)
    class_counts = df_sup["maladie_list"].value_counts()
    valid_classes = class_counts[class_counts >= 2].index
    df_sup = df_sup[df_sup["maladie_list"].isin(valid_classes)]

    if df_sup["maladie_list"].nunique() < 2:
        st.warning(
            "❌ Pas assez de classes avec au moins 2 articles pour entraîner un classifieur."
        )
    else:
        X_text = df_sup["contenu"]
        y = df_sup["maladie_list"]

        # Vectorisation
        X_vec, vec_sup = compute_tfidf(X_text)

        # Split stratifié
        X_train, X_test, y_train, y_test = train_test_split(
            X_vec,
            y,
            test_size=0.2,
            random_state=42,
            stratify=y
        )

        # Entraînement
        model_nb = MultinomialNB()
        model_nb.fit(X_train, y_train)

        # Prédiction
        y_pred = model_nb.predict(X_test)

        st.markdown("### 📊 Rapport de classification")
        st.text(classification_report(y_test, y_pred))

        st.markdown(
            """
            **Remarques :**
            - Classification multi-classes
            - Modèle probabiliste rapide et interprétable
            - TF-IDF + Naive Bayes = baseline NLP classique
            """
        )

    st.markdown("---")

    # ========================================================
    # 4️⃣ SIMILARITÉ COSINUS ENTRE ARTICLES
    # ========================================================
    st.subheader("📎 Similarité entre articles (cosinus)")

    sim_matrix = compute_similarity_matrix(X)

    idx = st.selectbox(
        "Choisir un article de référence",
        df_view.index,
        format_func=lambda i: df_view.loc[i, "url"]
    )

    similar_ids = most_similar_documents(sim_matrix, idx, top_k=5)

    st.markdown("### 📰 Articles les plus similaires :")
    for i in similar_ids:
        st.write(f"• {df_view.loc[i, 'url']}")

    st.markdown(
        """
        **Principe :**
        - Similarité cosinus sur vecteurs TF-IDF
        - Valeur proche de 1 → textes très proches
        - Utilisé en recommandation et détection de doublons
        """
    )


# ============================================================
# URLS
# ============================================================
with tabs[8]:
    for i,u in enumerate(df_view["url"],1):
        st.write(f"{i}. {u}")


# ============================================================
# DATA
# ============================================================
with tabs[9]:
    st.dataframe(df_view)
    st.download_button("Télécharger CSV",
        df_view.to_csv(index=False).encode("utf-8"),
        "news_export.csv","text/csv")
    


st.success("✅ Dashboard FINAL PRO — langues corrigées, maladies sans doublons, N-grams intégrés.")
