
import os
import pandas as pd
from tqdm import tqdm


from text_cleaning import clean_text
from language_detection import detect_language, adjust_detected_language
from nlp_preprocessing import (
    preprocess_text,
    segment_text,
    pos_tagging,
    pos_distribution,
    named_entities,
    dependency_parsing,
    dependency_types
)

from date_processing import parse_date, format_date
from metadata import compute_metadata
from entity_normalization import normalize_entities
from io_utils import load_csv, save_csv


BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

INPUT_PATH = os.path.join(
    BASE_DIR,
    "data",
    "Animal Disease News - Feuille 1 (3).csv"
)

OUTPUT_PATH = os.path.join(
    BASE_DIR,
    "data",
    "clean.csv"
)

if not os.path.exists(INPUT_PATH):
    raise FileNotFoundError(f" Fichier introuvable : {INPUT_PATH}")

print(f" INPUT  : {INPUT_PATH}")
print(f" OUTPUT : {OUTPUT_PATH}")


print(" Chargement des données...")
df = load_csv(INPUT_PATH)

df.columns = df.columns.str.lower().str.strip()
print(f" {len(df)} lignes chargées")


REQUIRED_COLS = [
    "url", "titre", "contenu",
    "date_publication", "source",
    "maladie", "animal", "lieu"
]

for col in REQUIRED_COLS:
    if col not in df.columns:
        df[col] = ""


print("🧹 Nettoyage du texte...")
df["contenu"] = df["contenu"].astype(str).apply(clean_text)


print(" Détection de la langue...")
df["langue_detectee"] = df["contenu"].apply(detect_language)

df = adjust_detected_language(df)


print("Traitement des dates...")
df["date_publication"] = df["date_publication"].apply(parse_date)
df["date_formatee"] = df["date_publication"].apply(format_date)


print(" Calcul des métadonnées...")
meta = df["contenu"].apply(compute_metadata)
df["nb_mots"] = meta.apply(lambda x: x["nb_mots"])
df["nb_caracteres"] = meta.apply(lambda x: x["nb_caracteres"])


print("🧠 Prétraitement NLP...")
df["contenu_preprocess"] = [
    preprocess_text(text, lang)
    for text, lang in tqdm(
        zip(df["contenu"], df["langue_detectee"]),
        total=len(df)
    )
]

print("✂️ Segmentation...")
df["sentences_tokens"] = df.apply(
    lambda r: segment_text(r["contenu"], r["langue_detectee"]),
    axis=1
)

df["phrases"] = df["sentences_tokens"].apply(lambda x: x[0])
df["tokens"] = df["sentences_tokens"].apply(lambda x: x[1])


print("🏷️ POS tagging...")
df["pos_tags"] = df.apply(
    lambda r: pos_tagging(r["contenu"], r["langue_detectee"]),
    axis=1
)

df["pos_distribution"] = df.apply(
    lambda r: pos_distribution(r["contenu"], r["langue_detectee"]),
    axis=1
)


print("🔎 Named Entity Recognition...")
df["named_entities"] = df.apply(
    lambda r: named_entities(r["contenu"], r["langue_detectee"]),
    axis=1
)


print("🧠 Dependency parsing...")
df["dependencies"] = df.apply(
    lambda r: dependency_parsing(r["contenu"], r["langue_detectee"]),
    axis=1
)

df["dependency_types"] = df.apply(
    lambda r: dependency_types(r["contenu"], r["langue_detectee"]), axis=1
)


print(" Normalisation des entités...")
df = normalize_entities(df)


print(" Sauvegarde du dataset nettoyé...")
save_csv(df, OUTPUT_PATH)

print("\n PIPELINE TERMINÉ AVEC SUCCÈS")
print("\n PIPELINE TERMINÉ AVEC SUCCÈS")
print(f"Dataset final : {OUTPUT_PATH}")
print(f"Lignes finales : {len(df)}")