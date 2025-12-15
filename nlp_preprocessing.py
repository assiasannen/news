import re
import emoji
import contractions
from unidecode import unidecode
from collections import Counter
import stanza
from camel_tools.utils.dediac import dediac_ar
from camel_tools.utils.normalize import (
    normalize_alef_maksura_ar,
    normalize_teh_marbuta_ar,
    normalize_alef_ar
)
import nltk
nltk.download("stopwords")

from camel_tools.tokenizers.word import simple_word_tokenize
from nltk.stem.isri import ISRIStemmer
from nltk.corpus import stopwords


import spacy
from nltk.stem.snowball import SnowballStemmer
from nltk.stem import PorterStemmer

from langdetect import detect, DetectorFactory
DetectorFactory.seed = 0



def load_spacy_model(model_name):
    try:
        return spacy.load(model_name)
    except:
        return None


nlp_en = load_spacy_model("en_core_web_sm")
nlp_fr = load_spacy_model("fr_core_news_sm")


stemmer_ar = ISRIStemmer()
stemmer_fr = SnowballStemmer("french")
stemmer_en = PorterStemmer()


def remove_emoji(text):
    return emoji.replace_emoji(text, replace=" ")


def expand_contractions(text):
    return contractions.fix(text)


def normalize_arabic(text):
   
    text = dediac_ar(text)
    text = re.sub("[ـ]+", "", text)
    text = normalize_alef_ar(text)
    text = normalize_alef_maksura_ar(text)
    text = normalize_teh_marbuta_ar(text)
    return text


def tokenize_ar(text):
    try:
        return simple_word_tokenize(text)
    except:
        return text.split()


def lemmatize_text(text, lang):

    if lang == "en" and nlp_en:
        return " ".join(token.lemma_ for token in nlp_en(text))

    if lang == "fr" and nlp_fr:
        return " ".join(token.lemma_ for token in nlp_fr(text))

    if lang == "ar":
        text = normalize_arabic(text)
        tokens = tokenize_ar(text)
        return " ".join(tokens)

    return text


def stem_text(text, lang):
    words = text.split()

    if lang == "ar":
        return " ".join(stemmer_ar.stem(w) for w in words)

    if lang == "fr":
        return " ".join(stemmer_fr.stem(w) for w in words)

    if lang == "en":
        return " ".join(stemmer_en.stem(w) for w in words)

    return text


from nltk.corpus import stopwords
try:
    from spellchecker import SpellChecker
    HAS_SPELLCHECKER = True
except ImportError:
    HAS_SPELLCHECKER = False


# ============================================
# STOPWORDS
# ============================================
STOPWORDS = {
    "en": set(stopwords.words("english")),
    "fr": set(stopwords.words("french")),
    "ar": set(stopwords.words("arabic"))
}

def remove_stopwords(text, lang):
    if not isinstance(text, str):
        return text

    words = text.split()
    return " ".join(
        w for w in words
        if w not in STOPWORDS.get(lang, set())
    )


# ============================================
# SPELL CHECKER (EN / FR)
# ============================================
spell_en = SpellChecker(language="en")
spell_fr = SpellChecker(language="fr")

def correct_spelling(text, lang):
    if not HAS_SPELLCHECKER:
        return text

    if lang == "en":
        return " ".join(spell_en.correction(w) or w for w in text.split())
    if lang == "fr":
        return " ".join(spell_fr.correction(w) or w for w in text.split())

    return text



# ============================================
# PIPELINE NLP FINAL
# ============================================
def preprocess_text(text, lang):

    if not isinstance(text, str):
        return ""

    # 1️⃣ Emojis
    text = remove_emoji(text)

    # 2️⃣ Contractions (anglais)
    if lang == "en":
        text = expand_contractions(text)

    # 3️⃣ Lowercasing
    text = text.lower().strip()

    # 4️⃣ Normalisation arabe
    if lang == "ar":
        text = normalize_arabic(text)

    # 5️⃣ Lemmatization
    text = lemmatize_text(text, lang)

    # 6️⃣ Correction orthographique ✅ (OPTIONNEL MAIS PRO)
    text = correct_spelling(text, lang)

    # 7️⃣ Suppression des stopwords
    text = remove_stopwords(text, lang)

    # 8️⃣ Stemming
    text = stem_text(text, lang)

    # 9️⃣ Nettoyage espaces
    text = re.sub(r"\s+", " ", text).strip()

    return text

def segment_text(text, lang):

    if not isinstance(text, str):
        return [], []

    if lang == "en" and nlp_en:
        doc = nlp_en(text)
        return (
            [sent.text for sent in doc.sents],
            [tok.text for tok in doc if not tok.is_punct]
        )

    if lang == "fr" and nlp_fr:
        doc = nlp_fr(text)
        return (
            [sent.text for sent in doc.sents],
            [tok.text for tok in doc if not tok.is_punct]
        )

    if lang == "ar":
        tokens = tokenize_ar(text)
        return [text], tokens

    return [], text.split()



def pos_tagging(text, lang):

    if not isinstance(text, str):
        return []

    if lang == "en" and nlp_en:
        return [(tok.text, tok.pos_) for tok in nlp_en(text)]

    if lang == "fr" and nlp_fr:
        return [(tok.text, tok.pos_) for tok in nlp_fr(text)]

    return []


def pos_distribution(text, lang):
    tags = pos_tagging(text, lang)
    return dict(Counter(tag for _, tag in tags))



# Initialisation du pipeline NLP arabe avec NER
try:
    nlp_ar = stanza.Pipeline(
        "ar",
        processors="tokenize,ner",
        tokenize_no_ssplit=True
    )
except Exception:
    nlp_ar = None


def named_entities_arabic(text):
  
    if not isinstance(text, str) or text.strip() == "":
        return []

    if nlp_ar is None:
        return []

    doc = nlp_ar(text)

    return [(ent.text, ent.type) for ent in doc.ents]

def named_entities(text, lang):

    if not isinstance(text, str):
        return []

   
    if lang == "en" and nlp_en:
        return [(ent.text, ent.label_) for ent in nlp_en(text).ents]

   
    if lang == "fr" and nlp_fr:
        return [(ent.text, ent.label_) for ent in nlp_fr(text).ents]

   
    if lang == "ar":
        return named_entities_arabic(text)

    return []



def dependency_parsing(text, lang):

    if not isinstance(text, str) or text.strip() == "":
        return []

    
    if lang == "ar":
        doc = nlp_ar(text)
        results = []

        for sent in doc.sentences:
            for word in sent.words:
                results.append((
                    word.text,        # mot
                    word.deprel,      # relation syntaxique
                    sent.words[word.head - 1].text if word.head > 0 else "ROOT"
                ))

        return results

    
    if lang == "en" and nlp_en:
        return [(tok.text, tok.dep_, tok.head.text) for tok in nlp_en(text)]

  
    if lang == "fr" and nlp_fr:
        return [(tok.text, tok.dep_, tok.head.text) for tok in nlp_fr(text)]

    return []

def detect_language(text):
    if not isinstance(text, str) or text.strip() == "":
        return "unknown"
    try:
        return detect(text)
    except:
        return "unknown"


def detect_arabic(text):
    """Returns True if Arabic characters are present."""
    return bool(re.search(r'[\u0600-\u06FF]', str(text)))



def adjust_detected_language(df, content_col="contenu", lang_col="langue_detectee"):
   
    if df is None:
        raise ValueError("df must be a pandas DataFrame, got None")

    df[lang_col] = df.apply(
        lambda row: "ar"
        if row[lang_col] == "cy" and detect_arabic(row[content_col])
        else row[lang_col],
        axis=1
    )

    return df
# =================================================
# Dependency types (helper)
# =================================================
def dependency_types(text, lang):
    """
    Retourne la liste des types de dépendances syntaxiques
    présentes dans le texte.
    """
    deps = dependency_parsing(text, lang)
    return list(set(dep for _, dep, _ in deps))
