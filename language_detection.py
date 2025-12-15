from langdetect import detect, DetectorFactory
DetectorFactory.seed = 0

import re


def detect_language(text):
   
    if not isinstance(text, str) or text.strip() == "":
        return "unknown"
    try:
        return detect(text)
    except:
        return "unknown"


def detect_arabic(text):
   
    if not isinstance(text, str):
        return False
    return bool(re.search(r'[\u0600-\u06FF]', text))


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
