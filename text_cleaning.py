import re
from unidecode import unidecode

def clean_text(text):
   
    if not isinstance(text, str):
        return ""

    text = unidecode(text)

    text = text.lower()

    
    text = re.sub(r"http\S+|www\.\S+", " ", text)

    text = re.sub(r"[@]\S+", " ", text)

    text = re.sub(r"[^A-Za-z0-9\u0600-\u06FF\s]", " ", text)

    text = re.sub(r"\s+", " ", text).strip()

    return text
