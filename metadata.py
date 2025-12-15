
import re


def count_words(text: str) -> int:
    if text is None:
        return 0

    text = str(text).strip()
    if text == "":
        return 0

    # Keep Arabic + Latin characters
    text = re.sub(r"[^\w\s\u0600-\u06FF]", " ", text)

    words = text.split()
    return len(words)


def count_characters(text: str) -> int:
    if text is None:
        return 0

    text = str(text).strip()
    return len(text)


def compute_metadata(text: str) -> dict:
    """
    Compute basic textual metadata for one document.
    Returns:
        {
            "nb_mots": int,
            "nb_caracteres": int
        }
    """
    return {
        "nb_mots": count_words(text),
        "nb_caracteres": count_characters(text)
    }
