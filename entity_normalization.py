
from unidecode import unidecode


def normalize_animals(animal):
  
    if not isinstance(animal, str):
        return ""

    animal = unidecode(animal.lower().strip())

    mapping = {
        "chien": ["chiot", "dog", "canin", "dogs", "chiens", "canine"],
        "chat": ["kitten", "feline", "cat", "cats", "chaton", "chats"],
        "vache": ["cow", "cattle", "bovine", "vaches", "bovins"],
        "mouton": [
            "sheep", "ovins", "goat", "sheeps", "moutons",
            "chevre", "chevres", "chèvre", "chèvres"
        ],
        "cheval": ["horse", "equide", "equidé", "horses", "chevaux"],
        "porc": ["pig", "swine", "pork", "pigs", "porcs"],
        "volaille": [
            "chicken", "poultry", "hen", "hens",
            "poulet", "poulets", "coq"
        ]
    }

    for canon, aliases in mapping.items():
        if animal == canon or animal in aliases:
            return canon

    return animal


def normalize_entities(df):
   
    if df is None:
        raise ValueError("df must be a pandas DataFrame")

    if "animal" in df.columns:
        df["animal"] = df["animal"].apply(normalize_animals)

    return df
