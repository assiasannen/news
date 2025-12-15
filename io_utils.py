# io_utils.py
# ============================================================
# Input / Output utilities
# ============================================================

import os
import pandas as pd


def load_csv(path, **kwargs):
    """
    Chargement CSV sécurisé
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"Fichier introuvable : {path}")

    try:
        return pd.read_csv(path, low_memory=False, **kwargs)
    except Exception as e:
        raise RuntimeError(f"Erreur lecture CSV : {e}")


def save_csv(df, path, index=False, encoding="utf-8"):
    """
    Sauvegarde CSV sécurisée
    """
    try:
        df.to_csv(path, index=index, encoding=encoding)
    except Exception as e:
        raise RuntimeError(f"Erreur sauvegarde CSV : {e}")
