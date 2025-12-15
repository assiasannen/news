import dateparser
import pandas as pd


def parse_date(date_str):
 
    if pd.isna(date_str) or str(date_str).strip() == "":
        return pd.NaT

    try:
        parsed = dateparser.parse(str(date_str))
        return parsed if parsed is not None else pd.NaT
    except Exception:
        return pd.NaT


def format_date(date):
  
    if pd.isna(date) or date is None:
        return ""

    try:
        return date.strftime("%d-%m-%Y")
    except Exception:
        return ""
