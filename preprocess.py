"""Same encoding as the Week 3 notebook (cell 6), but with fixed category lists
so that a single row from the app gets exactly the same 42 columns."""
import pandas as pd

# All possible values of each text column in student-mat.csv (sorted, like pandas does).
CATEGORIES = {
    "school": ["GP", "MS"], "sex": ["F", "M"], "address": ["R", "U"],
    "famsize": ["GT3", "LE3"], "Pstatus": ["A", "T"],
    "schoolsup": ["no", "yes"], "famsup": ["no", "yes"], "paid": ["no", "yes"],
    "activities": ["no", "yes"], "nursery": ["no", "yes"], "higher": ["no", "yes"],
    "internet": ["no", "yes"], "romantic": ["no", "yes"],
    "Mjob": ["at_home", "health", "other", "services", "teacher"],
    "Fjob": ["at_home", "health", "other", "services", "teacher"],
    "reason": ["course", "home", "other", "reputation"],
    "guardian": ["father", "mother", "other"],
}


def encode(df):
    """Binary columns -> 0/1 codes, nominal columns -> one-hot (drop_first), add avg_grade."""
    df = df.copy()
    for col, cats in CATEGORIES.items():
        df[col] = pd.Categorical(df[col], categories=cats)
    for col, cats in CATEGORIES.items():
        if len(cats) == 2:
            df[col] = df[col].cat.codes
    df = pd.get_dummies(df, drop_first=True, dtype=int)
    df["avg_grade"] = (df["G1"] + df["G2"]) / 2
    return df
