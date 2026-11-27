"""Chargement des tables S1, S2, S3 et de calculation_mcdm.xlsx.

Les fichiers Excel de l'article ont 3 lignes de titre et une colonne vide
à gauche : on les saute ici une fois pour toutes.
"""
import pandas as pd
from src.config import RAW


def load_s1() -> pd.DataFrame:
    """Les 52 posts de l'étape 1 -> colonnes : post_id, text."""
    df = pd.read_excel(RAW / "table_S1_posts_52.xlsx", header=None, skiprows=3)
    df = df.iloc[:, 1:3].dropna(how="all")
    df.columns = ["post_id", "text"]
    df["post_id"] = df["post_id"].astype(int)
    df["text"] = df["text"].astype(str).str.strip()
    return df.reset_index(drop=True)


def load_s2() -> pd.DataFrame:
    """Les 227 types de contenu sensible -> colonnes : type_id, type."""
    df = pd.read_excel(RAW / "table_S2_types_227.xlsx", header=None, skiprows=3)
    df = df.iloc[:, 1:3].dropna(how="all")
    df.columns = ["type_id", "type"]
    df["type_id"] = df["type_id"].astype(int)
    df["type"] = df["type"].astype(str).str.strip()
    return df.reset_index(drop=True)


def load_table1() -> pd.DataFrame:
    """Les 9 catégories de l'article (Table 1) -> category_id, name, description."""
    return pd.read_csv(RAW / "table1_categories_9.csv")
