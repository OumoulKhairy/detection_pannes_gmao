"""Chargement des données brutes, avec le bon type pour chaque colonne."""
from pathlib import Path

import pandas as pd

from settings.params import (FICHIER_OT, COLONNES_IDENTIFIANTS, COLONNES_QUALITATIVES,
                             COLONNES_QUANTITATIVES, COLONNES_DATES)
from src.utils.logger import logger


def vers_texte(s):
    """Colonne -> texte (dtype "string"). Un nombre entier stocké en décimal (ex. 1234.0) devient "1234",
    les espaces en trop sont retirés, une case vide reste manquante (<NA>)."""
    if pd.api.types.is_float_dtype(s) and s.dropna().mod(1).eq(0).all():
        s = s.astype("Int64")
    s = s.astype("string").str.strip()
    return s.mask(s == "")


def typer_colonnes(df):
    """Applique les types de settings/params.py :
    identifiants et qualitatives -> texte ("string"), quantitatives -> décimal (float64),
    dates -> date (datetime64). Les colonnes non listées ne sont pas modifiées."""
    df = df.copy()
    for col in COLONNES_IDENTIFIANTS + COLONNES_QUALITATIVES:
        if col in df.columns:
            df[col] = vers_texte(df[col])
    for col in COLONNES_QUANTITATIVES:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").astype("float64")
    for col in COLONNES_DATES:
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], errors="coerce", format="ISO8601")
    return df


def load_data(chemin=FICHIER_OT):
    """Lit l'export GMAO (un OT par ligne) et donne à chaque colonne son type.
    Le fichier n'est jamais modifié ; les notebooks travaillent sur une copie (df = df_brut.copy())."""
    chemin = Path(chemin)
    if not chemin.exists():
        raise FileNotFoundError(f"{chemin} introuvable : placer FaitOT.xlsx dans data/raw/")
    df = typer_colonnes(pd.read_excel(chemin))
    logger.info(f"Chargé : {chemin.name} | {df.shape[0]:,} OT x {df.shape[1]} colonnes")
    return df


def charger_ensemble(nom, reseau_seulement=True):
    """Lit un ensemble produit par le notebook de découpage (train, val ou test).
    Par défaut, ne garde que les équipements du réseau (hors localités, groupes et véhicules)."""
    from settings.params import DATA_PROCESSED
    df = pd.read_parquet(DATA_PROCESSED / f"{nom}.parquet")
    if reseau_seulement:
        df = df[~df["hors_perimetre"]]
    return df.reset_index(drop=True)
