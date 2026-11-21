"""Chargement des données brutes : types explicites, contrôle de schéma, cache Parquet typé.

Principes
  - aucune conversion silencieuse : les types attendus sont déclarés (SCHEMA) et vérifiés ;
  - si l'export change (colonne absente, type incompatible, valeur hors plage), `verifier_schema` échoue
    avec un message qui dit quelle colonne et pourquoi ;
  - le fichier Excel est lent à lire (~50 s) : un cache Parquet typé est écrit à côté (data/processed/).
"""
from pathlib import Path

import numpy as np
import pandas as pd

from settings.params import DATA_PROCESSED, FICHIER_OT
from src.utils.logger import logger

# nom de colonne -> type attendu : "texte", "categorie", "nombre", "date"
SCHEMA = {
    "codeOT": "nombre", "codeEquipement": "texte", "etatOT": "categorie", "intervention": "texte",
    "typeIntervention": "categorie", "classeIntervention": "categorie", "zone": "categorie",
    "fonction": "categorie", "familleEquipement": "categorie", "entiteIntervention": "categorie",
    "entiteAction": "categorie", "dateCreation": "date", "dateDebutPrevue": "date", "dateFinPrevue": "date",
    "numeroPlan": "nombre", "coutMaintenance": "nombre", "CoutMainDoeuvre": "nombre", "CoutMateriel": "nombre",
    "CoutService": "nombre", "CoutMoyen": "nombre", "DatePlanifiee": "date", "entiteEquipement": "categorie",
    "SOURCE": "nombre", "Equipement_Parent": "texte", "Alimente_par": "texte",
}
COLONNES_TEXTE = [c for c, t in SCHEMA.items() if t == "texte"]
COLONNES_CATEGORIE = [c for c, t in SCHEMA.items() if t == "categorie"]
COLONNES_NOMBRE = [c for c, t in SCHEMA.items() if t == "nombre"]
COLONNES_DATE = [c for c, t in SCHEMA.items() if t == "date"]
# colonnes sans lesquelles rien ne marche : jamais manquantes
OBLIGATOIRES = ["codeOT", "codeEquipement", "typeIntervention", "dateDebutPrevue"]
# plage de dates plausible (hors plage = erreur de saisie : l'export n'est pas rejeté, mais compté)
DATE_MIN, DATE_MAX = pd.Timestamp("2000-01-01"), pd.Timestamp("2030-12-31")


class SchemaError(ValueError):
    """Le fichier lu ne respecte pas le schéma attendu."""


def _texte(s):
    """Texte propre : espaces (y compris insécables) retirés, vide -> manquant, type `string` de pandas."""
    out = s.astype("string").str.replace("\xa0", " ", regex=False).str.strip()
    return out.mask(out == "")


def typer(df):
    """Convertit chaque colonne vers son type déclaré (une copie). Échoue si une conversion perd des valeurs :
    ex. une date illisible ou un nombre écrit en texte ne devient pas manquant sans que ce soit signalé."""
    df = df.copy()
    for c in COLONNES_TEXTE:
        df[c] = _texte(df[c])
    for c in COLONNES_CATEGORIE:
        df[c] = _texte(df[c]).astype("category")
    for c in COLONNES_NOMBRE:
        avant = df[c].notna().sum()
        df[c] = pd.to_numeric(df[c], errors="coerce")
        if df[c].notna().sum() < avant:
            raise SchemaError(f"colonne {c} : {avant - df[c].notna().sum()} valeur(s) non numérique(s)")
    for c in COLONNES_DATE:
        avant = df[c].notna().sum()
        df[c] = pd.to_datetime(df[c], errors="coerce")
        if df[c].notna().sum() < avant:
            raise SchemaError(f"colonne {c} : {avant - df[c].notna().sum()} date(s) illisible(s)")
    return df


def verifier_schema(df):
    """Vérifie colonnes, types, absence de manquants dans les obligatoires, plages de valeurs.
    Lève SchemaError avec un message clair ; renvoie un petit dictionnaire de contrôles sinon."""
    manquantes = [c for c in SCHEMA if c not in df.columns]
    if manquantes:
        raise SchemaError(f"colonnes absentes de l'export : {manquantes}")
    for c in COLONNES_NOMBRE:
        if not pd.api.types.is_numeric_dtype(df[c]):
            raise SchemaError(f"colonne {c} : type {df[c].dtype} au lieu de numérique")
    for c in COLONNES_DATE:
        if not pd.api.types.is_datetime64_any_dtype(df[c]):
            raise SchemaError(f"colonne {c} : type {df[c].dtype} au lieu de date")
    for c in OBLIGATOIRES:
        if df[c].isna().any():
            raise SchemaError(f"colonne {c} : {int(df[c].isna().sum())} valeur(s) manquante(s), colonne obligatoire")
    if df["coutMaintenance"].dropna().lt(0).any():
        logger.warning("coûts négatifs présents (écrêtés à 0 au feature engineering)")
    hors = ((df["dateDebutPrevue"] < DATE_MIN) | (df["dateDebutPrevue"] > DATE_MAX)).sum()
    if hors > 0.01 * len(df):          # quelques dates aberrantes sont tolérées (écartées plus tard), pas 1 % du fichier
        raise SchemaError(f"dateDebutPrevue : {int(hors)} date(s) hors de {DATE_MIN:%Y}-{DATE_MAX:%Y}")
    if hors:
        logger.warning(f"dateDebutPrevue : {int(hors)} date(s) hors de {DATE_MIN:%Y}-{DATE_MAX:%Y} (écartées au prétraitement)")
    return {"n_lignes": len(df), "n_colonnes": df.shape[1],
            "codeOT_unique": bool(df["codeOT"].is_unique),
            "n_dates_hors_plage": int(hors), "n_dates_apres_2025_12": int((df["dateDebutPrevue"] > "2025-12-31").sum())}


def tableau_types(avant, apres):
    """Tableau avant / après des types (preuve S1)."""
    return pd.DataFrame({"avant": avant.dtypes.astype(str), "apres": apres.dtypes.astype(str),
                         "manquants_%": (apres.isna().mean() * 100).round(1)})


def load_data(chemin=FICHIER_OT, cache=True, dossier_cache=DATA_PROCESSED):
    """Lit l'export GMAO (un OT par ligne), le type et le contrôle. Le fichier n'est jamais modifié.
    Avec cache=True, le résultat typé est écrit en Parquet (data/processed/ot_typé.parquet) et relu ensuite
    tant que le fichier Excel n'a pas changé."""
    chemin = Path(chemin)
    if not chemin.exists():
        raise FileNotFoundError(f"{chemin} introuvable : placer FaitOT.xlsx dans data/raw/")
    fichier_cache = Path(dossier_cache) / "ot_type.parquet"
    if cache and fichier_cache.exists() and fichier_cache.stat().st_mtime >= chemin.stat().st_mtime:
        df = pd.read_parquet(fichier_cache)
        logger.info(f"Chargé depuis le cache {fichier_cache.name} | {df.shape[0]:,} OT x {df.shape[1]} colonnes")
        return df
    brut = pd.read_excel(chemin, dtype={c: "string" for c in COLONNES_TEXTE + COLONNES_CATEGORIE})
    df = typer(brut)
    controles = verifier_schema(df)
    logger.info(f"Chargé : {chemin.name} | {df.shape[0]:,} OT x {df.shape[1]} colonnes | {controles}")
    if cache:
        fichier_cache.parent.mkdir(parents=True, exist_ok=True)
        # le Parquet ne garde pas toujours le type `string` pandas : on retypera à la lecture si besoin
        df.to_parquet(fichier_cache)
    return df
