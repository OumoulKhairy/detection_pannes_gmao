"""Préparation des données de modélisation : cible binaire à l'horizon N, filtre réseau, équilibrage.

Cible : y = 1 si l'équipement a une panne dans les `horizon` jours après la date de coupure, 0 sinon.
Les lignes dont l'issue est inconnue (suivi arrêté avant `horizon` jours sans panne) sont retirées.
"""
import pandas as pd

from settings.params import DATA_PROCESSED, HORIZON_MODELE, RANDOM_STATE
from src.features.build import etiquette_horizon
from src.utils.logger import logger


def preparer(df, horizon=HORIZON_MODELE):
    """Équipements du réseau uniquement + colonne `y` ; les issues inconnues sont écartées."""
    d = df[~df["hors_perimetre"]].copy()
    d["y"] = etiquette_horizon(d, horizon)
    return d[d["y"].notna()].astype({"y": int}).reset_index(drop=True)


def equilibrer(df, random_state=RANDOM_STATE):
    """Garde toutes les lignes y = 1 et tire, sans remise, autant de lignes y = 0 (50/50).
    À n'appliquer QU'À L'ENTRAÎNEMENT : validation et test gardent la vraie distribution."""
    pos = df[df["y"] == 1]
    neg = df[df["y"] == 0].sample(n=min(len(pos), (df["y"] == 0).sum()), random_state=random_state)
    return pd.concat([pos, neg]).sample(frac=1, random_state=random_state).reset_index(drop=True)


def charger_jeux(horizon=HORIZON_MODELE, equilibrer_train=True, dossier=DATA_PROCESSED):
    """Lit train / val / test (Parquet) et renvoie trois tableaux prêts pour la modélisation."""
    jeux = {}
    for nom in ["train", "val", "test"]:
        jeux[nom] = preparer(pd.read_parquet(dossier / f"{nom}.parquet"), horizon)
    if equilibrer_train:
        jeux["train"] = equilibrer(jeux["train"])
    for nom, d in jeux.items():
        logger.info(f"{nom:5s} : {len(d):>8,} lignes | {d['y'].mean():.1%} avec panne dans {horizon} j")
    return jeux
