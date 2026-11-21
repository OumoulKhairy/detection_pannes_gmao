"""Réglages de l'API, lus dans les variables d'environnement (voir `.env.example`)."""
import os
from pathlib import Path

RACINE = Path(__file__).resolve().parents[2]


def _chemin(nom, defaut):
    p = Path(os.environ.get(nom, defaut))
    return p if p.is_absolute() else RACINE / p


MODEL_PATH = _chemin("MODEL_PATH", "models/modele_final_combine.joblib")
SNAPSHOTS_PATH = _chemin("SNAPSHOTS_PATH", "data/processed/snapshots_v2.parquet")
# On ne charge que les dernières coupures (le fichier complet pèse plus de 800 Mo en mémoire)
SNAPSHOTS_DEPUIS = os.environ.get("SNAPSHOTS_DEPUIS", "2025-08-31")
LOG_LEVEL = os.environ.get("LOG_LEVEL", "INFO")
