"""Chargement unique du modèle et des tableaux de variables, partagés par toutes les routes."""
from pathlib import Path

import joblib
import pandas as pd

from src.api import config
from src.utils.logger import logger


class Service:
    """Le modèle livré (dict joblib) et les variables des équipements aux dernières dates de coupure."""

    def __init__(self, livrable, snapshots):
        self.modele = livrable["modele"]
        self.seuil = float(livrable["seuil"])
        self.variables = list(livrable["variables"])
        self.horizon = int(livrable["horizon_jours"])
        # variables déjà calculées (facultatives) : sans elles, seule la route /predict/export fonctionne
        self.snapshots = (None if snapshots is None
                          else snapshots.set_index(["codeEquipement", "date_coupure"], drop=False).sort_index())

    @property
    def dates(self):
        if self.snapshots is None:
            return []
        return sorted(pd.Timestamp(d) for d in self.snapshots["date_coupure"].unique())

    def lignes(self, cles):
        """Lignes correspondant à une liste de (codeEquipement, date). Renvoie (lignes trouvées, clés absentes)."""
        index = self.snapshots.index
        trouvees = [c for c in cles if c in index]
        absentes = [c for c in cles if c not in index]
        return (self.snapshots.loc[trouvees] if trouvees else self.snapshots.iloc[:0]), absentes


def charger(model_path=None, snapshots_path=None, depuis=None):
    model_path, snapshots_path = model_path or config.MODEL_PATH, snapshots_path or config.SNAPSHOTS_PATH
    livrable = joblib.load(model_path)
    if not Path(snapshots_path).exists():
        logger.warning(f"{snapshots_path} absent : seule la route /predict/export est disponible")
        return Service(livrable, None)
    snap = pd.read_parquet(snapshots_path, filters=[("date_coupure", ">=", pd.Timestamp(depuis or config.SNAPSHOTS_DEPUIS))])
    snap = snap[~snap["hors_perimetre"]]
    logger.info(f"modèle chargé ({model_path.name}), {len(snap):,} lignes de variables, seuil {livrable['seuil']:.4f}")
    return Service(livrable, snap)
