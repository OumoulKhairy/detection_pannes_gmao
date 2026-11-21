"""Modèle final : LightGBM moyenné sur plusieurs graines, entraîné sur un échantillon de lignes sans panne, avec
probabilités ramenées à la prévalence réelle (correction du prior). Un seul objet, sérialisable, qui sait prédire.

    m = ModeleFinal(variables).fit(train)
    p = m.predict_proba(df)        # probabilité de panne dans les 30 jours, calibrée à la prévalence réelle
"""
import numpy as np

from src.models import selection as S
from src.models.jeux import corriger_prior

GRAINES = (42, 43, 44)
TAUX_NEG = 0.25


class ModeleFinal:
    def __init__(self, variables, graines=GRAINES, taux_neg=TAUX_NEG, params=None):
        self.variables, self.graines, self.taux_neg, self.params = list(variables), tuple(graines), taux_neg, params

    def fit(self, train):
        ent = S.echantillon_negatifs(train, self.taux_neg)
        self.taux_ent_, self.taux_reel_ = float(ent["y"].mean()), float(train["y"].mean())
        self.modeles_ = [S.ajuster(ent, self.variables, params=self.params, seed=g) for g in self.graines]
        return self

    def predict_proba(self, df):
        """Moyenne des probabilités des graines, corrigée du prior : un tableau 1D (probabilité de panne)."""
        p = np.mean([S.predire(prep, m, df) for prep, m in self.modeles_], axis=0)
        return corriger_prior(p, self.taux_ent_, self.taux_reel_)
