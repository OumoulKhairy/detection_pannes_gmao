from datetime import date
from typing import Optional
from pydantic import BaseModel

class Prediction(BaseModel):
    code_equipement: str
    date_reference: date                 # 31/01/2026
    horizon_jours: int                   # l'horizon demandé (ex. 30)
    risque: float                        # probabilité de panne dans l'horizon (0 à 1)
    a_risque: bool                       # True si le risque dépasse le seuil (top 10 %)
    seuil_a_risque: float                # le seuil utilisé pour cet horizon
    risques: dict[str, float]            # risques à 7, 30, 90… jours, ex. {"30j": 0.36}
    delai_median_jours: Optional[int]    # jours avant d'atteindre 50 % (None si > 365)
    date_attendue: Optional[date]        # date de référence + délai médian
    explication: str                     # les 3 raisons principales du risque
    modele: str                          # nom du modèle (RSF)

    # --- Étape 5 : courbe de risque jour par jour -------------------------------

class PointCourbe(BaseModel):
    """Un point de la courbe = un jour."""
    jour: int            # numéro du jour après la date de référence (1 à 365)
    date: date           # la date correspondante (ex. 2026-02-01 pour le jour 1)
    risque: float        # probabilité d'au moins une panne entre le 31/01/2026 et ce jour
    seuil: float         # seuil "à risque" de ce jour (au-dessus = top 10 % des équipements)


class Courbe(BaseModel):
    """La courbe complète d'un équipement."""
    code_equipement: str
    date_reference: date                 # point de départ de la courbe (31/01/2026)
    delai_median_jours: Optional[int]    # jour où le risque atteint 50 % (None si jamais en 365 j)
    date_attendue: Optional[date]        # date de référence + délai médian
    points: list[PointCourbe]            # un point par jour