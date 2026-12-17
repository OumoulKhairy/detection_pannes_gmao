import pandas as pd
from fastapi import APIRouter, HTTPException, Query
from api import etat
from api.schemas.prediction import Prediction
from settings.params import HORIZONS_API             # les horizons affichés (7, 30, 90, 180, 365)

router = APIRouter(prefix="/predictions", tags=["Prédictions"])

@router.get("/{code}", response_model=Prediction)
def predire(code: str,
            horizon: int = Query(30, ge=1, le=365, description="Horizon en jours")):
    # Query(..., ge=1, le=365) : si horizon < 1 ou > 365, FastAPI renvoie une erreur 422 tout seul

    ligne = etat.trouver(code)                       # variables déjà calculées au démarrage
    if ligne is None:
        raise HTTPException(404, f"Équipement {code} introuvable")

    m = etat.modele
    p = m.predire_variables(ligne, horizon).iloc[0]  # risque, a_risque, délai médian
    risques = m.probabilites(ligne, sorted(set(HORIZONS_API) | {horizon})).iloc[0]  # risque à chaque horizon

    delai = p["delai_median_jours"]                  # <NA> si 50 % pas atteint en 365 jours
    delai = None if pd.isna(delai) else int(delai)
    date_attendue = None if delai is None else (etat.date_ref + pd.Timedelta(days=delai)).date()

    return Prediction(
        code_equipement=code,
        date_reference=etat.date_ref.date(),
        horizon_jours=horizon,
        risque=round(float(p["risque"]), 4),
        a_risque=bool(p["a_risque"]),
        seuil_a_risque=round(float(m.seuils[horizon]), 4),
        risques={k.replace("risque_", ""): round(float(x), 4) for k, x in risques.items()},
        delai_median_jours=delai,
        date_attendue=date_attendue,
        explication=str(m.expliquer(ligne).iloc[0]),
        modele=m.nom_modele,
    )

    # --- Étape 5 : courbe de risque jour par jour -------------------------------
import numpy as np                                   # pour créer la liste des jours 1, 2, …, 365
from api.schemas.prediction import Courbe, PointCourbe

@router.get("/{code}/courbe", response_model=Courbe)  # ex. GET /predictions/DEP-BT-0421/courbe?jours=365
def courbe(code: str,
           jours: int = Query(365, ge=1, le=365, description="Nombre de jours de la courbe")):
    # jours : combien de jours on veut sur la courbe (1 à 365, sinon erreur 422 automatique)

    ligne = etat.trouver(code)                       # les variables de l'équipement (calculées au démarrage)
    if ligne is None:                                # équipement inconnu…
        raise HTTPException(404, f"Équipement {code} introuvable")   # …erreur 404

    m = etat.modele                                  # le prédicteur
    t = np.arange(1, jours + 1)                      # les jours demandés : [1, 2, 3, …, jours]
    S = m.modele.survie(m._X(ligne), t)[0]           # S(t) pour chaque jour : proba de NE PAS tomber en panne
                                                     # _X prépare les variables comme à l'entraînement
                                                     # [0] : on garde la 1re (et seule) ligne
    risque = 1 - S                                   # risque cumulé = 1 - survie

    # Délai médian : 1er jour où S(t) <= 0,5 (c'est-à-dire risque >= 50 %)
    atteint = S <= 0.5                               # tableau de True/False, un par jour
    delai = int(t[atteint.argmax()]) if atteint.any() else None   # argmax = position du 1er True
    date_attendue = None if delai is None else (etat.date_ref + pd.Timedelta(days=delai)).date()

    points = [                                       # on construit un point par jour
        PointCourbe(
            jour=int(j),
            date=(etat.date_ref + pd.Timedelta(days=int(j))).date(),  # 31/01/2026 + j jours
            risque=round(float(r), 4),               # arrondi à 4 décimales (0,3105 = 31,05 %)
            seuil=round(float(m.seuils[j]), 4),      # seuils[j] = seuil "à risque" du jour j
        )
        for j, r in zip(t, risque)                   # zip : parcourt les jours et les risques ensemble
    ]

    return Courbe(code_equipement=code, date_reference=etat.date_ref.date(),
                  delai_median_jours=delai, date_attendue=date_attendue, points=points)