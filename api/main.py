"""API de détection de pannes (FastAPI).

Lancer depuis la racine du projet :
    uvicorn api.main:app --reload
puis ouvrir http://localhost:8000/docs (documentation et tests dans le navigateur).

Au démarrage, l'API charge le prédicteur (models/predicteur_pannes.pkl) et les OT (data/raw/FaitOT.xlsx),
puis calcule les risques de tous les équipements au dernier jour des données (environ 1 à 2 minutes).
"""
import sys
from contextlib import asynccontextmanager
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))       # racine du projet (settings, src)

from datetime import date

from fastapi import FastAPI, HTTPException, Path as P, Query
from fastapi.responses import RedirectResponse
from fastapi.middleware.cors import CORSMiddleware

from api.schemas import (Calendrier, Classement, Courbe, DemandeLot, Filtres, Prediction, Prevision, ReponseLot, Sante,
                         Validation, ZonesMois)
from api.service import EquipementInconnu, ServicePannes

service: ServicePannes | None = None


@asynccontextmanager
async def demarrage(app):
    global service
    if service is None:                       # les tests peuvent fournir leur propre service
        service = ServicePannes()
    yield


app = FastAPI(title="Détection de pannes — GMAO Senelec",
              description="Risque de panne de chaque équipement du réseau (h libre, de 1 à 365 jours), délai attendu, "
                          "classement des équipements à risque et prévision du nombre d'équipements en panne.",
              version="2.0", lifespan=demarrage)

# Autorise le front React (lancé sur un autre port) à appeler l'API
app.add_middleware(CORSMiddleware, allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
                   allow_methods=["GET", "POST"], allow_headers=["*"])

HORIZON = Query(30, ge=1, le=365, description="horizon en jours (1 à 365)")


@app.get("/", include_in_schema=False)
def accueil():
    return RedirectResponse("/docs")


def _valeur(f, *args):
    """Appelle le service ; une valeur invalide (date hors prévision, etc.) donne une erreur 422 lisible."""
    try:
        return f(*args)
    except ValueError as e:
        raise HTTPException(422, str(e))


@app.get("/filtres", response_model=Filtres, tags=["état"])
def filtres():
    """Familles et zones connues (pour les listes déroulantes du front)."""
    return service.filtres()


@app.get("/health", response_model=Sante, tags=["état"])
def sante():
    """L'API fonctionne-t-elle ? Modèle chargé, date de référence, nombre d'équipements."""
    return service.sante()


@app.get("/predict/{code_equipement}", response_model=Prediction, tags=["prédiction"])
def predire(code_equipement: str = P(description="code de l'équipement (codeEquipement de la GMAO)"), horizon: int = HORIZON):
    """Risque de panne d'un équipement dans les h jours, risques à 7, 30, 90, 180 et 365 jours, alerte,
    délai médian, date de panne attendue et explication."""
    try:
        return service.predire(code_equipement, horizon)
    except EquipementInconnu:
        raise HTTPException(404, f"équipement {code_equipement} inconnu (aucun OT connu) ou hors réseau")


@app.post("/predict/batch", response_model=ReponseLot, tags=["prédiction"])
def predire_lot(demande: DemandeLot):
    """La même prédiction pour une liste d'équipements (sans explication, pour aller vite)."""
    return service.predire_lot(demande.codes, demande.horizon)


@app.get("/classement", response_model=Classement, tags=["prédiction"])
def classement(horizon: int = HORIZON, n: int = Query(50, ge=1, le=1000, description="nombre d'équipements"),
               famille: str | None = Query(None, description="filtrer sur une famille (ex. DEPART_BT)"),
               zone: str | None = Query(None, description="filtrer sur une zone (ex. DAKAR)"),
               par_famille: bool = Query(False, description="seuil d'alerte calculé dans chaque famille"),
               debut: date | None = Query(None, description="début de la période (sinon : lendemain de la date de référence)"),
               fin: date | None = Query(None, description="fin de la période (sinon : début + horizon - 1)"),
               seulement_a_risque: bool = Query(False, description="ne garder que les équipements « à risque »")):
    """Les n équipements les plus susceptibles de tomber en panne pendant une période (les h jours qui suivent
    la date de référence, ou du début à la fin). Risque = probabilité que la panne tombe dans la période.
    Avec par_famille=true, « à risque » = parmi les 10 % les plus risqués de sa famille."""
    return _valeur(service.classement, horizon, n, famille, zone, par_famille, debut, fin, seulement_a_risque)


@app.get("/calendrier", response_model=Calendrier, tags=["prévision"])
def calendrier(mois: str = Query(..., pattern=r"^\d{4}-\d{2}$", description="mois au format AAAA-MM (ex. 2026-03)"),
               famille: str | None = None, zone: str | None = None):
    """Équipements attendus en panne jour par jour dans le mois (date de panne attendue = date de référence
    + délai médian : le jour où la probabilité de panne atteint 50 %)."""
    return _valeur(service.calendrier, mois, famille, zone)


@app.get("/forecast/zones-mois", response_model=ZonesMois, tags=["prévision"])
def zones_mois(famille: str | None = None):
    """Équipements attendus en panne (1re panne) par zone et par mois, sur les 12 mois qui suivent."""
    return service.zones_mois(famille)


@app.get("/forecast/validation", response_model=Validation, tags=["prévision"])
def validation():
    """Prévision comparée au réel sur la période de test (équipements en panne dans les 30 jours, à chaque
    date de coupure). Le premier appel prend un peu de temps (calcul), les suivants sont immédiats."""
    return service.validation()


@app.get("/forecast", response_model=Prevision, tags=["prévision"])
def prevision(horizon: int = HORIZON, par: str = Query("zone", pattern="^(zone|famille|fonction)$")):
    """Nombre d'équipements attendus en panne dans les h jours (somme des probabilités), par zone, famille ou fonction."""
    return service.prevision(horizon, par)


@app.get("/forecast/courbe", response_model=Courbe, tags=["prévision"])
def courbe(n_mois: int = Query(12, ge=1, le=12)):
    """Équipements attendus en panne (première panne) dans chacun des mois qui suivent la date de référence."""
    return service.courbe(n_mois)
