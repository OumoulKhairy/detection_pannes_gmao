from datetime import date

import pandas as pd
from fastapi import APIRouter, HTTPException, Query, Request

from src.api.schemas import Alerte, PredictRequest, PredictResponse, TopResponse
from src.models import interpret

router = APIRouter()


def _alertes(service, lignes, expliquer):
    """Probabilités (et explications) pour un tableau de lignes de variables."""
    if lignes.empty:
        return []
    p = service.modele.predict_proba(lignes)
    contrib = interpret.contributions(service.modele, lignes)[0] if expliquer else None
    sortie = []
    for i, (_, l) in enumerate(lignes.iterrows()):
        expl = interpret.explication(contrib.iloc[i], l) if expliquer else None
        sortie.append(Alerte(codeEquipement=l["codeEquipement"], date_coupure=l["date_coupure"].date(),
                             famille=str(l["familleEquipement"]), probabilite=round(float(p[i]), 5),
                             alerte=bool(p[i] >= service.seuil), explication=expl))
    return sortie


@router.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest, request: Request):
    s = request.app.state.service
    cles = [(e.codeEquipement, pd.Timestamp(e.date_coupure)) for e in req.equipements]
    lignes, absentes = s.lignes(cles)
    return PredictResponse(horizon_jours=s.horizon, seuil=s.seuil, resultats=_alertes(s, lignes, req.expliquer),
                           inconnus=[f"{c} @ {d.date()}" for c, d in absentes])


@router.get("/top", response_model=TopResponse)
def top(request: Request, date_coupure: date | None = Query(None, description="Défaut : dernière coupure chargée"),
        n: int = Query(10, ge=1, le=200), expliquer: bool = True):
    """Les n équipements les plus à risque à une date de coupure."""
    s = request.app.state.service
    d = pd.Timestamp(date_coupure) if date_coupure else s.dates[-1]
    jour = s.snapshots[s.snapshots["date_coupure"] == d]
    if jour.empty:
        raise HTTPException(404, f"aucune donnée pour le {d.date()} ; dates disponibles : {[str(x)[:10] for x in s.dates]}")
    p = s.modele.predict_proba(jour)
    haut = jour.iloc[p.argsort()[::-1][:n]]
    return TopResponse(horizon_jours=s.horizon, seuil=s.seuil, date_coupure=d.date(), resultats=_alertes(s, haut, expliquer))
