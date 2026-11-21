from datetime import date

import pandas as pd
from fastapi import APIRouter, File, Form, HTTPException, Query, Request, UploadFile

from src.api.schemas import Alerte, ExportResponse, PredictRequest, PredictResponse, TopResponse
from src.data.make_dataset import SchemaError
from src.features.en_ligne import lire_export, variables_a_la_date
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


def _avec_variables(request):
    s = request.app.state.service
    if s.snapshots is None:
        raise HTTPException(503, "variables précalculées indisponibles sur ce serveur ; utiliser POST /predict/export")
    return s


@router.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest, request: Request):
    s = _avec_variables(request)
    cles = [(e.codeEquipement, pd.Timestamp(e.date_coupure)) for e in req.equipements]
    lignes, absentes = s.lignes(cles)
    return PredictResponse(horizon_jours=s.horizon, seuil=s.seuil, resultats=_alertes(s, lignes, req.expliquer),
                           inconnus=[f"{c} @ {d.date()}" for c, d in absentes])


@router.get("/top", response_model=TopResponse)
def top(request: Request, date_coupure: date | None = Query(None, description="Défaut : dernière coupure chargée"),
        n: int = Query(10, ge=1, le=200), expliquer: bool = True):
    """Les n équipements les plus à risque à une date de coupure."""
    s = _avec_variables(request)
    d = pd.Timestamp(date_coupure) if date_coupure else s.dates[-1]
    jour = s.snapshots[s.snapshots["date_coupure"] == d]
    if jour.empty:
        raise HTTPException(404, f"aucune donnée pour le {d.date()} ; dates disponibles : {[str(x)[:10] for x in s.dates]}")
    p = s.modele.predict_proba(jour)
    haut = jour.iloc[p.argsort()[::-1][:n]]
    return TopResponse(horizon_jours=s.horizon, seuil=s.seuil, date_coupure=d.date(), resultats=_alertes(s, haut, expliquer))


@router.post("/predict/export", response_model=ExportResponse)
def predict_export(request: Request, fichier: UploadFile = File(..., description="Export GMAO complet des OT (parquet, csv ou xlsx)"),
                   date_coupure: date | None = Form(None, description="Défaut : dernier mois clos de l'export"),
                   n: int = Form(20, ge=1, le=500), expliquer: bool = Form(True)):
    """Calcule les variables à partir d'un NOUVEL export d'OT, puis classe tous les équipements du réseau.

    L'export doit être complet (toutes les familles, tout l'historique) : les variables de voisinage en dépendent.
    Un fichier xlsx de 170 000 lignes met environ une minute à se lire ; le parquet ou le csv est instantané."""
    s = request.app.state.service
    try:
        ot = lire_export(fichier.file, nom=fichier.filename)
        variables, infos = variables_a_la_date(ot, date_coupure)
    except SchemaError as e:
        raise HTTPException(422, str(e))
    if variables.empty:
        raise HTTPException(422, "; ".join(infos["avertissements"]))
    p = s.modele.predict_proba(variables)
    haut = variables.iloc[p.argsort()[::-1][:n]]
    return ExportResponse(horizon_jours=s.horizon, seuil=s.seuil, date_coupure=infos["date_coupure"].date(), n_ot=infos["n_ot"],
                          n_equipements=infos["n_equipements"], n_alertes=int((p >= s.seuil).sum()),
                          derniere_saisie=infos["derniere_saisie"].date(), avertissements=infos["avertissements"],
                          resultats=_alertes(s, haut, expliquer))
