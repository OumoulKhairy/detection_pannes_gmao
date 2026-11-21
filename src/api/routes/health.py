from fastapi import APIRouter, Request

from src.api.schemas import InfoModele

router = APIRouter()


@router.get("/health")
def health():
    return {"status": "ok"}


@router.get("/model/info", response_model=InfoModele)
def info(request: Request):
    s = request.app.state.service
    return InfoModele(modele="LightGBM, 3 graines, correction du prior", horizon_jours=s.horizon, seuil=s.seuil,
                      nb_variables=len(s.variables), dates_disponibles=[d.date() for d in s.dates])
