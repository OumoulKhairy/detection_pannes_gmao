from fastapi import APIRouter              # un router = un groupe de routes
from api import etat                       # le modèle et les données chargés
from api.schemas.sante import Sante        # la forme de la réponse

router = APIRouter(tags=["Santé"])         # "Santé" = titre du groupe dans /docs

@router.get("/health", response_model=Sante)
def health():
    return Sante(
        statut="ok",
        modele=type(etat.modele.modele).__name__,   # même chose que dans ton main.py
        horizon_max_jours=etat.modele.h_max,
        date_reference=etat.date_ref.date(),
        equipements=len(etat.variables),
        ot=len(etat.ot),
    )