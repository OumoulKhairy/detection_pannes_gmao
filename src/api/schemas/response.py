from datetime import date

from pydantic import BaseModel


class Alerte(BaseModel):
    codeEquipement: str
    date_coupure: date
    famille: str | None = None
    probabilite: float          # risque de panne corrective dans l'horizon (calibré à la prévalence d'entraînement)
    alerte: bool                # probabilite >= seuil de décision (F1 maximal sur la validation)
    explication: str | None = None


class PredictResponse(BaseModel):
    horizon_jours: int
    seuil: float
    resultats: list[Alerte]
    inconnus: list[str] = []    # équipements absents des dates de coupure chargées


class TopResponse(BaseModel):
    horizon_jours: int
    seuil: float
    date_coupure: date
    resultats: list[Alerte]


class InfoModele(BaseModel):
    modele: str
    horizon_jours: int
    seuil: float
    nb_variables: int
    dates_disponibles: list[date]


class ExportResponse(BaseModel):
    """Résultat du scoring d'un export GMAO complet envoyé à l'API."""
    horizon_jours: int
    seuil: float
    date_coupure: date
    n_ot: int
    n_equipements: int
    n_alertes: int              # équipements dont la probabilité dépasse le seuil
    derniere_saisie: date
    avertissements: list[str] = []
    resultats: list[Alerte]     # les n plus à risque
