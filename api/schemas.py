"""Formats des réponses de l'API (Pydantic) : ce que l'API renvoie, champ par champ.
FastAPI s'en sert pour vérifier les données et pour écrire la documentation (/docs)."""
from datetime import date
from typing import Optional

from pydantic import BaseModel, Field


class Sante(BaseModel):
    statut: str = Field(examples=["ok"])
    modele: str = Field(examples=["RandomSurvivalForest"])
    version: str = Field(examples=["2.0"])
    date_reference: date = Field(description="date à laquelle les risques sont calculés (dernier jour des données)")
    equipements: int = Field(description="équipements du réseau connus à cette date")
    fin_prevision: date = Field(description="dernier jour prévu (date de référence + 365 jours)")


class Filtres(BaseModel):
    familles: list[str]
    zones: list[str]


class PointRisque(BaseModel):
    date: date
    risque: float


class Intervention(BaseModel):
    date: date
    type: str = Field(description="panne ou préventif")


class Prediction(BaseModel):
    code_equipement: str
    famille: Optional[str] = None
    zone: Optional[str] = None
    date_reference: date
    horizon_jours: int
    risque: float = Field(description="probabilité de panne dans les horizon_jours jours (0 à 1)")
    a_risque: bool = Field(description="True si l'équipement fait partie des 10 % les plus risqués")
    seuil_a_risque: float
    risques: dict[str, float] = Field(description="risques à 7, 30, 90, 180 et 365 jours")
    delai_median_jours: Optional[int] = Field(None, description="jours avant que le risque atteigne 50 % ; vide si > 365")
    delai_median_texte: str
    date_panne_attendue: Optional[date] = Field(None, description="date de référence + délai médian")
    explication: Optional[str] = None
    courbe: Optional[list[PointRisque]] = Field(None, description="risque cumulé jour par jour sur 365 jours")
    historique: Optional[list[Intervention]] = Field(None, description="interventions passées (pannes, préventifs)")


class DemandeLot(BaseModel):
    codes: list[str] = Field(min_length=1, max_length=500, examples=[["LM0421IDATPRXBT", "LM0403TP_HAN-KALIA"]])
    horizon: int = Field(30, ge=1, le=365)


class ReponseLot(BaseModel):
    predictions: list[Prediction]
    inconnus: list[str] = Field(description="codes absents (aucun OT connu) ou hors réseau")


class LigneClassement(BaseModel):
    rang: int
    code_equipement: str
    famille: Optional[str] = None
    zone: Optional[str] = None
    risque: float
    a_risque: bool
    delai_median_jours: Optional[int] = None
    date_panne_attendue: Optional[date] = None


class Classement(BaseModel):
    date_reference: date
    horizon_jours: int
    debut: date = Field(description="premier jour de la période")
    fin: date = Field(description="dernier jour de la période")
    total: int = Field(description="équipements correspondant aux filtres (avant de garder les n premiers)")
    seuil: str = Field(description="'global' (top 10 % du parc) ou 'par_famille' (top 10 % de chaque famille)")
    lignes: list[LigneClassement]


class LignePrevision(BaseModel):
    groupe: str
    equipements: int
    en_panne_attendus: float


class Prevision(BaseModel):
    date_reference: date
    horizon_jours: int
    regroupement: str
    total_attendus: float
    lignes: list[LignePrevision]


class PointCourbe(BaseModel):
    mois: str
    equipements_attendus: float
    cumul: float


class Courbe(BaseModel):
    date_reference: date
    points: list[PointCourbe]


class EquipementJour(BaseModel):
    code_equipement: str
    famille: str
    zone: str
    risque_30j: float
    delai_median_jours: int


class Jour(BaseModel):
    date: date
    equipements: list[EquipementJour]


class Calendrier(BaseModel):
    mois: str
    date_reference: date
    total: int
    mois_disponibles: list[str]
    jours: list[Jour]


class LigneZone(BaseModel):
    zone: str
    equipements: int
    valeurs: list[float]
    total: float


class ZonesMois(BaseModel):
    date_reference: date
    mois: list[str]
    lignes: list[LigneZone]


class PointValidation(BaseModel):
    date: date
    equipements: int
    attendus: float
    observes: int


class Validation(BaseModel):
    horizon_jours: int
    points: list[PointValidation]
    total_attendus: float
    total_observes: int
    ecart_pct: Optional[float] = None
