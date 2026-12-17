# =============================================================================
# api/schemas/equipement.py — Forme des réponses sur les équipements
# =============================================================================
from datetime import date                  # type "date" (jour/mois/année)
from typing import Optional, Union         # Optional = peut être None ; Union = plusieurs types possibles
from pydantic import BaseModel             # base de tous les schémas


class Equipement(BaseModel):
    """Détail d'un équipement : GET /equipements/{code}"""
    code_equipement: str
    description: dict[str, Optional[str]]              # famille, fonction, zone
    variables: dict[str, Union[float, str, None]]      # les variables utilisées par le modèle


class LigneEquipement(BaseModel):
    """Une ligne du tableau de la page Équipements."""
    code_equipement: str
    famille: Optional[str] = None
    zone: Optional[str] = None
    risque_30j: float                          # probabilité de panne dans les 30 jours
    etat: str                                  # "normal", "a_surveiller" ou "a_risque"
    delai_median_jours: Optional[int] = None   # None si 50 % pas atteint en 365 jours
    date_attendue: Optional[date] = None


class ListeEquipements(BaseModel):
    """Une page du tableau + infos de pagination : GET /equipements"""
    total: int                         # nombre d'équipements trouvés APRÈS les filtres
    page: int                          # numéro de la page renvoyée
    taille: int                        # nombre de lignes par page
    pages: int                         # nombre total de pages
    equipements: list[LigneEquipement]


class Intervention(BaseModel):
    """Un OT de l'historique d'un équipement."""
    code_ot: str
    date_realisation: Optional[date] = None     # date de réalisation
    type: str                          # "panne" (CORR), "preventif" (PREV) ou "autre"
    type_gmao: Optional[str] = None    # valeur brute de la GMAO (CORR, PREV, GARAGE…)
    intervention: Optional[str] = None # code / libellé de l'intervention
    classe: Optional[str] = None       # classe (MECA, ELEC…)


class Historique(BaseModel):
    """GET /equipements/{code}/historique"""
    code_equipement: str
    n_pannes: int                          # nombre d'OT correctifs (CORR)
    n_preventifs: int                      # nombre d'OT préventifs (PREV)
    derniere_panne: Optional[date] = None
    dernier_preventif: Optional[date] = None
    interventions: list[Intervention]      # du plus récent au plus ancien


class Voisin(BaseModel):
    """Un équipement du même parent."""
    code_equipement: str
    famille: Optional[str] = None
    risque_30j: float
    etat: str


class Voisins(BaseModel):
    """GET /equipements/{code}/voisins"""
    code_equipement: str
    parent: Optional[str] = None             # le parent (ex. le poste), None si inconnu
    risque_parent: Optional[float] = None    # risque à 30 j du parent, s'il est suivi
    etat_parent: Optional[str] = None        # son état (normal / a_surveiller / a_risque)
    voisins: list[Voisin]                    # autres enfants du même parent, du plus risqué au moins risqué