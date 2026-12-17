# =============================================================================
# api/routers/equipements.py — Routes /equipements
#   GET /equipements                    liste filtrée et paginée
#   GET /equipements/{code}             détail d'un équipement
#   GET /equipements/{code}/historique  ses interventions passées
#   GET /equipements/{code}/voisins     les équipements du même parent
# =============================================================================
import math                                         # pour math.ceil (arrondi au-dessus)
from typing import Literal, Optional                # Literal = liste fermée de valeurs autorisées

import pandas as pd
from fastapi import APIRouter, HTTPException, Query

from api import etat                                # données et prédictions chargées au démarrage
from api.schemas.equipement import (Equipement, LigneEquipement, ListeEquipements,
                                    Intervention, Historique, Voisin, Voisins)
from settings.params import COLONNES_DESCRIPTION    # ['familleEquipement', 'fonction', 'zone']

COL_ZONE = "zone"                  # nom de la colonne zone
COL_FAMILLE = "familleEquipement"  # nom de la colonne famille
TYPES = {"CORR": "panne", "PREV": "preventif"}      # traduction GMAO -> libellé de l'API

router = APIRouter(prefix="/equipements", tags=["Équipements"])


# --- Petites fonctions utiles ------------------------------------------------
def _texte(x):
    """Valeur manquante -> None, sinon texte."""
    return None if pd.isna(x) else str(x)


def _valeur(x):
    """Valeur pandas/numpy -> valeur Python simple (acceptée par le JSON)."""
    if pd.isna(x):
        return None
    try:
        return float(x)
    except (TypeError, ValueError):
        return str(x)


def _date(x):
    """Date pandas -> date Python (ou None si vide)."""
    return None if pd.isna(x) else pd.Timestamp(x).date()


# --- GET /equipements : liste filtrée et paginée -----------------------------
@router.get("", response_model=ListeEquipements)
def lister_equipements(
    zone: Optional[str] = None,                     # ex. ?zone=dakar
    famille: Optional[str] = None,                  # ex. ?famille=depart_bt
    etat_eq: Optional[Literal["normal", "a_surveiller", "a_risque"]] = Query(None, alias="etat"),
        # alias="etat" : dans l'adresse on écrit ?etat=… ; en Python la variable s'appelle etat_eq
        # car "etat" est déjà le nom du module api.etat. Autre valeur -> erreur 422 automatique
    recherche: Optional[str] = None,                # ex. ?recherche=DEP
    page: int = Query(1, ge=1),                     # numéro de page, au moins 1
    taille: int = Query(20, ge=1, le=100),          # lignes par page, entre 1 et 100
):
    df = etat.predictions                           # déjà trié du plus risqué au moins risqué

    # Filtres (chacun seulement s'il est donné) ; .str.upper() : insensible aux majuscules
    if zone:
        df = df[df[COL_ZONE].astype(str).str.upper() == zone.upper()]
    if famille:
        df = df[df[COL_FAMILLE].astype(str).str.upper() == famille.upper()]
    if etat_eq:
        df = df[df["etat"] == etat_eq]
    if recherche:
        df = df[df["codeEquipement"].str.contains(recherche, case=False, regex=False)]

    # Pagination
    total = len(df)
    pages = max(1, math.ceil(total / taille))       # ex. 45 résultats / 20 = 3 pages
    debut = (page - 1) * taille                     # page 1 -> lignes 0 à 19, page 2 -> 20 à 39…
    morceau = df.iloc[debut:debut + taille]

    lignes = [
        LigneEquipement(
            code_equipement=r["codeEquipement"],
            famille=_texte(r.get(COL_FAMILLE)),
            zone=_texte(r.get(COL_ZONE)),
            risque_30j=round(float(r["risque"]), 4),
            etat=r["etat"],
            delai_median_jours=None if pd.isna(r["delai_median_jours"]) else int(r["delai_median_jours"]),
            date_attendue=_date(r["date_attendue"]),
        )
        for _, r in morceau.iterrows()
    ]
    return ListeEquipements(total=total, page=page, taille=taille, pages=pages, equipements=lignes)


# --- GET /equipements/{code} : détail ----------------------------------------
@router.get("/{code}", response_model=Equipement)
def lire_equipement(code: str):
    ligne = etat.trouver(code)
    if ligne is None:
        raise HTTPException(404, f"Équipement {code} introuvable")
    d = ligne.iloc[0]
    return Equipement(
        code_equipement=code,
        description={c: _texte(d[c]) for c in COLONNES_DESCRIPTION if c in d.index},
        variables={v: _valeur(d[v]) for v in etat.modele.variables},
    )


# --- GET /equipements/{code}/historique --------------------------------------
@router.get("/{code}/historique", response_model=Historique)
def historique(code: str,
               limite: int = Query(100, ge=1, le=1000, description="Nombre max d'interventions")):
    # OT de l'équipement CONNUS à la date de référence (règle anti-fuite des notebooks)
    h = etat.ot[(etat.ot["codeEquipement"] == code) & (etat.ot["date_connue"] <= etat.date_ref)]
    if h.empty:
        raise HTTPException(404, f"Équipement {code} introuvable")

    h = h.sort_values("date_realisation", ascending=False)    # du plus récent au plus ancien
    pannes = h[h["typeIntervention"] == "CORR"]
    prev = h[h["typeIntervention"] == "PREV"]

    lignes = [
        Intervention(
            code_ot=str(r["codeOT"]),
            date_realisation=_date(r["date_realisation"]),
            type=TYPES.get(r["typeIntervention"], "autre"),   # "autre" si ni CORR ni PREV
            type_gmao=_texte(r["typeIntervention"]),
            intervention=_texte(r["intervention"]),
            classe=_texte(r["classeIntervention"]),
        )
        for _, r in h.head(limite).iterrows()                 # les "limite" plus récents
    ]
    return Historique(
        code_equipement=code,
        n_pannes=len(pannes),
        n_preventifs=len(prev),
        derniere_panne=_date(pannes["date_realisation"].max()) if len(pannes) else None,
        dernier_preventif=_date(prev["date_realisation"].max()) if len(prev) else None,
        interventions=lignes,
    )


# --- GET /equipements/{code}/voisins -----------------------------------------
@router.get("/{code}/voisins", response_model=Voisins)
def voisins(code: str):
    if etat.trouver(code) is None:
        raise HTTPException(404, f"Équipement {code} introuvable")

    parent = etat.parents.get(code)                  # son parent (None s'il n'en a pas)
    if parent is None:
        return Voisins(code_equipement=code, voisins=[])

    # Voisins = les autres équipements qui ont le même parent
    freres = etat.parents[(etat.parents == parent) & (etat.parents.index != code)].index
    p = etat.predictions[etat.predictions["codeEquipement"].isin(freres)]   # leur risque

    # Le parent est-il lui-même suivi ? Si oui : son risque et son état
    lp = etat.predictions[etat.predictions["codeEquipement"] == parent]
    risque_parent = None if lp.empty else round(float(lp.iloc[0]["risque"]), 4)
    etat_parent = None if lp.empty else lp.iloc[0]["etat"]

    return Voisins(
        code_equipement=code,
        parent=str(parent),
        risque_parent=risque_parent,
        etat_parent=etat_parent,
        voisins=[
            Voisin(code_equipement=r["codeEquipement"],
                   famille=_texte(r.get(COL_FAMILLE)),
                   risque_30j=round(float(r["risque"]), 4),
                   etat=r["etat"])
            for _, r in p.iterrows()
        ],
    )