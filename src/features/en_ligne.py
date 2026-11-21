"""Variables d'un nouvel export GMAO : de l'export brut d'ordres de travail aux variables du modèle, à une date donnée.

C'est exactement le chemin de `scripts/02_features.py` (typage, contrôle du schéma, nettoyage, variables v2),
appliqué à UNE date de coupure au lieu de toutes. Un test vérifie que le résultat est identique, colonne par colonne,
aux variables déjà stockées dans `snapshots_v2.parquet`.

    ot = lire_export("export_2026_01.xlsx")
    variables, infos = variables_a_la_date(ot, "2026-01-31")
    probas = modele.predict_proba(variables)

Toutes les variables de voisinage (équipements du même poste, de la même fonction, de la même famille) sont calculées
sur l'ensemble des équipements de l'export : il faut donc l'export COMPLET, pas les OT d'un seul équipement.
"""
from pathlib import Path

import pandas as pd

from src.data.make_dataset import SCHEMA, SchemaError, typer, verifier_schema
from src.data.preprocess import est_exclu, prepare
from src.features.variables import preparer_ot, variables_a_date

EXTENSIONS = {".xlsx": pd.read_excel, ".xls": pd.read_excel, ".csv": pd.read_csv, ".parquet": pd.read_parquet}


def lire_export(source, nom=None):
    """Lit un export d'OT (chemin ou fichier ouvert ; xlsx, csv ou parquet), le type et le contrôle.
    Lève `SchemaError` avec un message clair si une colonne manque ou si un type est incompatible."""
    nom = str(nom or getattr(source, "name", source))
    suffixe = Path(nom).suffix.lower()
    if suffixe not in EXTENSIONS:
        raise SchemaError(f"format {suffixe or 'inconnu'} non pris en charge (attendu : {', '.join(EXTENSIONS)})")
    lecteur = EXTENSIONS[suffixe]
    brut = lecteur(source, dtype=object) if suffixe == ".csv" else lecteur(source)
    manquantes = [c for c in SCHEMA if c not in brut.columns]
    if manquantes:
        raise SchemaError(f"colonnes absentes de l'export : {manquantes}")
    ot = typer(brut)
    verifier_schema(ot)
    return ot


def derniere_coupure_possible(ot):
    """Dernier jour de mois clos au vu de la dernière saisie de l'export (dateCreation)."""
    derniere = pd.to_datetime(ot["dateCreation"]).max().normalize()
    fin_mois = derniere + pd.offsets.MonthEnd(0)
    return fin_mois if fin_mois == derniere else derniere - pd.offsets.MonthEnd(1)


def variables_a_la_date(ot, date_coupure=None):
    """Variables du modèle de tous les équipements du réseau à `date_coupure` (défaut : dernier mois clos de l'export).
    Seuls les OT réalisés et déjà saisis à cette date sont utilisés. Renvoie (tableau de variables, infos)."""
    derniere_saisie = pd.to_datetime(ot["dateCreation"]).max().normalize()
    date_coupure = pd.Timestamp(date_coupure) if date_coupure is not None else derniere_coupure_possible(ot)
    prep = preparer_ot(prepare(ot, fin=date_coupure))
    res = variables_a_date(prep, date_coupure)
    res = res[~est_exclu(res["familleEquipement"])].reset_index(drop=True)
    infos = {"date_coupure": date_coupure, "n_ot": int(len(ot)), "derniere_saisie": derniere_saisie,
             "n_equipements": int(len(res)), "avertissements": []}
    if len(res) == 0:
        infos["avertissements"].append("aucun équipement connu à cette date (export vide avant la coupure ?)")
    if (date_coupure - derniere_saisie).days > 31:
        infos["avertissements"].append(
            f"la dernière saisie de l'export date du {derniere_saisie:%d/%m/%Y}, soit {(date_coupure - derniere_saisie).days} jours "
            "avant la coupure : les variables d'historique sous-estiment l'activité récente")
    if date_coupure != date_coupure + pd.offsets.MonthEnd(0):
        infos["avertissements"].append("le modèle a été entraîné sur des coupures en fin de mois ; les fenêtres glissantes et la "
                                       "variable `mois` sont moins fiables à une autre date")
    return res, infos
