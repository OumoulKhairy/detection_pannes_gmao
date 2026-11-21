"""Classe les équipements du réseau à partir d'un nouvel export GMAO complet (sans passer par l'API).

    python scripts/09_predire.py --export data/raw/FaitOT.xlsx --date 2025-11-30 --top 50 --sortie reports/alertes.csv

L'export est typé et contrôlé comme à l'entraînement (SchemaError si une colonne manque), les variables sont calculées
à la date de coupure, puis le modèle livré (`models/modele_final_combine.joblib`) donne la probabilité de panne
corrective dans les 30 jours. Sans --date : dernier mois clos de l'export.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import joblib
import pandas as pd

from settings.params import MODELS_DIR
from src.features.en_ligne import lire_export, variables_a_la_date
from src.models import interpret
from src.utils.logger import logger

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--export", required=True, help="export complet des OT (xlsx, csv ou parquet)")
    ap.add_argument("--date", default=None, help="date de coupure AAAA-MM-JJ (défaut : dernier mois clos)")
    ap.add_argument("--top", type=int, default=50, help="nombre d'équipements à lister")
    ap.add_argument("--modele", default=str(MODELS_DIR / "modele_final_combine.joblib"))
    ap.add_argument("--sortie", default=None, help="fichier csv de sortie (sinon affichage)")
    ap.add_argument("--sans-explication", action="store_true")
    a = ap.parse_args()

    livrable = joblib.load(a.modele)
    modele, seuil = livrable["modele"], livrable["seuil"]
    variables, infos = variables_a_la_date(lire_export(a.export), a.date)
    for avis in infos["avertissements"]:
        logger.warning(avis)
    if variables.empty:
        sys.exit("aucun équipement à classer")
    p = modele.predict_proba(variables)
    variables = variables.assign(probabilite=p, alerte=p >= seuil).sort_values("probabilite", ascending=False)
    haut = variables.head(a.top)
    sortie = haut[["codeEquipement", "familleEquipement", "probabilite", "alerte"]].copy()
    if not a.sans_explication:
        contrib, _ = interpret.contributions(modele, haut)
        sortie["explication"] = [interpret.explication(contrib.loc[i], haut.loc[i]) for i in haut.index]
    logger.info(f"{infos['n_equipements']:,} équipements classés au {infos['date_coupure']:%d/%m/%Y} ; "
                f"{int(variables['alerte'].sum()):,} alertes (seuil {seuil:.3f})")
    if a.sortie:
        Path(a.sortie).parent.mkdir(parents=True, exist_ok=True)
        sortie.to_csv(a.sortie, index=False, encoding="utf-8-sig")
        logger.info(f"écrit : {a.sortie}")
    else:
        with pd.option_context("display.width", 250, "display.max_colwidth", 120):
            print(sortie.to_string(index=False))
