"""Pipeline d'entraînement complet en ligne de commande (même chaîne que notebooks/02_modeling.ipynb).

    python scripts/train.py                 # horizon et réglages de settings/params.py
    python scripts/train.py --essais 10     # recherche Optuna plus courte
    python scripts/train.py --horizon 7     # autre horizon N

Étapes : données -> comparaison des modèles -> test du meilleur -> optimisation Optuna -> choix du champion
-> sauvegarde (models/, registre MLflow, reports/metrics.json). Tout est suivi dans MLflow.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import mlflow

from settings.params import HORIZON_MODELE, METRICS_JSON, N_ESSAIS_OPTUNA
from src.models.data import charger_jeux
from src.models.optimize import fabriquer, meilleure_famille, rechercher
from src.models.pipelines import MODELES
from src.models.train import (comparer_modeles, configurer_mlflow, entrainer_et_suivre, evaluer_test,
                              sauvegarder_champion)
from src.utils.logger import logger


def main(horizon, n_essais):
    configurer_mlflow()
    jeux = charger_jeux(horizon=horizon)

    # Phase 1 : comparaison de tous les modèles (choix sur la validation)
    tab, modeles, seuils = comparer_modeles(list(MODELES), jeux, phase="1-comparaison")
    meilleur = tab.index[0]
    res_base_test, _ = evaluer_test(meilleur, modeles[meilleur], seuils[meilleur], jeux,
                                    run_name=f"{meilleur} (test, phase 1)")

    # Phase 3 : optimisation des hyperparamètres de la meilleure famille réglable
    famille = meilleure_famille(tab)
    with mlflow.start_run(run_name=f"optuna : {famille}"):
        mlflow.set_tags({"phase": "3-optimisation", "famille": famille})
        params, etude = rechercher(famille, jeux, n_essais=n_essais)
        mlflow.log_params({f"meilleur_{k}": v for k, v in params.items()})
        mlflow.log_metric("meilleur_val_f1", etude.best_value)
    nom_opt = f"{famille} (optimisé)"
    modele_opt, seuil_opt, res_opt, _ = entrainer_et_suivre(nom_opt, jeux, modele=fabriquer(famille, params),
                                                            phase="3-optimisation", enregistrer_modele=True)
    res_opt_test, _ = evaluer_test(nom_opt, modele_opt, seuil_opt, jeux)

    # Phase 4 : le champion a le plus grand F1 de validation (règle fixée à l'avance)
    if res_opt["val"]["f1"] > tab.loc[meilleur, "val_f1"]:
        nom, modele, seuil, val, test = nom_opt, modele_opt, seuil_opt, res_opt["val"], res_opt_test
    else:
        val = {k: tab.loc[meilleur, f"val_{k}"] for k in ["f1", "accuracy", "precision", "recall", "roc_auc"]}
        nom, modele, seuil, test = meilleur, modeles[meilleur], seuils[meilleur], res_base_test
    sauvegarder_champion(nom, modele, seuil, val, test)

    METRICS_JSON.parent.mkdir(parents=True, exist_ok=True)
    METRICS_JSON.write_text(json.dumps({"champion": nom, "horizon_jours": horizon, "seuil": seuil,
                                        "val": {k: float(v) for k, v in val.items()},
                                        "test": {k: float(v) for k, v in test.items()}},
                                       indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info(f"Terminé. Champion : {nom} | F1 val {val['f1']:.4f} | F1 test {test['f1']:.4f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--horizon", type=int, default=HORIZON_MODELE, help="horizon N en jours")
    ap.add_argument("--essais", type=int, default=N_ESSAIS_OPTUNA, help="nombre d'essais Optuna")
    a = ap.parse_args()
    main(a.horizon, a.essais)
