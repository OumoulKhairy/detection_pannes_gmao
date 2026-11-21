"""Étape S10 : optimisation des hyperparamètres de LightGBM (Optuna + MLflow), SANS regarder le test.

Objectif : PR-AUC moyenne sur 3 plis de validation temporels (plis 3, 4, 5), entraînement sur le passé de chaque pli.
Le pli 5 est le pli principal de validation : la sélection est donc faite sur plusieurs périodes, pas sur une seule.
Espace de recherche : paramètres du boosting + part de lignes sans panne gardées à l'entraînement (déséquilibre).

    python scripts/05_optuna.py [--essais 25]
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import mlflow
import numpy as np
import optuna
import pandas as pd
from sklearn.metrics import average_precision_score

from settings.params import MLFLOW_ARTIFACTS, MLFLOW_URI, RANDOM_STATE
from src.models import selection as S
from src.models.incertitude import bootstrap, difference_appariee, indices_bootstrap, seuil_f1
from src.models.jeux import PLIS, charger_snapshots, corriger_prior, decouper_pli
from src.utils.logger import logger
from src.utils.tableaux import ecrire

RACINE = Path(__file__).resolve().parents[1]
SORTIE = RACINE / "reports" / "tables"
PLIS_OPT = list(enumerate(PLIS))[2:]
optuna.logging.set_verbosity(optuna.logging.WARNING)


def espace(trial):
    return dict(
        n_estimators=trial.suggest_int("n_estimators", 100, 600),
        learning_rate=trial.suggest_float("learning_rate", 0.02, 0.15, log=True),
        num_leaves=trial.suggest_int("num_leaves", 8, 96, log=True),
        min_child_samples=trial.suggest_int("min_child_samples", 20, 400, log=True),
        subsample=trial.suggest_float("subsample", 0.5, 1.0),
        colsample_bytree=trial.suggest_float("colsample_bytree", 0.4, 1.0),
        reg_lambda=trial.suggest_float("reg_lambda", 1e-2, 30.0, log=True),
        reg_alpha=trial.suggest_float("reg_alpha", 1e-3, 3.0, log=True),
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--essais", type=int, default=25)
    ap.add_argument("--variables", default=str(SORTIE / "variables_retenues.json"))
    a = ap.parse_args()
    t0 = time.time()
    snap = charger_snapshots()
    variables = json.loads(Path(a.variables).read_text(encoding="utf-8"))["variables"]
    jeux = {i: decouper_pli(snap, pli) for i, pli in PLIS_OPT}

    mlflow.set_tracking_uri(MLFLOW_URI)
    if mlflow.get_experiment_by_name("gmao-features-optuna") is None:
        mlflow.create_experiment("gmao-features-optuna", artifact_location=MLFLOW_ARTIFACTS.as_uri())
    mlflow.set_experiment("gmao-features-optuna")

    def evaluer(params, taux_neg, jeux_=jeux):
        res = []
        for i, (tr, va) in jeux_.items():
            m = S.ajuster(S.echantillon_negatifs(tr, taux_neg), variables, params)
            res.append(average_precision_score(va["y"], S.predire(*m, va)))
        return res

    def objectif(trial):
        params = espace(trial)
        taux_neg = trial.suggest_categorical("taux_neg", [0.1, 0.25, 0.5])
        with mlflow.start_run(run_name=f"essai {trial.number}", nested=True):
            pr = evaluer(params, taux_neg)
            mlflow.log_params({**params, "taux_neg": taux_neg})
            mlflow.log_metrics({"pr_auc_moyenne_plis": float(np.mean(pr)), **{f"pr_auc_pli{i}": float(v) for (i, _), v in zip(PLIS_OPT, pr)}})
        trial.set_user_attr("pr_auc_plis", [float(v) for v in pr])
        return float(np.mean(pr))

    with mlflow.start_run(run_name="optuna LightGBM (validation, plis 3-5)"):
        mlflow.set_tags({"phase": "optimisation", "agent": "features"})
        etude = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE))
        # essai de départ : les réglages par défaut (pour mesurer le gain)
        etude.enqueue_trial({**{k: S.PARAMS_LGBM[k] for k in ["n_estimators", "learning_rate", "num_leaves", "min_child_samples",
                                                              "subsample", "colsample_bytree"]},
                             "reg_lambda": 1.0, "reg_alpha": 0.001, "taux_neg": 0.25})
        etude.optimize(objectif, n_trials=a.essais)
        mlflow.log_metric("meilleure_pr_auc_moyenne", etude.best_value)
        mlflow.log_params({f"meilleur_{k}": v for k, v in etude.best_params.items()})

    hist = pd.DataFrame([{"essai": t.number, "pr_auc_moyenne": t.value, **{f"pli{i}": v for (i, _), v in zip(PLIS_OPT, t.user_attrs["pr_auc_plis"])},
                          **t.params} for t in etude.trials])
    ecrire(hist, SORTIE / "optuna_historique.md", "Historique des essais Optuna (PR-AUC de validation, plis 3-5)")
    best = {k: v for k, v in etude.best_params.items() if k != "taux_neg"}
    best_taux = etude.best_params["taux_neg"]

    # gain par rapport au réglage par défaut (essai 0), sur le pli principal, avec bootstrap apparié
    tr, va = jeux[PLIS_OPT[-1][0]]
    idx = indices_bootstrap(va["codeEquipement"].values, B=100)
    pi = va["y"].mean()
    p0 = S.predire(*S.ajuster(S.echantillon_negatifs(tr, 0.25), variables), va)
    p1 = S.predire(*S.ajuster(S.echantillon_negatifs(tr, best_taux), variables, best), va)
    _, t0_ = bootstrap(va["y"].values, p0, seuil_f1(va["y"].values, p0), None, indices=idx)
    _, t1_ = bootstrap(va["y"].values, p1, seuil_f1(va["y"].values, p1), None, indices=idx)
    gain = difference_appariee(t1_, t0_).reset_index().rename(columns={"index": "métrique"})
    ecrire(gain, SORTIE / "optuna_gain_vs_defaut.md", "Gain du réglage optimisé sur le réglage par défaut (pli principal, bootstrap apparié)")
    (SORTIE / "meilleurs_hyperparametres.json").write_text(json.dumps(
        {"params": best, "taux_neg": best_taux, "pr_auc_moyenne_plis_optimise": etude.best_value,
         "pr_auc_moyenne_plis_defaut": etude.trials[0].value, "n_essais": len(etude.trials),
         "temps_min": (time.time() - t0) / 60}, indent=1), encoding="utf-8")
    logger.info(f"Optuna : défaut {etude.trials[0].value:.4f} -> optimisé {etude.best_value:.4f} en {(time.time() - t0) / 60:.1f} min")
