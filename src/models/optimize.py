"""Recherche d'hyperparamètres avec Optuna ; chaque essai est un « run » MLflow imbriqué dans un run parent.

Objectif de la recherche : F1 de la classe « panne » sur la VALIDATION, au meilleur seuil.
Le test n'est jamais utilisé ici.
"""
import mlflow
import optuna

from settings.params import FEATURES_ALL, N_ESSAIS_OPTUNA, RANDOM_STATE
from src.models.evaluate import choisir_seuil, metriques, probabilites
from src.models.pipelines import FABRIQUES_REGLABLES
from src.utils.logger import logger

optuna.logging.set_verbosity(optuna.logging.WARNING)


def hyperparametres(nom, trial):
    """Espace de recherche de chaque famille (les bornes sont volontairement raisonnables)."""
    if nom == "Régression logistique":
        return {"C": trial.suggest_float("C", 1e-3, 100.0, log=True)}
    if nom == "Forêt aléatoire":
        return {"n_estimators": trial.suggest_int("n_estimators", 100, 400),
                "max_depth": trial.suggest_int("max_depth", 6, 30),
                "min_samples_leaf": trial.suggest_int("min_samples_leaf", 5, 100, log=True),
                "max_features": trial.suggest_float("max_features", 0.3, 1.0)}
    if nom == "Gradient boosting (sklearn)":
        return {"learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
                "max_iter": trial.suggest_int("max_iter", 100, 500),
                "max_leaf_nodes": trial.suggest_int("max_leaf_nodes", 8, 64),
                "min_samples_leaf": trial.suggest_int("min_samples_leaf", 10, 200, log=True),
                "l2_regularization": trial.suggest_float("l2_regularization", 1e-3, 10.0, log=True)}
    if nom == "LightGBM":
        return {"n_estimators": trial.suggest_int("n_estimators", 100, 600),
                "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
                "num_leaves": trial.suggest_int("num_leaves", 8, 128, log=True),
                "min_child_samples": trial.suggest_int("min_child_samples", 10, 200, log=True),
                "subsample": trial.suggest_float("subsample", 0.5, 1.0),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
                "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True)}
    if nom == "XGBoost":
        return {"n_estimators": trial.suggest_int("n_estimators", 100, 600),
                "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
                "max_depth": trial.suggest_int("max_depth", 3, 10),
                "min_child_weight": trial.suggest_int("min_child_weight", 1, 20),
                "subsample": trial.suggest_float("subsample", 0.5, 1.0),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
                "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True)}
    raise ValueError(f"Pas d'espace de recherche pour « {nom} »")


def modeles_reglables():
    return list(FABRIQUES_REGLABLES)


def rechercher(nom, jeux, n_essais=N_ESSAIS_OPTUNA, random_state=RANDOM_STATE):
    """Optuna (TPE) sur le modèle `nom`. Renvoie (meilleurs hyperparamètres, étude Optuna).
    À appeler à l'intérieur d'un run MLflow parent : les essais s'y rangent en runs imbriqués."""
    fabrique = FABRIQUES_REGLABLES[nom]

    def objectif(trial):
        params = hyperparametres(nom, trial)
        modele = fabrique(**params)
        with mlflow.start_run(run_name=f"essai {trial.number}", nested=True):
            modele.fit(jeux["train"][FEATURES_ALL], jeux["train"]["y"])
            p = probabilites(modele, jeux["val"][FEATURES_ALL])
            m = metriques(jeux["val"]["y"], p, choisir_seuil(jeux["val"]["y"], p))
            mlflow.set_tag("phase", "optuna")
            mlflow.log_params(params)
            mlflow.log_metrics({"val_f1": m["f1"], "val_roc_auc": m["roc_auc"], "val_pr_auc": m["pr_auc"]})
        return m["f1"]

    etude = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=random_state))
    etude.optimize(objectif, n_trials=n_essais)
    logger.info(f"Optuna « {nom} » : meilleur F1 validation = {etude.best_value:.4f} après {n_essais} essais")
    return etude.best_params, etude


def fabriquer(nom, params):
    """Reconstruit le modèle `nom` avec les meilleurs hyperparamètres."""
    return FABRIQUES_REGLABLES[nom](**params)


def meilleure_famille(tableau):
    """Modèle réglable le mieux classé (F1 validation) dans le tableau de la comparaison.
    Si le gagnant est un ensemble (vote, stacking), on règle le meilleur de ses modèles simples."""
    for nom in tableau.index:                      # tableau trié du meilleur au moins bon
        if nom in FABRIQUES_REGLABLES:
            return nom
    raise ValueError("Aucun modèle réglable dans le tableau")
