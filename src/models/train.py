"""Entraînement suivi par MLflow : un modèle = un « run » avec ses paramètres, variables, métriques et graphiques.

Protocole (identique pour tous les modèles, donc comparable) :
  1. entraînement sur `train` ;
  2. seuil de décision choisi sur `val` (maximise le F1) ;
  3. métriques calculées sur train et val avec ce seuil ;
  4. le test n'est évalué que pour les modèles finalistes (`evaluer_test`), jamais pour choisir.
"""
import time

import joblib
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import pandas as pd

from settings.params import (FEATURES_ALL, HORIZON_MODELE, MLFLOW_ARTIFACTS, MLFLOW_EXPERIENCE, MLFLOW_MODELE_FINAL,
                             MLFLOW_URI, MODELS_DIR)
from src.models.evaluate import choisir_seuil, metriques, probabilites, tracer_confusion, tracer_roc_pr
from src.models.pipelines import creer_modele, variables_du_modele
from src.utils.logger import logger


def configurer_mlflow(experience=MLFLOW_EXPERIENCE):
    """Branche MLflow sur la base locale du projet et sélectionne l'expérience (créée si besoin)."""
    mlflow.set_tracking_uri(MLFLOW_URI)
    if mlflow.get_experiment_by_name(experience) is None:
        mlflow.create_experiment(experience, artifact_location=MLFLOW_ARTIFACTS.as_uri())
    mlflow.set_experiment(experience)


def _exemple(jeux, cols):
    """5 lignes d'exemple pour MLflow (catégories en texte pour que la signature du modèle soit déduite)."""
    ex = jeux["val"][cols].head(5).copy()
    return ex.astype({c: "object" for c in ex.columns if str(ex[c].dtype) == "category"})


def _parametres(modele):
    """Hyperparamètres du modèle sous forme de dictionnaire simple pour MLflow."""
    p = modele.get_params(deep=True) if hasattr(modele, "get_params") else {}
    return {k: str(v)[:250] for k, v in p.items() if not hasattr(v, "fit") and "__" in k and "memory" not in k}


def entrainer_et_suivre(nom, jeux, modele=None, phase="comparaison", params_extra=None, tags=None,
                        enregistrer_modele=False, parent=False):
    """Entraîne `modele` (ou celui du catalogue appelé `nom`) et enregistre le run MLflow.
    Renvoie (modèle entraîné, seuil, métriques par ensemble, probabilités par ensemble)."""
    modele = modele if modele is not None else creer_modele(nom)
    variables = variables_du_modele(nom) or FEATURES_ALL
    cols = FEATURES_ALL
    t0 = time.time()
    with mlflow.start_run(run_name=nom, nested=parent):
        modele.fit(jeux["train"][cols], jeux["train"]["y"])
        duree = time.time() - t0
        probas = {k: probabilites(modele, jeux[k][cols]) for k in ["train", "val"]}
        seuil = choisir_seuil(jeux["val"]["y"], probas["val"])
        res = {k: metriques(jeux[k]["y"], probas[k], seuil) for k in probas}

        mlflow.set_tags({"phase": phase, "horizon_jours": str(HORIZON_MODELE), **(tags or {})})
        mlflow.log_param("modele", nom)
        mlflow.log_param("variables", ", ".join(variables) if variables else "aucune")
        mlflow.log_param("n_variables", len(variables))
        mlflow.log_params({**_parametres(modele), **(params_extra or {})})
        mlflow.log_param("n_lignes_train", len(jeux["train"]))
        for ens, m in res.items():
            mlflow.log_metrics({f"{ens}_{k}": float(v) for k, v in m.items()})
        mlflow.log_metric("duree_entrainement_s", duree)
        mlflow.log_figure(tracer_confusion(jeux["val"]["y"], probas["val"], seuil, f"{nom} : validation"),
                          "confusion_validation.png")
        if enregistrer_modele:
            mlflow.sklearn.log_model(modele, name="model", serialization_format="cloudpickle",
                                     input_example=_exemple(jeux, cols))
        plt.close("all")
    logger.info(f"{nom:42s} | val F1={res['val']['f1']:.4f}  AUC={res['val']['roc_auc']:.4f} | {duree:5.0f}s")
    return modele, seuil, res, probas


def comparer_modeles(noms, jeux, phase="comparaison"):
    """Entraîne et suit tous les modèles `noms`. Renvoie (tableau de résultats, modèles, seuils)."""
    lignes, modeles, seuils = [], {}, {}
    for nom in noms:
        modele, seuil, res, _ = entrainer_et_suivre(nom, jeux, phase=phase)
        modeles[nom], seuils[nom] = modele, seuil
        ligne = {"modèle": nom, "seuil": seuil}
        for ens in ["train", "val"]:
            ligne.update({f"{ens}_{k}": res[ens][k] for k in ["f1", "accuracy", "precision", "recall", "roc_auc"]})
        ligne["val_pr_auc"], ligne["val_recall_top"] = res["val"]["pr_auc"], res["val"]["recall_top"]
        lignes.append(ligne)
    tab = pd.DataFrame(lignes).set_index("modèle").sort_values("val_f1", ascending=False)
    return tab, modeles, seuils


def evaluer_test(nom, modele, seuil, jeux, run_name=None, phase="test"):
    """Évalue un finaliste sur le test (seuil fixé sur la validation) et enregistre un run MLflow."""
    cols = FEATURES_ALL
    p = probabilites(modele, jeux["test"][cols])
    res = metriques(jeux["test"]["y"], p, seuil)
    with mlflow.start_run(run_name=run_name or f"{nom} (test)"):
        mlflow.set_tags({"phase": phase, "horizon_jours": str(HORIZON_MODELE)})
        mlflow.log_param("modele", nom)
        mlflow.log_metrics({f"test_{k}": float(v) for k, v in res.items()})
        mlflow.log_figure(tracer_confusion(jeux["test"]["y"], p, seuil, f"{nom} : test"), "confusion_test.png")
        mlflow.log_figure(tracer_roc_pr(jeux["test"]["y"], p, f"{nom} : test"), "roc_pr_test.png")
    plt.close("all")
    return res, p


def sauvegarder_champion(nom, modele, seuil, metriques_val, metriques_test, fichier=None):
    """Sauvegarde le modèle final (fichier joblib + registre MLflow avec l'alias « champion »)."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    fichier = fichier or MODELS_DIR / "modele_champion.joblib"
    paquet = {"modele": modele, "seuil": seuil, "nom": nom, "horizon_jours": HORIZON_MODELE,
              "variables": FEATURES_ALL, "metriques_val": metriques_val, "metriques_test": metriques_test}
    joblib.dump(paquet, fichier)
    with mlflow.start_run(run_name=f"champion : {nom}"):
        mlflow.set_tags({"phase": "champion", "horizon_jours": str(HORIZON_MODELE)})
        mlflow.log_param("modele", nom)
        mlflow.log_param("seuil", seuil)
        mlflow.log_metrics({f"val_{k}": float(v) for k, v in metriques_val.items()})
        mlflow.log_metrics({f"test_{k}": float(v) for k, v in metriques_test.items()})
        info = mlflow.sklearn.log_model(modele, name="model", serialization_format="cloudpickle",
                                       registered_model_name=MLFLOW_MODELE_FINAL)
    client = mlflow.MlflowClient()
    version = max(int(v.version) for v in client.search_model_versions(f"name='{MLFLOW_MODELE_FINAL}'"))
    client.set_registered_model_alias(MLFLOW_MODELE_FINAL, "champion", version)
    logger.info(f"Champion « {nom} » : {fichier.name} + registre MLflow {MLFLOW_MODELE_FINAL} v{version}")
    return fichier
