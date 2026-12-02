"""Suivi des expériences avec MLflow (MLOps) : chaque modèle entraîné laisse une trace
(paramètres, métriques, étiquettes), consultable avec `mlflow ui --backend-store-uri sqlite:///mlflow.db`."""
import mlflow
import pandas as pd

from settings.params import EXPERIENCE_MLFLOW, MLFLOW_ARTEFACTS, MLFLOW_DB


def configurer_mlflow():
    mlflow.set_tracking_uri(f"sqlite:///{MLFLOW_DB.as_posix()}")
    if mlflow.get_experiment_by_name(EXPERIENCE_MLFLOW) is None:
        mlflow.create_experiment(EXPERIENCE_MLFLOW, artifact_location=MLFLOW_ARTEFACTS.as_uri())
    mlflow.set_experiment(EXPERIENCE_MLFLOW)
    return mlflow.get_tracking_uri()


def entrainer_evaluer(nom, modele, X_train, df_train, X_val, df_val, params, etiquettes, resultats):
    """Entraîne sur l'entraînement, évalue sur la validation, enregistre dans MLflow.
    Renvoie le modèle entraîné."""
    import time
    from settings.params import DUREE, EVENEMENT
    from src.models.evaluation import evaluer
    from src.utils.logger import logger
    t0 = time.time()
    modele.fit(X_train, df_train[DUREE], df_train[EVENEMENT])
    duree_fit = time.time() - t0
    m = evaluer(df_train, df_val, modele, X_val)
    enregistrer_run(nom, params, {**m, "duree_entrainement_s": duree_fit}, etiquettes, resultats)
    logger.info(f"{nom:24} | C-index = {m['c_index']:.4f} | AUC 30 j = {m['auc_30j']:.4f} | {duree_fit:.0f} s")
    return modele


def enregistrer_run(nom, params, metriques, etiquettes, resultats):
    """Enregistre un modèle dans MLflow et ajoute ses métriques au tableau de comparaison."""
    with mlflow.start_run(run_name=nom):
        mlflow.log_params({k: v for k, v in params.items()})
        mlflow.log_metrics({k: float(v) for k, v in metriques.items() if pd.notna(v)})
        mlflow.set_tags(etiquettes)
    resultats.append({"modele": nom, **etiquettes, **metriques})


class PredicteurMLflow(mlflow.pyfunc.PythonModel):
    """Enveloppe MLflow du prédicteur : entrée = tableau de variables, sortie = P(panne <= h) aux horizons."""

    def load_context(self, context):
        from src.models.predicteur import PredicteurPannes
        self.predicteur = PredicteurPannes.charger(context.artifacts["predicteur"])

    def predict(self, context, model_input: pd.DataFrame, params=None) -> pd.DataFrame:
        return self.predicteur.probabilites(model_input)


def exemple_entree(df, variables, n=5):
    """Exemple d'entrée enregistré avec le modèle : catégories en texte, nombres en décimaux
    (MLflow en déduit la description des colonnes attendues)."""
    ex = df[variables].head(n).copy()
    for col in ex.columns:
        ex[col] = ex[col].astype(float) if pd.api.types.is_numeric_dtype(ex[col]) else ex[col].astype(object).astype(str)
    return ex
