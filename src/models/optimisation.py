"""Réglage des hyperparamètres avec Optuna, sur la VALIDATION GLISSANTE (3 fenêtres de la fin de
l'entraînement), jamais sur la vraie validation : celle-ci reste intacte pour comparer les modèles.
Critère à maximiser : C-index MOYEN des 3 fenêtres (un réglage bon sur une seule période ne suffit pas).
"""
import numpy as np

from settings.params import DUREE, EVENEMENT, FEATURES_CAT, MIN_EFFECTIF_CATEGORIE
from src.features.selection import echantillon
from src.models.evaluation import c_index
from src.models.preparation import Preparation
from src.models.survie import ModeleCox, ModeleXGBSurvie


def preparer_fenetres(fenetres, variables, mode, max_lignes, graine):
    """Pour chaque fenêtre : échantillon d'apprentissage, préparation apprise dessus, matrices X."""
    num = [v for v in variables if v not in FEATURES_CAT]
    cat = [v for v in variables if v in FEATURES_CAT]
    out = []
    for f in fenetres:
        app = echantillon(f["app"], max_lignes, graine)
        prep = Preparation(num, cat, mode, MIN_EFFECTIF_CATEGORIE).fit(app)
        out.append({"app": app, "X_app": prep.transform(app), "eva": f["eva"], "X_eva": prep.transform(f["eva"])})
    return out


def objectif_cox(fenetres_prep, graine=42):
    """Un seul hyperparamètre : la force de la pénalité L2 (évite des coefficients trop grands)."""
    def objectif(essai):
        penalizer = essai.suggest_float("penalizer", 1e-4, 1.0, log=True)
        scores = []
        for f in fenetres_prep:
            m = ModeleCox(penalizer, None, graine).fit(f["X_app"], f["app"][DUREE], f["app"][EVENEMENT])
            scores.append(c_index(f["app"], f["eva"], m.score(f["X_eva"])))
        essai.set_user_attr("c_index_fenetres", scores)
        return float(np.mean(scores))
    return objectif


def objectif_xgb(fenetres_prep, graine=42):
    """Profondeur, vitesse d'apprentissage, taille minimale des feuilles, échantillonnage, régularisation.
    Le nombre d'arbres est choisi par arrêt anticipé sur chaque fenêtre ; on garde la moyenne.
    subsample et colsample_bytree restent < 1 pour que la moyenne de graines du modèle final ait un sens."""
    def objectif(essai):
        params = {
            "max_depth": essai.suggest_int("max_depth", 3, 8),
            "learning_rate": essai.suggest_float("learning_rate", 0.02, 0.3, log=True),
            "min_child_weight": essai.suggest_float("min_child_weight", 1.0, 100.0, log=True),
            "subsample": essai.suggest_float("subsample", 0.6, 0.9),
            "colsample_bytree": essai.suggest_float("colsample_bytree", 0.6, 0.9),
            "reg_lambda": essai.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
        }
        scores, arbres = [], []
        for f in fenetres_prep:
            m = ModeleXGBSurvie(params, n_arbres=1000, graine=graine).fit(
                f["X_app"], f["app"][DUREE], f["app"][EVENEMENT],
                X_arret=f["X_eva"], duree_arret=f["eva"][DUREE], evenement_arret=f["eva"][EVENEMENT], arret=50)
            scores.append(c_index(f["app"], f["eva"], m.score(f["X_eva"])))
            arbres.append(m.n_arbres_)
        essai.set_user_attr("n_arbres", int(np.mean(arbres)))
        essai.set_user_attr("c_index_fenetres", scores)
        return float(np.mean(scores))
    return objectif
