"""Catalogue v2 : chaque modèle est un pipeline (prétraitement ajusté sur l'entraînement + algorithme) qui reçoit
le tableau de variables brut. Même variables, mêmes données, mêmes critères pour tous (comparaison équitable).

  - linéaire : log1p des variables asymétriques, manquants -> médiane + indicateur, standardisation, one-hot ;
  - forêt / Extra-Trees / XGBoost : manquants -> -1, catégories en entiers (modalités rares regroupées) ;
  - LightGBM : manquants natifs, catégories natives.
"""
from lightgbm import LGBMClassifier
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier, StackingClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from settings.params import RANDOM_STATE
from src.models.jeux import Pretraitement
from src.models.selection import CATEGORIES, PARAMS_LGBM, separer

N_JOBS = 3


def _pipe(features, mode, algo):
    num, cat = separer(features)
    return Pipeline([("prep", Pretraitement(num, cat, mode)), ("algo", algo)])


def lightgbm(features, **kw):
    p = {**PARAMS_LGBM, **kw}
    return _pipe(features, "gbm", LGBMClassifier(random_state=RANDOM_STATE, n_jobs=N_JOBS, verbose=-1, **p))


def logistique(features, C=0.3):
    return _pipe(features, "lineaire", LogisticRegression(C=C, max_iter=500, random_state=RANDOM_STATE))


def foret(features, **kw):
    p = dict(n_estimators=80, min_samples_leaf=40, max_features=0.3, max_depth=16)
    p.update(kw)
    return _pipe(features, "ordinal", RandomForestClassifier(n_jobs=N_JOBS, random_state=RANDOM_STATE, **p))


def extra_trees(features):
    return _pipe(features, "ordinal", ExtraTreesClassifier(n_estimators=80, min_samples_leaf=40, max_features=0.4, max_depth=16,
                                                           n_jobs=N_JOBS, random_state=RANDOM_STATE))


def xgboost(features, **kw):
    p = dict(n_estimators=250, learning_rate=0.06, max_depth=6, subsample=0.8, colsample_bytree=0.7,
             min_child_weight=20, tree_method="hist")
    p.update(kw)
    return _pipe(features, "ordinal", XGBClassifier(random_state=RANDOM_STATE, n_jobs=N_JOBS, verbosity=0, **p))


def vote(features, params_lgbm=None):
    """Vote doux : moyenne des probabilités de trois familles très différentes."""
    return VotingClassifier([("logistique", logistique(features)), ("foret", foret(features)),
                             ("lightgbm", lightgbm(features, **(params_lgbm or {})))], voting="soft")


def stacking(features, params_lgbm=None):
    """Stacking : une régression logistique apprend à combiner les probabilités (validation croisée interne)."""
    return StackingClassifier([("foret", foret(features)), ("lightgbm", lightgbm(features, **(params_lgbm or {}))),
                               ("xgboost", xgboost(features))],
                              final_estimator=LogisticRegression(max_iter=500), stack_method="predict_proba", cv=3)


def catalogue(features, params_lgbm=None):
    """nom -> (modèle non entraîné, famille)."""
    return {
        "Référence (taux moyen)": (DummyClassifier(strategy="prior"), "référence"),
        "Régression logistique": (logistique(features), "linéaire"),
        "Forêt aléatoire": (foret(features), "arbres"),
        "Extra-Trees": (extra_trees(features), "arbres"),
        "LightGBM": (lightgbm(features, **(params_lgbm or {})), "boosting"),
        "XGBoost": (xgboost(features), "boosting"),
        "Vote (logistique + forêt + LightGBM)": (vote(features, params_lgbm), "combinaison"),
        "Stacking (forêt + LightGBM + XGBoost)": (stacking(features, params_lgbm), "combinaison"),
    }
