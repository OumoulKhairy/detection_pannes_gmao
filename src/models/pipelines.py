"""Catalogue des modèles comparés : un modèle = un pipeline scikit-learn complet (prétraitement + algorithme).

Principe : chaque pipeline reçoit le tableau avec TOUTES les variables et choisit lui-même les siennes.
  - modèles linéaires et réseau de neurones : FEATURES_LINEAR (sans variables redondantes),
    numériques standardisées, catégories en one-hot ;
  - modèles à arbres : FEATURES_ALL, catégories codées en entiers (les arbres n'ont pas besoin d'échelle).
Cela permet de combiner des modèles de familles différentes (vote, stacking) sans code spécial.
"""
import numpy as np
from lightgbm import LGBMClassifier
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier,
                              StackingClassifier, VotingClassifier)
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from settings.params import FEATURES_ALL, FEATURES_CAT, FEATURES_LINEAR, FEATURES_NUM, RANDOM_STATE


class RegressionLineaireClassifieur(BaseEstimator, ClassifierMixin):
    """Régression linéaire (moindres carrés) sur la cible 0/1, utilisée comme score.
    Le score est ramené entre 0 et 1 ; le seuil de décision est choisi ensuite sur la validation."""

    def fit(self, X, y):
        self.classes_ = np.array([0, 1])
        self.modele_ = LinearRegression().fit(X, y)
        return self

    def predict_proba(self, X):
        p = np.clip(self.modele_.predict(X), 0.0, 1.0)
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


def variables_lineaires():
    """(numériques, catégorielles) des modèles linéaires."""
    return [f for f in FEATURES_LINEAR if f in FEATURES_NUM], [f for f in FEATURES_LINEAR if f in FEATURES_CAT]


def prep_lineaire():
    """Standardise les numériques et met les catégories en one-hot (catégories rares regroupées)."""
    num, cat = variables_lineaires()
    return ColumnTransformer([
        ("num", StandardScaler(), num),
        ("cat", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=200, sparse_output=False), cat),
    ], remainder="drop")


def prep_arbres():
    """Numériques inchangées, catégories codées en entiers (inconnue ou manquante = -1)."""
    return ColumnTransformer([
        ("num", "passthrough", FEATURES_NUM),
        ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1,
                               encoded_missing_value=-1), FEATURES_CAT),
    ], remainder="drop")


def _pipe(prep, algo):
    return Pipeline([("prep", prep), ("algo", algo)])


def _regression_logistique(**kw):
    return _pipe(prep_lineaire(), LogisticRegression(max_iter=1000, random_state=RANDOM_STATE, **kw))


def _foret(**kw):
    p = dict(n_estimators=300, min_samples_leaf=20)
    p.update(kw)
    return _pipe(prep_arbres(), RandomForestClassifier(n_jobs=-1, random_state=RANDOM_STATE, **p))


def _lightgbm(**kw):
    p = dict(n_estimators=300, learning_rate=0.05, num_leaves=31, subsample=0.8, subsample_freq=1,
             colsample_bytree=0.8)
    p.update(kw)
    return _pipe(prep_arbres(), LGBMClassifier(random_state=RANDOM_STATE, verbose=-1, n_jobs=-1, **p))


def _hist_gb(**kw):
    return _pipe(prep_arbres(), HistGradientBoostingClassifier(random_state=RANDOM_STATE, **kw))


def _xgboost(**kw):
    p = dict(n_estimators=300, learning_rate=0.05, max_depth=6, subsample=0.8, colsample_bytree=0.8)
    p.update(kw)
    return _pipe(prep_arbres(), XGBClassifier(random_state=RANDOM_STATE, n_jobs=-1, verbosity=0, **p))


def _vote():
    """Vote doux : moyenne des probabilités de trois familles très différentes."""
    return VotingClassifier([("logistique", _regression_logistique()), ("foret", _foret()),
                             ("lightgbm", _lightgbm())], voting="soft")


def _stacking():
    """Stacking : une régression logistique apprend à combiner les probabilités (validation croisée interne)."""
    return StackingClassifier([("foret", _foret()), ("lightgbm", _lightgbm()), ("xgboost", _xgboost())],
                              final_estimator=LogisticRegression(max_iter=1000), stack_method="predict_proba",
                              cv=3, n_jobs=1)


# nom -> (fabrique, famille, variables utilisées)
MODELES = {
    "Référence (taux moyen)":       (lambda: DummyClassifier(strategy="prior"), "référence", []),
    "Régression linéaire":          (lambda: _pipe(prep_lineaire(), RegressionLineaireClassifieur()), "linéaire", FEATURES_LINEAR),
    "Régression logistique":        (_regression_logistique, "linéaire", FEATURES_LINEAR),
    "Arbre de décision":            (lambda: _pipe(prep_arbres(), DecisionTreeClassifier(
                                        max_depth=8, min_samples_leaf=50, random_state=RANDOM_STATE)), "arbre", FEATURES_ALL),
    "Forêt aléatoire":              (_foret, "arbres (bagging)", FEATURES_ALL),
    "Extra-Trees":                  (lambda: _pipe(prep_arbres(), ExtraTreesClassifier(
                                        n_estimators=300, min_samples_leaf=20, n_jobs=-1, random_state=RANDOM_STATE)),
                                     "arbres (bagging)", FEATURES_ALL),
    "Gradient boosting (sklearn)":  (_hist_gb, "boosting", FEATURES_ALL),
    "LightGBM":                     (_lightgbm, "boosting", FEATURES_ALL),
    "XGBoost":                      (_xgboost, "boosting", FEATURES_ALL),
    "Réseau de neurones (MLP)":     (lambda: _pipe(prep_lineaire(), MLPClassifier(
                                        hidden_layer_sizes=(64, 32), early_stopping=True, max_iter=200,
                                        random_state=RANDOM_STATE)), "réseau de neurones", FEATURES_LINEAR),
    "Vote (logistique + forêt + LightGBM)": (_vote, "ensemble", FEATURES_ALL),
    "Stacking (forêt + LightGBM + XGBoost)": (_stacking, "ensemble", FEATURES_ALL),
}

FABRIQUES_REGLABLES = {"Régression logistique": _regression_logistique, "Forêt aléatoire": _foret,
                       "Gradient boosting (sklearn)": _hist_gb, "LightGBM": _lightgbm, "XGBoost": _xgboost}


def creer_modele(nom):
    """Nouveau modèle (non entraîné) du catalogue."""
    return MODELES[nom][0]()


def variables_du_modele(nom):
    """Variables d'un modèle ; un modèle « X (optimisé) » utilise celles de « X »."""
    base = nom.replace(" (optimisé)", "")
    return list(MODELES[base][2]) if base in MODELES else list(FEATURES_ALL)
