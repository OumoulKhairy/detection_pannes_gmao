"""Modèles de survie : du plus simple au plus puissant.

Tous les modèles ont la même interface, utilisée par l'évaluation et par le prédicteur de l'API :
    modele.fit(X, duree, evenement)
    modele.score(X)              -> score de risque (plus grand = panne plus probable, plus tôt)
    modele.survie(X, horizons)   -> S(h) = probabilité d'être encore sans panne après h jours

Pour Cox et XGBoost, la courbe de chaque équipement s'obtient par la méthode de Breslow :
    S(h | x) = exp(-H0(h) * score(x))
où H0 est le "risque cumulé de base", estimé sur l'entraînement.
"""
import numpy as np
import pandas as pd

from settings.params import H_MAX


def breslow(duree, evenement, score, h_max=H_MAX):
    """Risque cumulé de base H0(t) pour t = 0..h_max (estimateur de Breslow).
    À chaque jour t : pannes du jour / somme des scores des équipements encore suivis ce jour-là."""
    duree = np.asarray(duree, dtype=int)
    evenement = np.asarray(evenement, dtype=int)
    score = np.asarray(score, dtype=float)
    pannes = np.bincount(duree[evenement == 1], minlength=h_max + 1)[: h_max + 1]
    somme_scores = np.bincount(duree, weights=score, minlength=h_max + 2)
    a_risque = somme_scores[::-1].cumsum()[::-1][: h_max + 1]     # somme des scores avec duree >= t
    increments = np.divide(pannes, a_risque, out=np.zeros(h_max + 1), where=a_risque > 0)
    increments[0] = 0.0
    return increments.cumsum()


def _verifier_horizons(horizons, h_max=H_MAX):
    horizons = np.atleast_1d(np.asarray(horizons, dtype=int))
    if horizons.min() < 1 or horizons.max() > h_max:
        raise ValueError(f"horizon hors limites : il doit être entre 1 et {h_max} jours")
    return horizons


class ModeleKaplanMeier:
    """Référence sans variables : la même courbe de survie pour tous les équipements."""
    nom = "Kaplan-Meier"

    def fit(self, X, duree, evenement):
        self.H0_ = breslow(duree, evenement, np.ones(len(duree)))   # Nelson-Aalen, proche de Kaplan-Meier
        return self

    def score(self, X):
        return np.ones(len(X))

    def survie(self, X, horizons):
        h = _verifier_horizons(horizons)
        return np.tile(np.exp(-self.H0_[h]), (len(X), 1))


class RegleNombrePannes:
    """Règle métier simple : classer les équipements par nombre de pannes sur 365 jours
    (puis sur 90 jours pour départager). Donne un classement, pas des probabilités."""
    nom = "Règle n_corr_365j"

    def fit(self, X, duree, evenement):
        return self

    def score(self, X):
        return X["n_corr_365j"].to_numpy(float) + X["n_corr_90j"].to_numpy(float) / 1000

    def survie(self, X, horizons):
        raise NotImplementedError("une règle de classement ne donne pas de probabilités")


class ModeleCox:
    """Modèle de Cox à risques proportionnels (lifelines), avec pénalité L2.
    score(x) = exp(somme des coefficients x variables) : un coefficient > 0 augmente le risque."""
    nom = "Cox"

    def __init__(self, penalizer=0.01, max_lignes=None, graine=42):
        self.penalizer, self.max_lignes, self.graine = penalizer, max_lignes, graine

    def fit(self, X, duree, evenement):
        """Si max_lignes est donné et dépassé, apprend sur un échantillon aléatoire de max_lignes lignes."""
        from lifelines import CoxPHFitter
        X = X.reset_index(drop=True)
        duree, evenement = np.asarray(duree), np.asarray(evenement)
        if self.max_lignes and len(X) > self.max_lignes:
            idx = np.sort(np.random.default_rng(self.graine).choice(len(X), self.max_lignes, replace=False))
            X, duree, evenement = X.iloc[idx].reset_index(drop=True), duree[idx], evenement[idx]
        self.lignes_apprentissage_ = len(X)
        df = X.copy()
        df["_duree"], df["_evenement"] = duree, evenement
        cph = CoxPHFitter(penalizer=self.penalizer)
        cph.fit(df, "_duree", "_evenement")
        del df
        self.coef_ = cph.params_.copy()
        self.resume_ = cph.summary[["coef", "exp(coef)", "p"]].copy()   # gardé pour l'analyse, pas l'objet lifelines
        self.colonnes_ = list(X.columns)
        self.H0_ = breslow(duree, evenement, self.score(X))
        return self

    def score(self, X):
        return np.exp(X[self.colonnes_].to_numpy(float) @ self.coef_.to_numpy())

    def survie(self, X, horizons):
        h = _verifier_horizons(horizons)
        return np.exp(-np.outer(self.score(X), self.H0_[h]))


class ModeleXGBSurvie:
    """XGBoost avec l'objectif de Cox (survival:cox) : des arbres à la place de la somme linéaire.
    Gère les catégories et les relations non linéaires ; la redondance entre variables ne le gêne pas."""
    nom = "XGBoost survie"

    PAR_DEFAUT = {"max_depth": 6, "learning_rate": 0.1, "min_child_weight": 1.0,
                  "subsample": 1.0, "colsample_bytree": 1.0, "reg_lambda": 1.0}

    def __init__(self, params=None, n_arbres=300, graine=42):
        self.params = {**self.PAR_DEFAUT, **(params or {})}
        self.n_arbres, self.graine = n_arbres, graine

    def _matrice(self, X, duree=None, evenement=None):
        import xgboost as xgb
        label = None
        if duree is not None:          # convention XGBoost : durée négative = ligne censurée
            label = np.where(np.asarray(evenement) == 1, np.asarray(duree), -np.asarray(duree)).astype(float)
        return xgb.DMatrix(X, label=label, enable_categorical=True)

    def fit(self, X, duree, evenement, X_arret=None, duree_arret=None, evenement_arret=None, arret=None):
        """arret = nombre de tours sans amélioration sur (X_arret, ...) avant d'arrêter (early stopping)."""
        import xgboost as xgb
        params = {**self.params, "objective": "survival:cox", "eval_metric": "cox-nloglik",
                  "tree_method": "hist", "seed": self.graine, "verbosity": 0}
        dtrain = self._matrice(X, duree, evenement)
        options = {}
        if arret:
            options = {"evals": [(self._matrice(X_arret, duree_arret, evenement_arret), "arret")],
                       "early_stopping_rounds": arret, "verbose_eval": False}
        self.booster_ = xgb.train(params, dtrain, num_boost_round=self.n_arbres, **options)
        self.n_arbres_ = self.booster_.best_iteration + 1 if arret else self.n_arbres
        self.colonnes_ = list(X.columns)
        self.H0_ = breslow(duree, evenement, self.score(X))
        return self

    def score(self, X):
        return self.booster_.predict(self._matrice(X[self.colonnes_]), iteration_range=(0, self.n_arbres_))

    def contributions(self, X):
        """Contribution de chaque variable au log(score) : valeurs SHAP exactes des arbres (TreeSHAP natif)."""
        c = self.booster_.predict(self._matrice(X[self.colonnes_]), pred_contribs=True, iteration_range=(0, self.n_arbres_))
        return pd.DataFrame(c, columns=self.colonnes_ + ["biais"], index=X.index)

    def survie(self, X, horizons):
        h = _verifier_horizons(horizons)
        return np.exp(-np.outer(self.score(X), self.H0_[h]))


class ModeleRSF:
    """Random Survival Forest (scikit-survival) : une forêt d'arbres de survie. Chaque arbre donne une courbe
    de survie dans chaque feuille ; la forêt fait la moyenne. Elle garde ses données d'apprentissage dans
    les feuilles : on l'entraîne sur un échantillon (max_lignes) pour tenir en mémoire."""
    nom = "Random Survival Forest"

    def __init__(self, n_arbres=100, min_feuille=200, max_lignes=100_000, graine=42):
        self.n_arbres, self.min_feuille, self.max_lignes, self.graine = n_arbres, min_feuille, max_lignes, graine

    def fit(self, X, duree, evenement):
        from sksurv.ensemble import RandomSurvivalForest
        from sksurv.util import Surv
        X = X.reset_index(drop=True)
        duree, evenement = np.asarray(duree), np.asarray(evenement)
        if self.max_lignes and len(X) > self.max_lignes:
            idx = np.sort(np.random.default_rng(self.graine).choice(len(X), self.max_lignes, replace=False))
            X, duree, evenement = X.iloc[idx].reset_index(drop=True), duree[idx], evenement[idx]
        self.lignes_apprentissage_ = len(X)
        self.foret_ = RandomSurvivalForest(n_estimators=self.n_arbres, min_samples_leaf=self.min_feuille,
                                           max_features="sqrt", n_jobs=2, random_state=self.graine)   # 2 processus : -1 copie les données sur tous les cœurs et sature la mémoire
        self.foret_.fit(X.to_numpy(float), Surv.from_arrays(evenement.astype(bool), duree.astype(float)))
        self.colonnes_ = list(X.columns)
        return self

    def _par_paquets(self, X, f, taille=20_000):
        X = X[self.colonnes_].to_numpy(float)
        return np.concatenate([f(X[i:i + taille]) for i in range(0, len(X), taille)], axis=0)

    def score(self, X):
        return self._par_paquets(X, self.foret_.predict)

    def survie(self, X, horizons):
        h = _verifier_horizons(horizons)
        temps = self.foret_.unique_times_
        idx = np.searchsorted(temps, h, side="right") - 1          # dernier temps d'événement <= h

        def courbe(Xp):
            S = self.foret_.predict_survival_function(Xp, return_array=True)
            return np.where(idx >= 0, S[:, np.clip(idx, 0, None)], 1.0)
        return self._par_paquets(X, courbe)


class ModeleXGBMoyenne:
    """XGBoost survie moyenné sur plusieurs graines : n modèles appris avec des graines différentes
    (sous-échantillonnage des lignes et des variables différent), puis moyenne de leurs scores en échelle
    log (moyenne des "marges"). Le modèle reste à risques proportionnels : S(h | x) = exp(-H0(h) * score(x)),
    avec H0 réestimé (Breslow) sur le score moyen. Plus stable qu'un seul modèle."""
    nom = "XGBoost survie (moyenne de graines)"

    def __init__(self, params=None, n_arbres=300, graines=(0, 1, 2, 3, 4)):
        self.params, self.n_arbres, self.graines = params or {}, n_arbres, list(graines)

    def fit(self, X, duree, evenement):
        self.modeles_ = [ModeleXGBSurvie(self.params, self.n_arbres, g).fit(X, duree, evenement)
                         for g in self.graines]
        self.colonnes_ = list(X.columns)
        self.H0_ = breslow(duree, evenement, self.score(X))
        return self

    def score(self, X):
        return np.exp(np.mean([np.log(m.score(X)) for m in self.modeles_], axis=0))

    def survie(self, X, horizons):
        h = _verifier_horizons(horizons)
        return np.exp(-np.outer(self.score(X), self.H0_[h]))

    def contributions(self, X):
        """Contribution de chaque variable au score (en échelle log), moyenne des graines.
        Ce sont les valeurs SHAP exactes des arbres (TreeSHAP natif de XGBoost) : pour chaque ligne,
        biais + somme des contributions = log(score). Renvoie un DataFrame (colonnes : variables + 'biais')."""
        import xgboost as xgb
        d = xgb.DMatrix(X[self.colonnes_], enable_categorical=True)
        c = np.mean([m.booster_.predict(d, pred_contribs=True, iteration_range=(0, m.n_arbres_))
                     for m in self.modeles_], axis=0)
        return pd.DataFrame(c, columns=self.colonnes_ + ["biais"], index=X.index)


# ----------------------------------------------------------------------------
# Recalibration du niveau du risque de base (modèles à risques proportionnels)
# ----------------------------------------------------------------------------
def facteur_niveau(modele, X, duree, evenement):
    """Facteur c tel que le nombre de pannes attendu égale le nombre observé sur (X, duree, evenement) :
        c = pannes observées / somme des risques cumulés prédits sur la durée suivie de chaque ligne.
    La FORME de H0 (comment le risque monte avec h) reste celle apprise sur toute la période ; seul son
    NIVEAU est ajusté (H0 x c). h reste libre de 1 à 365 jours."""
    duree = np.clip(np.asarray(duree, dtype=int), 0, len(modele.H0_) - 1)
    attendu = (modele.score(X) * modele.H0_[duree]).sum()
    return float(np.sum(evenement) / attendu)


def recalibrer(modele, facteur):
    """Multiplie le risque de base du modèle par facteur (garde l'original dans H0_brut_)."""
    if not hasattr(modele, "H0_brut_"):
        modele.H0_brut_ = modele.H0_.copy()
    modele.H0_ = modele.H0_brut_ * facteur
    modele.facteur_niveau_ = facteur
    return modele
