"""Jeux de données v2 : découpage temporel, rétro-test glissant, prétraitement ajusté sur l'entraînement seul.

Découpage (G1) : aucune ligne d'entraînement ou de validation n'a une période de suivi qui dépasse le 31/05/2025
(`y_connu` l'impose : un suivi incomplet est écarté). Le test personnel (coupures du 31/08 au 30/11/2025) n'est
lu qu'à la toute fin.
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from settings.params import DATA_PROCESSED, RANDOM_STATE

RARE, ABSENT = "_rare_", "_absent_"      # modalité rare ou inconnue / valeur manquante
FIN_OBS_MAX_TRAIN_VAL = pd.Timestamp("2025-05-31")

# découpage principal
COUPURES = {"train": ("2019-01-31", "2024-10-31"), "val": ("2024-11-30", "2025-04-30"),
            "test": ("2025-08-31", "2025-11-30")}
# rétro-test glissant : (fin d'entraînement, début de validation, fin de validation) ; le dernier pli = découpage principal
PLIS = [("2022-10-31", "2022-11-30", "2023-04-30"), ("2023-04-30", "2023-05-31", "2023-10-31"),
        ("2023-10-31", "2023-11-30", "2024-04-30"), ("2024-04-30", "2024-05-31", "2024-10-31"),
        ("2024-10-31", "2024-11-30", "2025-04-30")]


def charger_snapshots(chemin=None):
    return pd.read_parquet(chemin or DATA_PROCESSED / "snapshots_v2.parquet")


def selection(snap, debut, fin, premiere_coupure=None):
    """Équipements du réseau, étiquette connue, coupures entre debut et fin (bornes incluses)."""
    d = snap[(snap["date_coupure"] >= pd.Timestamp(premiere_coupure or debut)) &
             (snap["date_coupure"] <= pd.Timestamp(fin))]
    d = d[(~d["hors_perimetre"]) & d["y_connu"]]
    if pd.Timestamp(fin) < pd.Timestamp("2025-06-01"):
        assert (d["date_coupure"] + pd.Timedelta(days=30)).max() <= FIN_OBS_MAX_TRAIN_VAL, "suivi au-delà du 31/05/2025"
    return d.reset_index(drop=True)


def decouper(snap, debut_train="2019-01-31"):
    """Découpage principal : train / val / test."""
    return {"train": selection(snap, COUPURES["train"][0], COUPURES["train"][1], debut_train),
            "val": selection(snap, *COUPURES["val"]), "test": selection(snap, *COUPURES["test"])}


def decouper_pli(snap, pli, debut_train="2019-01-31"):
    fin_tr, d_val, f_val = pli
    return selection(snap, debut_train, fin_tr), selection(snap, d_val, f_val)


# ----------------------------------------------------------------------------
# Prétraitement (ajusté sur l'entraînement SEUL)
# ----------------------------------------------------------------------------
class Pretraitement(BaseEstimator, TransformerMixin):
    """Transforme le tableau de variables en matrice pour un modèle.

    mode = "gbm"       : numériques inchangées (NaN conservés), catégories pandas (modalités rares -> AUTRE) ;
    mode = "ordinal"   : comme gbm mais NaN -> -1 et catégories codées en entiers (forêts, Extra-Trees) ;
    mode = "lineaire"  : log1p des variables très asymétriques, NaN -> médiane + indicateur, standardisation,
                         catégories en one-hot (modalités rares -> AUTRE).
    Tout ce qui est « appris » (modalités fréquentes, médianes, moyennes, écarts-types, colonnes asymétriques)
    est calculé dans `fit` ; `transform` ne fait que l'appliquer (catégories inconnues -> AUTRE).
    """

    def __init__(self, num, cat, mode="gbm", rares_min=300):
        self.num, self.cat, self.mode, self.rares_min = num, cat, mode, rares_min

    def fit(self, X, y=None):
        self.modalites_ = {}
        for c in self.cat:
            vc = X[c].astype("object").value_counts()
            self.modalites_[c] = sorted(vc[vc >= self.rares_min].index.tolist())
        if self.mode == "lineaire":
            n = X[self.num].astype(float)
            self.avec_nan_ = [c for c in self.num if n[c].isna().any()]
            self.mediane_ = n.median()
            mini = n.min()
            asym = n.skew()
            self.log_ = [c for c in self.num if mini[c] >= 0 and asym[c] > 2 and n[c].max() > 5]
            t = self._numeriques(X)
            self.moy_, self.std_ = t.mean(), t.std().replace(0, 1)
        return self

    def _cat(self, X, c):
        v = X[c].astype("object")
        v = v.where(v.isna() | v.isin(self.modalites_[c]), RARE).fillna(ABSENT)
        return v

    def _numeriques(self, X):
        n = X[self.num].astype(float).copy()
        ind = {f"{c}__nan": n[c].isna().astype(float) for c in self.avec_nan_}
        n = n.fillna(self.mediane_)
        for c in self.log_:
            n[c] = np.log1p(n[c].clip(lower=0))
        return pd.concat([n, pd.DataFrame(ind, index=n.index)], axis=1)

    def transform(self, X):
        if self.mode == "lineaire":
            t = (self._numeriques(X) - self.moy_.reindex(self._numeriques(X.head(1)).columns).fillna(0)) / \
                self.std_.reindex(self._numeriques(X.head(1)).columns).fillna(1)
            blocs = [t]
            for c in self.cat:
                v = self._cat(X, c)
                for m in self.modalites_[c] + [RARE, ABSENT]:
                    blocs.append(pd.DataFrame({f"{c}={m}": (v == m).astype(float)}, index=X.index))
            return pd.concat(blocs, axis=1).astype("float32")
        out = X[self.num].astype(float).copy()
        if self.mode == "ordinal":
            out = out.fillna(-1)
        for c in self.cat:
            cats = self.modalites_[c] + [RARE, ABSENT]
            v = pd.Categorical(self._cat(X, c), categories=cats)
            out[c] = v.codes if self.mode == "ordinal" else v
        return out

    def get_feature_names_out(self, input_features=None):
        return None


def sous_echantillonner(df, seed=RANDOM_STATE):
    """Toutes les pannes + autant de lignes sans panne (50/50), tirées sans remise."""
    pos = df[df["y"] == 1]
    neg = df[df["y"] == 0].sample(n=min(len(pos), int((df["y"] == 0).sum())), random_state=seed)
    return pd.concat([pos, neg]).sample(frac=1, random_state=seed).reset_index(drop=True)


def corriger_prior(p, taux_entrainement, taux_reel):
    """Ramène une probabilité apprise sur un échantillon de prévalence `taux_entrainement` vers la prévalence réelle
    (correction des cotes : cote_réelle = cote_apprise x [taux_réel/(1-taux_réel)] / [taux_ent/(1-taux_ent)])."""
    p = np.clip(np.asarray(p, dtype=float), 1e-9, 1 - 1e-9)
    odds = p / (1 - p) * (taux_reel / (1 - taux_reel)) / (taux_entrainement / (1 - taux_entrainement))
    return odds / (1 + odds)
