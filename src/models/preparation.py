"""Préparation des variables avant le modèle : encodage des catégories et mise à l'échelle.

Tout est appris sur l'ensemble d'entraînement (fit), puis appliqué tel quel ailleurs (transform) :
validation, test, et plus tard l'API. La préparation est embarquée dans le prédicteur sauvegardé,
donc l'API n'a rien à recoder.
"""
import numpy as np
import pandas as pd

AUTRE, INCONNU = "AUTRE", "INCONNU"


class Preparation:
    """Transforme le tableau de variables en matrice pour un modèle.

    mode="onehot"    : une colonne 0/1 par catégorie (sans la plus fréquente, qui sert de référence),
                       numériques standardisées (moyenne 0, écart-type 1). Pour le modèle de Cox.
    mode="categorie" : catégories gardées comme catégories, numériques brutes. Pour XGBoost.
    mode="codes"     : catégories remplacées par un numéro (0, 1, 2…), numériques brutes. Pour la
                       Random Survival Forest, qui n'accepte que des nombres.

    Une catégorie rare (moins de min_effectif lignes en entraînement) devient "AUTRE" ;
    une valeur manquante devient "INCONNU" ; une catégorie jamais vue en entraînement devient "AUTRE".
    """

    def __init__(self, num, cat, mode, min_effectif):
        if mode not in ("onehot", "categorie", "codes"):
            raise ValueError("mode doit valoir 'onehot', 'categorie' ou 'codes'")
        self.num, self.cat, self.mode, self.min_effectif = list(num), list(cat), mode, min_effectif

    def _texte(self, s, col):
        s = s.astype(object).where(s.notna(), INCONNU).astype(str)
        if col in getattr(self, "modalites_", {}):          # après fit : catégories rares ou nouvelles -> AUTRE
            s = s.where(s.isin(self.modalites_[col]) | (s == INCONNU), AUTRE)
        return s

    def fit(self, df):
        self.modalites_ = {}
        for col in self.cat:
            effectifs = self._texte(df[col], col).value_counts()
            effectifs = effectifs.drop(INCONNU, errors="ignore")
            self.modalites_[col] = sorted(effectifs[effectifs >= self.min_effectif].index)
        if self.mode == "onehot":
            x = df[self.num].astype(float)
            self.moyennes_, self.ecarts_ = x.mean(), x.std().replace(0, 1.0)
            self.references_ = {col: self._texte(df[col], col).value_counts().idxmax() for col in self.cat}
            x = self.transform(df)
            self.colonnes_ = [c for c in x.columns if c in self.num or x[c].std() > 0]   # sans colonnes vides
        return self

    def transform(self, df):
        if not hasattr(self, "modalites_"):
            raise RuntimeError("Preparation non ajustée : appeler fit sur l'entraînement d'abord")
        x = df[self.num].astype(float).reset_index(drop=True)
        if self.mode == "onehot":
            x = (x - self.moyennes_) / self.ecarts_
            blocs = [x]
            for col in self.cat:
                s = self._texte(df[col], col).reset_index(drop=True)
                niveaux = [m for m in self.modalites_[col] + [AUTRE, INCONNU] if m != self.references_[col]]
                blocs.append(pd.DataFrame({f"{col}={m}": (s == m).astype(float) for m in niveaux}))
            x = pd.concat(blocs, axis=1)
            if hasattr(self, "colonnes_"):
                x = x[self.colonnes_]
            return x
        for col in self.cat:
            s = self._texte(df[col], col).reset_index(drop=True)
            x[col] = pd.Categorical(s, categories=self.modalites_[col] + [AUTRE, INCONNU])
            if self.mode == "codes":
                x[col] = x[col].cat.codes.astype(float)
        return x

    def fit_transform(self, df):
        return self.fit(df).transform(df)
