"""Le prédicteur de pannes : l'objet sauvegardé par 02_modeling et chargé par l'API FastAPI.

Il contient tout ce qu'il faut pour prédire, sans rien recoder dans l'API :
  - la préparation des variables (encodage, mise à l'échelle), apprise sur l'entraînement ;
  - le modèle de survie et son risque cumulé de base (H0), recalibré en niveau si la recalibration a été
    retenue (facteur gardé dans le modèle) ;
  - les seuils "à risque" de chaque horizon (1 à 365 jours) ;
  - la liste des variables attendues, le nom du modèle, sa version et ses métriques.

Utilisation (API) :
    predicteur = PredicteurPannes.charger("models/predicteur_pannes.pkl")
    predicteur.predire(ot, "LM0403TP_HAN-KALIA", horizon=34)
"""
from datetime import datetime

import joblib
import numpy as np
import pandas as pd

from settings.params import COLONNES_DESCRIPTION, H_MAX, HORIZONS, HORIZONS_API


def calculer_seuils(modele, X_ref, frac, max_lignes=20_000, graine=42):
    """Seuil "à risque" de chaque horizon h = 1..H_MAX : la probabilité au-delà de laquelle un équipement
    fait partie des frac (ex. 10 %) les plus risqués de la population de référence.
    - modèle à risques proportionnels (Cox, XGBoost : attribut H0_) : le classement est le même à tous les
      horizons, donc seuil(h) = 1 - exp(-H0(h) x quantile(score, 1 - frac)) ;
    - autre modèle (Random Survival Forest) : quantile de la probabilité de panne à chaque horizon,
      calculé sur au plus max_lignes lignes tirées au hasard."""
    if hasattr(modele, "H0_"):
        q = np.quantile(modele.score(X_ref), 1 - frac)
        seuils = 1 - np.exp(-modele.H0_ * q)
    else:
        if len(X_ref) > max_lignes:
            X_ref = X_ref.sample(max_lignes, random_state=graine)
        risque = 1 - modele.survie(X_ref, np.arange(1, H_MAX + 1))
        seuils = np.r_[0.0, np.quantile(risque, 1 - frac, axis=0)]
    seuils[0] = np.nan
    return seuils


class PredicteurPannes:

    def __init__(self, preparation, modele, variables, seuils, nom_modele, metriques, version, reference=None):
        self.preparation, self.modele, self.variables = preparation, modele, list(variables)
        self.reference = reference          # valeurs "typiques" des variables préparées (explications par occlusion)
        self.seuils = np.asarray(seuils, dtype=float)      # seuils[h] pour h = 0..H_MAX (seuils[0] inutilisé)
        self.nom_modele, self.metriques, self.version = nom_modele, dict(metriques), version
        self.date_creation = datetime.now().isoformat(timespec="seconds")
        self.h_max = H_MAX

    # ------------------------------------------------------------------ calculs de base
    def _horizon(self, h):
        if int(h) != h or not 1 <= h <= self.h_max:
            raise ValueError(f"horizon invalide ({h}) : un nombre entier de jours entre 1 et {self.h_max}")
        return int(h)

    def _X(self, df):
        manquantes = [v for v in self.variables if v not in df.columns]
        if manquantes:
            raise ValueError(f"variables manquantes : {manquantes}")
        return self.preparation.transform(df[self.variables])

    def probabilites(self, df, horizons=HORIZONS):
        """Probabilité de panne dans les h jours, pour chaque ligne et chaque horizon."""
        horizons = [self._horizon(h) for h in horizons]
        S = self.modele.survie(self._X(df), horizons)
        return pd.DataFrame(1 - S, columns=[f"risque_{h}j" for h in horizons], index=df.index)

    def delai_median(self, df):
        """Premier jour où la probabilité de panne atteint 50 % (NaN si pas atteint en H_MAX jours :
        la médiane dépasse alors l'horizon observable, on ne l'invente pas)."""
        S = self.modele.survie(self._X(df), np.arange(1, self.h_max + 1))
        atteint = S <= 0.5
        return np.where(atteint.any(axis=1), atteint.argmax(axis=1) + 1, np.nan)

    def predire_variables(self, df, horizon=30):
        """Prédiction à partir d'un tableau de variables déjà calculées (une ligne par équipement)."""
        h = self._horizon(horizon)
        risque = self.probabilites(df, [h]).iloc[:, 0].to_numpy()
        out = pd.DataFrame({"risque": risque, "a_risque": risque >= self.seuils[h],
                            "delai_median_jours": pd.array(self.delai_median(df), dtype="Int64")}, index=df.index)
        for col in ["codeEquipement"] + COLONNES_DESCRIPTION:
            if col in df.columns:
                out.insert(0 if col == "codeEquipement" else len(out.columns), col, df[col].to_numpy())
        return out

    # ------------------------------------------------------------------ à partir des OT (API)
    @staticmethod
    def _date(ot, date):
        if date is None:                                     # par défaut : dernier jour connu dans les OT
            return pd.Timestamp(ot["date_connue"].max()).normalize()
        return pd.Timestamp(date).normalize()

    def _variables(self, ot, date):
        from src.data.preprocess import est_exclu
        from src.features.build import variables_a_date
        v = variables_a_date(ot, date)
        return v[~est_exclu(v["familleEquipement"])].reset_index(drop=True)   # équipements du réseau

    def contributions(self, df):
        """Contribution de chaque variable au log du score de risque, pour chaque ligne :
        - XGBoost : valeurs SHAP exactes (TreeSHAP natif) ;
        - autre modèle (Random Survival Forest) : par occlusion (on remplace la variable par sa valeur
          typique et on mesure la baisse du log du score)."""
        from src.models.interpretation import contributions_occlusion
        X = self._X(df)
        X.index = df.index
        if hasattr(self.modele, "contributions"):
            return self.modele.contributions(X)
        if self.reference is None:
            raise RuntimeError("pas de valeurs de référence enregistrées : explications indisponibles")
        return contributions_occlusion(self.modele, X, self.reference)

    def expliquer(self, df, n=3):
        """Phrase expliquant le risque de chaque ligne (les n variables qui le font le plus monter)."""
        from src.models.interpretation import expliquer
        return expliquer(self.contributions(df), df[self.variables], n)

    def predire(self, ot, code_equipement, horizon=30, date=None):
        """Risque d'un équipement : la réponse de l'API pour un équipement.
        Risques à 7, 30, 90, 180 et 365 jours + à l'horizon demandé, alerte, délai médian, explication."""
        d = self._date(ot, date)
        v = self._variables(ot, d)
        ligne = v[v["codeEquipement"] == code_equipement]
        if ligne.empty:
            raise KeyError(f"équipement {code_equipement} inconnu au {d.date()} (aucun OT saisi) ou hors périmètre")
        h = self._horizon(horizon)
        p = self.predire_variables(ligne, h).iloc[0]
        risques = self.probabilites(ligne, sorted(set(HORIZONS_API) | {h})).iloc[0]
        delai = p["delai_median_jours"]                     # <NA> si 50 % non atteint en 365 jours
        return {"code_equipement": code_equipement, "date": str(d.date()), "horizon_jours": h,
                "risque": round(float(p["risque"]), 4), "a_risque": bool(p["a_risque"]),
                "seuil_a_risque": round(float(self.seuils[h]), 4),
                "risques": {k.replace("risque_", ""): round(float(x), 4) for k, x in risques.items()},
                "delai_median_jours": None if pd.isna(delai) else int(delai),
                "delai_median_texte": f"supérieur à {self.h_max} jours" if pd.isna(delai) else f"{int(delai)} jours",
                "explication": self.expliquer(ligne).iloc[0],
                "modele": self.nom_modele, "version": self.version}

    def classement(self, ot, horizon=30, date=None, n=50):
        """Les n équipements les plus à risque à une date, pour un horizon."""
        d = self._date(ot, date)
        out = self.predire_variables(self._variables(ot, d), horizon)
        return out.sort_values("risque", ascending=False).head(n).reset_index(drop=True)

    def equipements_en_panne_attendus(self, ot, horizon=30, date=None, par="zone"):
        """Nombre d'équipements qui auront au moins une panne dans les h jours : N_h = somme des P(T <= h),
        par groupe (zone, famille ou fonction ; la zone n'est pas une variable du modèle, seulement un
        regroupement). C'est une espérance, et un nombre d'ÉQUIPEMENTS, pas de pannes (un équipement peut
        tomber plusieurs fois) : le nombre de pannes vient de la série temporelle (04_forecasting)."""
        if par not in COLONNES_DESCRIPTION:
            raise ValueError(f"regroupement possible : {COLONNES_DESCRIPTION}")
        d = self._date(ot, date)
        v = self._variables(ot, d)
        v["en_panne_attendus"] = self.probabilites(v, [self._horizon(horizon)]).iloc[:, 0].to_numpy()
        out = v.groupby(par, observed=True).agg(equipements=("codeEquipement", "size"),
                                                en_panne_attendus=("en_panne_attendus", "sum"))
        return out.sort_values("en_panne_attendus", ascending=False)

    # ------------------------------------------------------------------ sauvegarde
    def sauver(self, chemin):
        joblib.dump(self, chemin, compress=3)          # compressé : fichier plus léger pour l'API
        return chemin

    @classmethod
    def charger(cls, chemin):
        obj = joblib.load(chemin)
        if not isinstance(obj, cls):
            raise TypeError(f"{chemin} ne contient pas un PredicteurPannes")
        return obj
