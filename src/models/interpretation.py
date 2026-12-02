"""Interprétabilité (03) : expliquer le modèle final, sans rien décider.

Deux façons d'obtenir la contribution de chaque variable au risque d'une ligne :
  - XGBoost : valeurs SHAP exactes des arbres (TreeSHAP natif, pred_contribs). Pour une ligne,
    biais + somme des contributions = log(score de risque) ;
  - tout autre modèle (Random Survival Forest) : OCCLUSION. On remplace une variable par sa valeur
    typique (médiane, ou modalité la plus fréquente) et on regarde de combien le log du score baisse.
    Contribution = log(score) - log(score avec la variable "neutralisée"). Ce n'est pas additif, mais
    le sens et l'ordre de grandeur se lisent de la même façon.
Une contribution > 0 fait monter le risque, < 0 le fait baisser. Elles servent aussi à l'API pour
expliquer chaque alerte en phrases.
"""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from settings.params import GROUPES, JOURS_JAMAIS, RYTHME_INCONNU


def valeurs_reference(X, categories=()):
    """Valeur typique de chaque colonne préparée : médiane pour une variable numérique, modalité la plus
    fréquente pour une catégorie (y compris codée en nombre, colonnes listées dans categories)."""
    ref = {}
    for c in X.columns:
        s = X[c]
        numerique = pd.api.types.is_numeric_dtype(s) and not isinstance(s.dtype, pd.CategoricalDtype)
        ref[c] = s.median() if numerique and c not in categories else s.mode().iloc[0]
    return ref


def contributions_occlusion(modele, X, reference):
    """Contributions par occlusion : pour chaque colonne, log(score) - log(score avec la colonne remplacée
    par sa valeur de référence). Fonctionne avec tout modèle qui a une méthode score()."""
    base = np.log(np.clip(modele.score(X), 1e-12, None))
    out = {}
    for c in X.columns:
        Xr = X.copy()
        Xr[c] = pd.Series([reference[c]] * len(X), index=X.index).astype(X[c].dtype)
        out[c] = base - np.log(np.clip(modele.score(Xr), 1e-12, None))
    return pd.DataFrame(out, index=X.index)


def _jours(x):
    return "jamais depuis 2019" if x >= JOURS_JAMAIS else f"il y a {int(x)} jours"


# Une phrase par variable, à partir de sa valeur (utilisée quand la variable fait MONTER le risque)
PHRASES = {
    "n_corr_7j": lambda x: f"{int(x)} panne(s) ces 7 derniers jours",
    "n_corr_30j": lambda x: f"{int(x)} panne(s) ces 30 derniers jours",
    "n_corr_90j": lambda x: f"{int(x)} panne(s) ces 90 derniers jours",
    "n_corr_365j": lambda x: f"{int(x)} panne(s) sur les 365 derniers jours",
    "n_corr_total": lambda x: f"{int(x)} panne(s) depuis 2019",
    "a_deja_eu_panne": lambda x: "déjà tombé en panne" if x else "jamais tombé en panne depuis 2019",
    "jours_depuis_corr": lambda x: f"dernière panne {_jours(x)}",
    "ecart_moyen_corr": lambda x: ("moins de deux pannes connues" if x >= JOURS_JAMAIS
                                   else f"une panne tous les {x:.0f} jours en moyenne"),
    "decay_90": lambda x: f"pannes récentes nombreuses (indice récent {x:.2f})",
    "decay_180": lambda x: f"pannes des 6 derniers mois (indice {x:.2f})",
    "decay_365": lambda x: f"pannes de l'année (indice {x:.2f})",
    "retard_relatif": lambda x: ("rythme de pannes inconnu" if x == RYTHME_INCONNU
                                 else f"{x:.1f} fois son intervalle habituel depuis la dernière panne"),
    "jours_depuis_dernier_ot": lambda x: f"dernière intervention (tout type) {_jours(x)}",
    "jours_depuis_prev": lambda x: f"dernier préventif {_jours(x)}",
    "n_prev_365j": lambda x: f"{int(x)} préventif(s) sur 365 jours",
    "n_prev_total": lambda x: f"{int(x)} préventif(s) depuis 2019",
    "log_cout_365j": lambda x: f"coût des pannes sur l'année ≈ {np.expm1(x):,.0f}",
    "parent_corr_90j": lambda x: f"{int(x)} panne(s) de l'équipement parent sur 90 jours",
    "freres_corr_30j": lambda x: f"{int(x)} panne(s) des équipements voisins (même parent) sur 30 jours",
    "taux_famille_fonction_90j": lambda x: f"{x:.0%} des équipements de même famille et même unité en panne sur 90 jours",
    "familleEquipement": lambda x: f"famille {x}",
    "fonction": lambda x: f"unité {x}",
    "anciennete_jours": lambda x: f"suivi dans la GMAO depuis {int(x)} jours",
    "mois": lambda x: f"mois {int(x)}",
    "jours_historique": lambda x: f"seulement {int(x)} jours d'historique visible" if x < 365 else "historique complet",
}


def expliquer_ligne(contrib, valeurs, n=3):
    """Phrase qui explique le risque d'un équipement : les n variables qui font le plus MONTER le risque.
    contrib : contributions de la ligne (Series, sans 'biais') ; valeurs : valeurs des variables."""
    c = contrib.drop("biais", errors="ignore")
    hausse = c[c > 0].sort_values(ascending=False).head(n)
    if hausse.empty:
        return "aucune variable ne fait monter le risque au-dessus de la moyenne"
    morceaux = [PHRASES.get(v, lambda x, v=v: f"{v} = {x}")(valeurs[v]) for v in hausse.index]
    return "risque augmenté par : " + " ; ".join(morceaux)


def expliquer(contribs, valeurs, n=3):
    """Une phrase par ligne (contribs et valeurs ont le même index)."""
    return pd.Series([expliquer_ligne(contribs.loc[i], valeurs.loc[i], n) for i in contribs.index],
                     index=contribs.index, name="explication")


def importance(contribs, groupes=GROUPES):
    """Importance moyenne (moyenne des |contributions|) par variable et par groupe."""
    c = contribs.drop(columns="biais", errors="ignore").abs().mean().sort_values(ascending=False)
    par_groupe = pd.Series({g: c[[v for v in vs if v in c.index]].sum() for g, vs in groupes.items()
                            if any(v in c.index for v in vs)}).sort_values(ascending=False)
    return c.rename("importance moyenne"), par_groupe.rename("importance moyenne")


def dependance(contribs, valeurs, variable, n_classes=10):
    """Effet d'une variable : contribution moyenne selon sa valeur (par classes de valeurs).
    Variable catégorielle : par modalité."""
    x, c = valeurs[variable], contribs[variable]
    if pd.api.types.is_numeric_dtype(x) and x.nunique() > n_classes:
        classes = pd.qcut(x.rank(method="first"), n_classes, labels=False)
        t = pd.DataFrame({"x": x, "c": c, "classe": classes}).groupby("classe").agg(
            valeur_min=("x", "min"), valeur_max=("x", "max"), contribution=("c", "mean"), lignes=("c", "size"))
    else:
        t = pd.DataFrame({"x": x.astype(str), "c": c}).groupby("x").agg(contribution=("c", "mean"), lignes=("c", "size"))
        t = t.sort_values("lignes", ascending=False)
    return t


def type_resultat(alerte, panne):
    """VP / FP / FN / VN pour chaque ligne dont l'état à l'horizon est connu (NaN sinon)."""
    out = np.where(np.isnan(panne), None,
                   np.where(alerte & (panne == 1), "VP", np.where(alerte, "FP", np.where(panne == 1, "FN", "VN"))))
    return pd.Series(out)


def profils(valeurs, types, variables):
    """Médiane (et moyenne) des variables pour chaque type de résultat (VP, FP, FN, VN)."""
    d = valeurs[variables].copy()
    d["type"] = types.to_numpy()
    d = d.dropna(subset=["type"])
    med = d.groupby("type")[variables].median().T
    moy = d.groupby("type")[variables].mean().T
    eff = d["type"].value_counts()
    return med[["VP", "FP", "FN", "VN"]], moy[["VP", "FP", "FN", "VN"]], eff[["VP", "FP", "FN", "VN"]]


def stabilite(contribs, dates):
    """Importance des variables à chaque date, et corrélation de Spearman entre le classement de chaque
    date et celui de la première date (1 = même ordre d'importance)."""
    c = contribs.drop(columns="biais", errors="ignore").abs()
    par_date = c.groupby(np.asarray(dates)).mean().T
    ref = par_date.iloc[:, 0]
    rho = pd.Series({d: spearmanr(ref, par_date[d])[0] for d in par_date.columns}, name="Spearman avec la 1re date")
    return par_date, rho
