"""Mesures d'incertitude et de calibration : bootstrap par équipement, courbe de calibration, tableau par famille.

Les lignes d'un même équipement (plusieurs dates de coupure) sont corrélées : le bootstrap rééchantillonne
des ÉQUIPEMENTS entiers (et pas des lignes) pour ne pas sous-estimer l'incertitude.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, f1_score, roc_auc_score

from settings.params import TOP_FRAC


def recall_top(y, p, frac=TOP_FRAC):
    n = max(1, int(len(y) * frac))
    return y[np.argsort(-p)[:n]].sum() / max(1, y.sum())


def metriques_scalaires(y, p, seuil):
    y, p = np.asarray(y), np.asarray(p)
    return {"pr_auc": average_precision_score(y, p), "roc_auc": roc_auc_score(y, p),
            "f1": f1_score(y, (p >= seuil).astype(int), zero_division=0),
            "recall_top10": recall_top(y, p), "brier": brier_score_loss(y, np.clip(p, 0, 1))}


def indices_bootstrap(groupes, B=200, seed=42):
    """B tirages d'équipements avec remise ; renvoie une liste de tableaux d'indices de lignes."""
    rng = np.random.default_rng(seed)
    codes, inv = np.unique(np.asarray(groupes), return_inverse=True)
    ordre = np.argsort(inv, kind="stable")
    bornes = np.concatenate([[0], np.cumsum(np.bincount(inv))])
    sorties = []
    for _ in range(B):
        tirage = rng.integers(0, len(codes), len(codes))
        sorties.append(np.concatenate([ordre[bornes[g]:bornes[g + 1]] for g in tirage]))
    return sorties


def bootstrap(y, p, seuil, groupes, B=200, seed=42, indices=None):
    """Moyenne et intervalle à 95 % (percentiles) de chaque métrique ; renvoie aussi les tirages (pour comparer)."""
    y, p = np.asarray(y), np.asarray(p)
    indices = indices if indices is not None else indices_bootstrap(groupes, B, seed)
    tirages = pd.DataFrame([metriques_scalaires(y[i], p[i], seuil) for i in indices])
    point = metriques_scalaires(y, p, seuil)
    res = pd.DataFrame({"valeur": point, "ic_bas": tirages.quantile(.025), "ic_haut": tirages.quantile(.975)})
    return res, tirages


def difference_appariee(tir_a, tir_b):
    """Différence A - B sur les mêmes tirages : moyenne, IC 95 %, et vrai si l'IC exclut 0."""
    d = tir_a - tir_b
    out = pd.DataFrame({"diff": d.mean(), "ic_bas": d.quantile(.025), "ic_haut": d.quantile(.975)})
    out["significatif"] = (out["ic_bas"] > 0) | (out["ic_haut"] < 0)
    return out


def courbe_calibration(y, p, n_classes=10):
    """Quantiles de probabilité prédite -> fréquence observée (courbe de fiabilité)."""
    d = pd.DataFrame({"y": np.asarray(y), "p": np.asarray(p)})
    d["classe"] = pd.qcut(d["p"].rank(method="first"), n_classes, labels=False)
    return d.groupby("classe").agg(p_moyen=("p", "mean"), freq_observee=("y", "mean"), n=("y", "size"))


def tableau_par_famille(df, p, seuil, col="familleEquipement", top=15):
    """AUC, rappel au seuil, taux de pannes par famille (les `top` familles qui ont le plus de pannes)."""
    d = df[[col, "y"]].copy()
    d["p"] = np.asarray(p)
    d[col] = d[col].fillna("INCONNU")
    lignes = []
    for fam, g in d.groupby(col):
        if g["y"].sum() < 20:
            continue
        pred = g["p"] >= seuil
        lignes.append({"famille": fam, "n": len(g), "pannes": int(g["y"].sum()), "taux": g["y"].mean(),
                       "auc": roc_auc_score(g["y"], g["p"]) if g["y"].nunique() > 1 else np.nan,
                       "pr_auc": average_precision_score(g["y"], g["p"]),
                       "rappel": (pred & (g["y"] == 1)).sum() / g["y"].sum(),
                       "precision": (pred & (g["y"] == 1)).sum() / max(1, pred.sum())})
    return pd.DataFrame(lignes).sort_values("pannes", ascending=False).head(top).reset_index(drop=True)


def seuil_f1(y, p):
    """Seuil qui maximise le F1 (à calculer sur la validation)."""
    from sklearn.metrics import precision_recall_curve
    prec, rap, seuils = precision_recall_curve(y, p)
    f1 = 2 * prec[:-1] * rap[:-1] / np.clip(prec[:-1] + rap[:-1], 1e-12, None)
    return float(seuils[np.argmax(f1)])
