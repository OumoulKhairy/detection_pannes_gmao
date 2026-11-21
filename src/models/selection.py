"""Choix des variables : ablation par groupes, importance par permutation, stabilité entre périodes.

Toutes les mesures se font sur des plis de VALIDATION (jamais sur le test).
"""
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

from settings.params import RANDOM_STATE
from src.features.variables import GROUPES
from src.models.incertitude import recall_top
from src.models.jeux import Pretraitement, decouper_pli

CATEGORIES = ["familleEquipement", "zone", "fonction", "classe_derniere_panne"]


def separer(features):
    return [f for f in features if f not in CATEGORIES], [f for f in features if f in CATEGORIES]


def variables_des_groupes(groupes):
    return [f for g in groupes for f in GROUPES[g]]


PARAMS_LGBM = dict(n_estimators=250, learning_rate=0.06, num_leaves=31, min_child_samples=100, subsample=0.8,
                   subsample_freq=1, colsample_bytree=0.7, reg_lambda=1.0)


def echantillon_negatifs(train, taux_neg=0.25, seed=RANDOM_STATE):
    """Toutes les pannes + `taux_neg` des lignes sans panne (accélère les comparaisons ; les mesures de rang
    restent valables)."""
    neg = train[train["y"] == 0].sample(frac=taux_neg, random_state=seed)
    return pd.concat([train[train["y"] == 1], neg]).sample(frac=1, random_state=seed)


def ajuster(train, features, params=None, seed=RANDOM_STATE, n_jobs=3):
    """Entraîne un LightGBM sur `train` avec les variables `features` ; renvoie (prétraitement, modèle)."""
    num, cat = separer(features)
    prep = Pretraitement(num, cat, mode="gbm").fit(train)
    p = {**PARAMS_LGBM, **(params or {})}
    modele = LGBMClassifier(random_state=seed, n_jobs=n_jobs, verbose=-1, **p)
    modele.fit(prep.transform(train), train["y"])
    return prep, modele


def predire(prep, modele, df):
    return modele.predict_proba(prep.transform(df))[:, 1]


def scores(y, p):
    return {"pr_auc": average_precision_score(y, p), "roc_auc": roc_auc_score(y, p), "recall_top10": recall_top(np.asarray(y), np.asarray(p))}


def evaluer_configuration(snap, plis, features, taux_neg=0.25, params=None):
    """Score de validation de `features` sur chaque pli (liste de dictionnaires)."""
    sorties = []
    for i, pli in plis:
        train, val = decouper_pli(snap, pli)
        prep, modele = ajuster(echantillon_negatifs(train, taux_neg), features, params)
        sorties.append({"pli": i, **scores(val["y"], predire(prep, modele, val))})
    return pd.DataFrame(sorties)


def ablation_par_groupes(snap, plis, groupes_complets, groupes_base, journal=print, avec_ajouts=True, retraits=None):
    """Deux tableaux : (1) retrait d'un groupe à la fois à partir de l'ensemble complet ;
    (2) ajout d'un groupe à la base. Retourne le détail par pli et le résumé (moyenne sur les plis)."""
    lignes = []
    tout = variables_des_groupes(groupes_complets)
    base = variables_des_groupes(groupes_base)
    configs = {"complet": tout} if retraits is not None else {"complet": tout, "base seule": base}
    for g in (groupes_complets if retraits is None else retraits):
        configs[f"retrait : {g}"] = [f for f in tout if f not in GROUPES[g]]
    for g in (groupes_complets if avec_ajouts else []):
        if g not in groupes_base:
            configs[f"ajout à la base : {g}"] = base + GROUPES[g]
    for nom, feats in configs.items():
        r = evaluer_configuration(snap, plis, feats)
        r.insert(0, "configuration", nom)
        r["n_variables"] = len(feats)
        lignes.append(r)
        journal(f"{nom:45s} PR-AUC {r['pr_auc'].mean():.4f}  AUC {r['roc_auc'].mean():.4f}  top10 {r['recall_top10'].mean():.4f}")
    detail = pd.concat(lignes, ignore_index=True)
    return detail


def resume_ablation(detail):
    """Moyenne sur les plis, écart au modèle complet et nombre de plis où l'écart est positif / négatif."""
    ref = detail[detail["configuration"] == "complet"].set_index("pli")["pr_auc"]
    out = []
    for nom, g in detail.groupby("configuration", sort=False):
        d = g.set_index("pli")["pr_auc"] - ref
        out.append({"configuration": nom, "n_variables": int(g["n_variables"].iloc[0]),
                    "pr_auc": g["pr_auc"].mean(), "roc_auc": g["roc_auc"].mean(), "recall_top10": g["recall_top10"].mean(),
                    "ecart_pr_auc_vs_complet": d.mean(), "plis_ou_mieux": int((d > 0).sum()),
                    "plis_ou_moins_bien": int((d < 0).sum())})
    return pd.DataFrame(out)


def importance_permutation(prep, modele, val, features, n_rep=3, n_max=120_000, seed=RANDOM_STATE):
    """Baisse de PR-AUC quand on mélange une variable (en bloc pour les variables d'un même groupe : colonne
    par colonne ici). Calculée sur la validation."""
    rng = np.random.default_rng(seed)
    v = val.sample(n=min(n_max, len(val)), random_state=seed).reset_index(drop=True)
    base = average_precision_score(v["y"], predire(prep, modele, v))
    res = []
    for f in features:
        baisses = []
        for _ in range(n_rep):
            w = v.copy()
            w[f] = w[f].values[rng.permutation(len(w))]
            baisses.append(base - average_precision_score(w["y"], predire(prep, modele, w)))
        res.append({"variable": f, "baisse_pr_auc": np.mean(baisses), "ecart_type": np.std(baisses)})
    return pd.DataFrame(res).sort_values("baisse_pr_auc", ascending=False).reset_index(drop=True), base


def importance_permutation_groupes(prep, modele, val, groupes, n_rep=3, n_max=120_000, seed=RANDOM_STATE):
    """Idem, en mélangeant ensemble toutes les variables d'un groupe (même permutation de lignes)."""
    rng = np.random.default_rng(seed)
    v = val.sample(n=min(n_max, len(val)), random_state=seed).reset_index(drop=True)
    base = average_precision_score(v["y"], predire(prep, modele, v))
    res = []
    for g in groupes:
        baisses = []
        for _ in range(n_rep):
            w = v.copy()
            perm = rng.permutation(len(w))
            for f in GROUPES[g]:
                w[f] = w[f].values[perm]
            baisses.append(base - average_precision_score(w["y"], predire(prep, modele, w)))
        res.append({"groupe": g, "baisse_pr_auc": np.mean(baisses), "ecart_type": np.std(baisses)})
    return pd.DataFrame(res).sort_values("baisse_pr_auc", ascending=False).reset_index(drop=True), base


def psi(a, b, n_classes=10):
    """Indice de stabilité de population entre deux échantillons d'une variable numérique (> 0,25 : dérive forte)."""
    a, b = pd.Series(a).dropna(), pd.Series(b).dropna()
    if len(a) == 0 or len(b) == 0 or a.nunique() < 2:
        return np.nan
    bornes = np.unique(np.quantile(a, np.linspace(0, 1, n_classes + 1)))
    bornes[0], bornes[-1] = -np.inf, np.inf
    pa = np.histogram(a, bornes)[0] / len(a)
    pb = np.histogram(b, bornes)[0] / len(b)
    pa, pb = np.clip(pa, 1e-4, None), np.clip(pb, 1e-4, None)
    return float(np.sum((pb - pa) * np.log(pb / pa)))


def stabilite_variables(snap, features_num, periodes):
    """Pour chaque variable numérique : AUC univarié (orienté : max(AUC, 1-AUC) avec son signe) dans chaque période,
    et PSI entre la première période et la dernière. `periodes` : dict nom -> (début, fin) de dates de coupure."""
    jeux = {nom: snap[(snap["date_coupure"] >= pd.Timestamp(d)) & (snap["date_coupure"] <= pd.Timestamp(f))
                      & (~snap["hors_perimetre"]) & snap["y_connu"]] for nom, (d, f) in periodes.items()}
    noms = list(periodes)
    lignes = []
    for f in features_num:
        ligne = {"variable": f}
        for nom, d in jeux.items():
            x = d[f].astype(float)
            ok = x.notna()
            ligne[f"auc_{nom}"] = roc_auc_score(d.loc[ok, "y"], x[ok]) if ok.sum() > 100 and x[ok].nunique() > 1 else np.nan
        aucs = np.array([ligne[f"auc_{n}"] for n in noms], dtype=float)
        ligne["auc_min"], ligne["auc_max"] = np.nanmin(aucs), np.nanmax(aucs)
        ligne["signe_stable"] = bool((np.nanmin(aucs) - .5) * (np.nanmax(aucs) - .5) > 0)
        ligne["psi_premiere_derniere"] = psi(jeux[noms[0]][f], jeux[noms[-1]][f])
        lignes.append(ligne)
    return pd.DataFrame(lignes)
