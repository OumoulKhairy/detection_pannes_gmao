"""Interprétation du modèle final (LightGBM moyenné sur plusieurs graines).

Trois outils, sans dépendance supplémentaire :
  - contributions SHAP exactes des arbres (`pred_contrib` de LightGBM), moyennées sur les graines : pour chaque ligne,
    la part de chaque variable dans le score (en log-cotes) ; la somme des contributions + le biais = score brut ;
  - importance par permutation (baisse de PR-AUC quand on mélange une variable ou un groupe de variables) ;
  - explication d'une alerte en phrases (les variables qui poussent le plus le risque vers le haut ou le bas).

Les contributions sont exprimées pour le modèle appris sur l'échantillon d'entraînement (log-cotes) : elles disent
« quelle variable fait monter ou descendre le score », pas la probabilité finale (corrigée ensuite du prior).
"""
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from src.models import selection as S


def contributions(modele, df):
    """Contributions SHAP moyennes sur les graines. Renvoie (tableau lignes x variables, biais moyen)."""
    parts, biais = [], []
    for prep, m in modele.modeles_:
        X = prep.transform(df)
        c = m.predict(X, pred_contrib=True)
        parts.append(c[:, :-1])
        biais.append(c[:, -1])
        colonnes = list(X.columns)
    return pd.DataFrame(np.mean(parts, axis=0), columns=colonnes, index=df.index), float(np.mean(biais))


def importance_shap(contrib):
    """Importance globale = moyenne de |contribution| par variable (triée)."""
    return contrib.abs().mean().sort_values(ascending=False)


def groupe_de(variable):
    """Groupe (S.GROUPES) d'une variable, ou « autre »."""
    for g, fs in S.GROUPES.items():
        if variable in fs:
            return g
    return "autre"


def importance_par_groupe(contrib):
    """Somme, par groupe, des importances moyennes de ses variables (part de l'explication totale)."""
    imp = importance_shap(contrib)
    par = imp.groupby([groupe_de(v) for v in imp.index]).sum().sort_values(ascending=False)
    return (par / par.sum()).rename("part")


def importance_permutation(modele, df, variables_ou_groupes, n_repeats=3, seed=42):
    """Baisse moyenne de PR-AUC quand on mélange (en bloc) chaque variable / groupe. `variables_ou_groupes` :
    dict nom -> liste de colonnes à mélanger ensemble. Plus la baisse est grande, plus le modèle en dépend."""
    rng = np.random.default_rng(seed)
    y = df["y"].values
    base = average_precision_score(y, modele.predict_proba(df))
    lignes = []
    for nom, cols in variables_ou_groupes.items():
        baisses = []
        for _ in range(n_repeats):
            d = df.copy()
            ordre = rng.permutation(len(d))
            for c in cols:
                d[c] = d[c].values[ordre]
            baisses.append(base - average_precision_score(y, modele.predict_proba(d)))
        lignes.append({"nom": nom, "baisse_pr_auc": float(np.mean(baisses)), "ecart_type": float(np.std(baisses))})
    return pd.DataFrame(lignes).set_index("nom").sort_values("baisse_pr_auc", ascending=False), base


def explication(contrib_ligne, valeurs_ligne, n=3):
    """Phrase d'explication d'une alerte : les n variables qui augmentent le plus le risque, et la principale qui le réduit."""
    c = contrib_ligne.sort_values(ascending=False)
    haut = [f"{v} = {valeurs_ligne[v]:.4g}" if isinstance(valeurs_ligne[v], (int, float, np.number)) and pd.notna(valeurs_ligne[v])
            else f"{v} = {valeurs_ligne[v]}" for v in c.index[:n] if c[v] > 0]
    bas = c.index[-1] if c.iloc[-1] < 0 else None
    txt = "Risque augmenté par : " + ("; ".join(haut) if haut else "aucune variable")
    if bas:
        v = valeurs_ligne[bas]
        txt += f". Réduit surtout par : {bas} = {v:.4g}" if isinstance(v, (int, float, np.number)) and pd.notna(v) else f". Réduit surtout par : {bas} = {v}"
    return txt
