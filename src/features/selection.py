"""Sélection des variables (01_06) : ablation par groupe sur la validation glissante.

Principe
  - On ne choisit jamais sur la validation ni sur le test : seulement sur les 3 fenêtres glissantes de la
    fin de l'entraînement (apprentissage sur le passé de la fenêtre, évaluation sur la fenêtre).
  - Modèle d'ablation : XGBoost survie, paramètres par défaut, avec sous-échantillonnage (80 % des lignes
    et des variables par arbre) pour que la graine change vraiment le modèle.
  - Pour chaque fenêtre et chaque graine, le même échantillon d'apprentissage sert au modèle complet et au
    modèle sans le groupe : la comparaison est "appariée", l'écart ne vient que du groupe retiré.
  - Perte d'un groupe = C-index du modèle complet - C-index du modèle sans le groupe.
    Un groupe est retiré si sa perte est inférieure au seuil EN MOYENNE et DANS CHACUNE des fenêtres.
"""
import numpy as np
import pandas as pd

from settings.params import (DUREE, EVENEMENT, FEATURES_CAT, MIN_EFFECTIF_CATEGORIE, ECHANTILLON_ABLATION,
                             SEUIL_ABLATION)
from src.models.evaluation import c_index
from src.models.preparation import Preparation
from src.models.survie import ModeleXGBSurvie

PARAMS_ABLATION = {"subsample": 0.8, "colsample_bytree": 0.8}


def echantillon(df, n, graine):
    """n lignes tirées au hasard (toutes si le tableau est plus petit)."""
    return df if len(df) <= n else df.sample(n, random_state=graine)


def ajuster_xgb(app, variables, graine, params=None, n_arbres=300):
    """Prépare les variables (apprises sur app) et entraîne un XGBoost survie. Renvoie (préparation, modèle)."""
    num = [v for v in variables if v not in FEATURES_CAT]
    cat = [v for v in variables if v in FEATURES_CAT]
    prep = Preparation(num, cat, "categorie", MIN_EFFECTIF_CATEGORIE).fit(app)
    modele = ModeleXGBSurvie({**PARAMS_ABLATION, **(params or {})}, n_arbres=n_arbres, graine=graine)
    modele.fit(prep.transform(app), app[DUREE], app[EVENEMENT])
    return prep, modele


def variables_de(groupes, noms):
    return [v for g in noms for v in groupes[g]]


def ablation(fenetres, groupes, noms_groupes, graines, max_lignes=ECHANTILLON_ABLATION, garder_modeles=False):
    """Pour chaque fenêtre et chaque graine : C-index du modèle avec tous les groupes de noms_groupes, puis
    sans chaque groupe à tour de rôle. Renvoie (détail, modèles complets si garder_modeles).
    détail : une ligne par (fenêtre, graine, groupe retiré) avec le C-index et la perte."""
    lignes, complets = [], []
    toutes = variables_de(groupes, noms_groupes)
    for f in fenetres:
        for graine in graines:
            app = echantillon(f["app"], max_lignes, graine)
            prep, m = ajuster_xgb(app, toutes, graine)
            c_complet = c_index(app, f["eva"], m.score(prep.transform(f["eva"])))
            if garder_modeles:
                complets.append({"fenetre": f["nom"], "graine": graine, "app": app, "prep": prep, "modele": m,
                                 "c_index": c_complet})
            lignes.append({"fenetre": f["nom"], "graine": graine, "groupe": "(aucun : modèle complet)",
                           "c_index": c_complet, "perte": 0.0})
            for g in noms_groupes:
                reste = [v for v in toutes if v not in groupes[g]]
                prep_g, m_g = ajuster_xgb(app, reste, graine)
                c = c_index(app, f["eva"], m_g.score(prep_g.transform(f["eva"])))
                lignes.append({"fenetre": f["nom"], "graine": graine, "groupe": g, "c_index": c,
                               "perte": c_complet - c})
    return pd.DataFrame(lignes), complets


def decision_ablation(detail, imposes=(), seuil=SEUIL_ABLATION):
    """Résumé par groupe : perte moyenne (toutes fenêtres et graines), perte moyenne de chaque fenêtre,
    perte maximale entre fenêtres, et décision. Retiré si la perte est < seuil en moyenne ET dans chaque
    fenêtre ; un groupe imposé est toujours gardé."""
    d = detail[detail["groupe"] != "(aucun : modèle complet)"]
    par_fenetre = d.pivot_table(index="groupe", columns="fenetre", values="perte", aggfunc="mean")
    par_fenetre = par_fenetre[sorted(par_fenetre.columns, key=lambda s: pd.to_datetime(s[-7:], format="%m/%Y"))]
    res = par_fenetre.copy()
    res.columns = [f"perte {c}" for c in res.columns]
    res.insert(0, "perte moyenne", d.groupby("groupe")["perte"].mean())
    res["écart-type (graines)"] = d.groupby(["groupe", "fenetre"])["perte"].std().groupby("groupe").mean()
    retire = (res["perte moyenne"] < seuil) & (par_fenetre.max(axis=1) < seuil)
    res["décision"] = np.where(res.index.isin(imposes), "gardé (imposé)",
                               np.where(retire, "retiré", "gardé"))
    return res.sort_values("perte moyenne", ascending=False)


def permutation_groupes(complets, fenetres, groupes, noms_groupes, graine=0):
    """Importance par permutation, pour vérifier l'ablation sans réentraîner : sur chaque modèle complet,
    on mélange ensemble les colonnes d'un groupe dans les données d'évaluation (on casse leur lien avec la
    panne) et on mesure la baisse du C-index. Renvoie la baisse moyenne par groupe."""
    eva = {f["nom"]: f["eva"] for f in fenetres}
    rng = np.random.default_rng(graine)
    lignes = []
    for c in complets:
        e = eva[c["fenetre"]]
        X = c["prep"].transform(e)
        for g in noms_groupes:
            Xp = X.copy()
            ordre = rng.permutation(len(Xp))
            cols = [v for v in groupes[g] if v in Xp.columns]
            Xp[cols] = Xp[cols].iloc[ordre].reset_index(drop=True)      # X a un index 0..n-1
            lignes.append({"fenetre": c["fenetre"], "graine": c["graine"], "groupe": g,
                           "baisse": c["c_index"] - c_index(c["app"], e, c["modele"].score(Xp))})
    d = pd.DataFrame(lignes)
    return d.groupby("groupe")["baisse"].agg(["mean", "std"]).rename(
        columns={"mean": "baisse moyenne du C-index", "std": "écart-type"}).sort_values(
        "baisse moyenne du C-index", ascending=False)


def comparer_variantes(fenetres, variantes, graines, max_lignes=ECHANTILLON_ABLATION):
    """C-index de plusieurs variantes sur les fenêtres glissantes, avec le même tirage par graine.
    variantes : {nom: (variables, filtre)} ; filtre(app) -> app restreint (ex. sans les coupures de 2019).
    Renvoie une ligne par (fenêtre, graine, variante)."""
    lignes = []
    for f in fenetres:
        for graine in graines:
            for nom, (variables, filtre) in variantes.items():
                app = echantillon(filtre(f["app"]), max_lignes, graine)
                prep, m = ajuster_xgb(app, variables, graine)
                lignes.append({"fenetre": f["nom"], "graine": graine, "variante": nom, "lignes": len(filtre(f["app"])),
                               "c_index": c_index(app, f["eva"], m.score(prep.transform(f["eva"])))})
    return pd.DataFrame(lignes)
