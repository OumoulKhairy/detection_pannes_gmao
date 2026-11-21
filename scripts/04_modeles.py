"""Étape S9 : stratégies de déséquilibre, comparaison des modèles avec incertitude, calibration, tableau par famille.
Pli principal de validation (coupures du 30/11/2024 au 30/04/2025). Le test n'est PAS lu ici.

    python scripts/04_modeles.py [--variables chemin_json]
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression

from src.features.variables import GROUPES
from src.models import catalogue as C
from src.models import selection as S
from src.models.incertitude import (bootstrap, courbe_calibration, difference_appariee, indices_bootstrap, seuil_f1,
                                    tableau_par_famille)
from src.models.jeux import PLIS, charger_snapshots, corriger_prior, decouper_pli, sous_echantillonner
from src.utils.logger import logger
from src.utils.tableaux import ecrire

RACINE = Path(__file__).resolve().parents[1]
SORTIE = RACINE / "reports" / "tables"
B = 100


def ligne_metriques(nom, y, p, seuil, groupes, idx):
    res, tir = bootstrap(y, p, seuil, groupes, indices=idx)
    d = {"modèle": nom}
    for m in ["pr_auc", "roc_auc", "recall_top10", "brier", "f1"]:
        d[m] = f"{res.loc[m, 'valeur']:.4f} [{res.loc[m, 'ic_bas']:.4f} ; {res.loc[m, 'ic_haut']:.4f}]"
    return d, tir


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--variables", default=str(SORTIE / "variables_retenues.json"))
    a = ap.parse_args()
    t0 = time.time()
    snap = charger_snapshots()
    variables = json.loads(Path(a.variables).read_text(encoding="utf-8"))["variables"]
    train, val = decouper_pli(snap, PLIS[-1])
    pi_val_train = train["y"].mean()
    idx = indices_bootstrap(val["codeEquipement"].values, B=B)
    yv = val["y"].values
    logger.info(f"train {len(train):,} ({pi_val_train:.2%} de pannes) | val {len(val):,} ({yv.mean():.2%}) | {len(variables)} variables")

    # ------------------------------------------------------------------ 1. stratégies de déséquilibre (LightGBM)
    sorties, lignes, tirs = {}, [], {}
    t_s = time.time()
    # (a) 50/50
    tr = sous_echantillonner(train)
    m = C.lightgbm(variables).fit(tr, tr["y"])
    sorties["Sous-échantillonnage 50/50, prior corrigé"] = corriger_prior(m.predict_proba(val)[:, 1], .5, pi_val_train)
    sorties["Sous-échantillonnage 50/50, brut"] = m.predict_proba(val)[:, 1]
    # (b) 25 % des négatifs
    tr = S.echantillon_negatifs(train, .25)
    m = C.lightgbm(variables).fit(tr, tr["y"])
    pi_tr = tr["y"].mean()
    sorties["25 % des négatifs, prior corrigé"] = corriger_prior(m.predict_proba(val)[:, 1], pi_tr, pi_val_train)
    # (c) poids de classes (toutes les lignes)
    w = np.where(train["y"] == 1, (train["y"] == 0).sum() / (train["y"] == 1).sum(), 1.0)
    m = C.lightgbm(variables)
    m.fit(train, train["y"], algo__sample_weight=w)
    p_w = m.predict_proba(val)[:, 1]
    sorties["Poids de classes (toutes les lignes), prior corrigé"] = corriger_prior(p_w, .5, pi_val_train)
    # (d) entraînement complet, sans correction
    m = C.lightgbm(variables).fit(train, train["y"])
    sorties["Entraînement complet (sans poids)"] = m.predict_proba(val)[:, 1]
    # (e) complet + calibration isotonique sur les 3 derniers mois de l'entraînement
    dern = train["date_coupure"].sort_values().unique()
    coupe = dern[-3]
    ent, cal = train[train["date_coupure"] < coupe], train[train["date_coupure"] >= coupe]
    m = C.lightgbm(variables).fit(ent, ent["y"])
    iso = IsotonicRegression(out_of_bounds="clip", y_min=1e-6).fit(m.predict_proba(cal)[:, 1], cal["y"])
    sorties["Complet + calibration isotonique (3 derniers mois du train)"] = iso.predict(m.predict_proba(val)[:, 1])
    logger.info(f"stratégies : {(time.time() - t_s) / 60:.1f} min")
    for nom, p in sorties.items():
        seuil = seuil_f1(yv, p)
        l, tir = ligne_metriques(nom, yv, p, seuil, val["codeEquipement"].values, idx)
        lignes.append(l)
        tirs[nom] = tir
    ecrire(pd.DataFrame(lignes), SORTIE / "strategies_desequilibre.md",
           f"Stratégies de déséquilibre (LightGBM, validation {len(val):,} lignes, IC 95 % bootstrap par équipement)")

    # choix de la stratégie : la moins coûteuse dont le PR-AUC est à moins de 0,003 du meilleur (règle fixée à l'avance)
    pr = {n: t["pr_auc"].mean() for n, t in tirs.items()}
    meilleur = max(pr.values())
    ordre = ["Sous-échantillonnage 50/50, prior corrigé", "25 % des négatifs, prior corrigé",
             "Poids de classes (toutes les lignes), prior corrigé", "Entraînement complet (sans poids)",
             "Complet + calibration isotonique (3 derniers mois du train)"]
    strategie = next(n for n in ordre if pr[n] >= meilleur - 0.003)
    logger.info(f"stratégie retenue : {strategie}")
    taux_neg = {"Sous-échantillonnage 50/50, prior corrigé": None, "25 % des négatifs, prior corrigé": .25}.get(strategie)
    tr = sous_echantillonner(train) if "50/50" in strategie else (S.echantillon_negatifs(train, .25) if taux_neg else train)
    pi_tr = tr["y"].mean()

    # ------------------------------------------------------------------ 2. comparaison des modèles
    lignes, probas, tirs_m, temps = [], {}, {}, {}
    for nom, (modele, famille) in C.catalogue(variables).items():
        t1 = time.time()
        modele.fit(tr, tr["y"])
        p = corriger_prior(modele.predict_proba(val)[:, 1], pi_tr, pi_val_train) if pi_tr != pi_val_train else modele.predict_proba(val)[:, 1]
        temps[nom] = time.time() - t1
        probas[nom] = p
        seuil = seuil_f1(yv, p)
        l, tir = ligne_metriques(nom, yv, p, seuil, val["codeEquipement"].values, idx)
        l.update({"famille": famille, "seuil": round(seuil, 4), "temps_s": round(temps[nom])})
        lignes.append(l)
        tirs_m[nom] = tir
        logger.info(f"{nom:42s} PR-AUC {tir['pr_auc'].mean():.4f} | {temps[nom]:.0f}s")
    ecrire(pd.DataFrame(lignes), SORTIE / "modeles_comparaison.md",
           f"Comparaison des modèles (validation, stratégie : {strategie}), valeur [IC 95 %]")
    ref = "LightGBM"
    diffs = []
    for nom in tirs_m:
        if nom != ref:
            d = difference_appariee(tirs_m[nom], tirs_m[ref]).loc[["pr_auc", "roc_auc", "recall_top10"]].reset_index()
            d.insert(0, "modèle", nom)
            diffs.append(d.rename(columns={"index": "métrique"}))
    ecrire(pd.concat(diffs), SORTIE / "modeles_differences_vs_lightgbm.md",
           "Écart de chaque modèle à LightGBM (bootstrap apparié : « significatif » si l'IC exclut 0)")

    # ------------------------------------------------------------------ 3. calibration et familles du meilleur modèle
    meilleur_nom = max(tirs_m, key=lambda n: tirs_m[n]["pr_auc"].mean() if n != "Référence (taux moyen)" else -1)
    p = probas[meilleur_nom]
    cal = courbe_calibration(yv, p).reset_index()
    ecrire(cal, SORTIE / "calibration_meilleur_modele.md", f"Calibration par décile de score : {meilleur_nom}", 5)
    fam = tableau_par_famille(val, p, seuil_f1(yv, p))
    ecrire(fam, SORTIE / "resultats_par_famille.md", f"Résultats par famille d'équipements : {meilleur_nom} (validation)", 3)
    pd.DataFrame({k: v for k, v in probas.items()}).assign(
        y=yv, codeEquipement=val["codeEquipement"].values).to_parquet(RACINE / "data" / "processed" / "probas_val_modeles.parquet")
    (SORTIE / "choix_modelisation.json").write_text(json.dumps(
        {"strategie": strategie, "meilleur_modele": meilleur_nom, "temps_min": (time.time() - t0) / 60},
        ensure_ascii=False, indent=1), encoding="utf-8")
    logger.info(f"terminé en {(time.time() - t0) / 60:.1f} min")
