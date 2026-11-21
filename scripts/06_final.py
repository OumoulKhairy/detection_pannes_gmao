"""Étape finale : modèle optimisé, seuil fixé sur la validation, rétro-test glissant, test personnel, scores d'arbitrage.

Ordre (le test n'intervient qu'à l'étape 3, après que tout est décidé) :
  1. entraînement sur `train`, seuil de décision = meilleur F1 sur la VALIDATION, métriques de validation avec IC ;
  2. rétro-test glissant (5 plis temporels) du modèle final contre trois références ;
  3. test personnel (coupures du 31/08 au 30/11/2025) : une seule lecture, seuil de la validation ;
  4. modèle final réentraîné sur train + validation (règle fixée à l'avance : plus de données récentes, mêmes
     réglages), scores pour toutes les lignes du jeu d'arbitrage -> reports/scores_arbitre.parquet.

    python scripts/06_final.py
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import joblib
import numpy as np
import pandas as pd

from settings.params import MODELS_DIR
from src.models import catalogue as C
from src.models import selection as S
from src.models.incertitude import (bootstrap, courbe_calibration, indices_bootstrap, metriques_scalaires, seuil_f1,
                                    tableau_par_famille)
from src.models.jeux import PLIS, charger_snapshots, corriger_prior, decouper, decouper_pli, selection, sous_echantillonner
from src.utils.logger import logger
from src.utils.tableaux import ecrire

RACINE = Path(__file__).resolve().parents[1]
SORTIE = RACINE / "reports" / "tables"
CLES = Path(r"C:\Users\BachirTraore\Desktop\detection_pannes_gmao\data\reference\test_arbitre_cles.parquet")
B = 200


def construire(nom, variables, params):
    return {"LightGBM": lambda: C.lightgbm(variables, **params),
            "Vote (logistique + forêt + LightGBM)": lambda: C.vote(variables, params),
            "Stacking (forêt + LightGBM + XGBoost)": lambda: C.stacking(variables, params)}[nom]()


def echantillon(df, taux_neg):
    return sous_echantillonner(df) if taux_neg is None else S.echantillon_negatifs(df, taux_neg)


def entrainer_et_predire(nom, variables, params, taux_neg, train, cibles):
    """Entraîne sur `train` (sous-échantillonné selon taux_neg), renvoie les probabilités corrigées du prior
    pour chaque tableau de `cibles`."""
    tr = echantillon(train, taux_neg)
    m = construire(nom, variables, params).fit(tr, tr["y"])
    return [corriger_prior(m.predict_proba(c)[:, 1], tr["y"].mean(), train["y"].mean()) for c in cibles], m


def tableau(nom, y, p, seuil, grp, idx):
    res, _ = bootstrap(y, p, seuil, grp, indices=idx)
    return {m: f"{res.loc[m, 'valeur']:.4f} [{res.loc[m, 'ic_bas']:.4f} ; {res.loc[m, 'ic_haut']:.4f}]"
            for m in ["pr_auc", "roc_auc", "f1", "recall_top10", "brier"]}, res["valeur"].to_dict()


if __name__ == "__main__":
    t0 = time.time()
    snap = charger_snapshots()
    cfg = json.loads((SORTIE / "choix_final.json").read_text(encoding="utf-8"))
    variables = json.loads((SORTIE / "variables_retenues.json").read_text(encoding="utf-8"))["variables"]
    hp = json.loads((SORTIE / "meilleurs_hyperparametres.json").read_text(encoding="utf-8"))
    params, taux_neg, nom = ({**S.PARAMS_LGBM, **hp["params"]} if cfg["optimise"] else {}), \
        (hp["taux_neg"] if cfg["optimise"] else 0.25), cfg["modele"]
    logger.info(f"modèle final : {nom} | optimisé : {cfg['optimise']} | taux_neg {taux_neg} | {len(variables)} variables")

    jeux = decouper(snap)
    train, val, test = jeux["train"], jeux["val"], jeux["test"]

    # 1. validation -------------------------------------------------------------------------------------------
    (p_val, p_test), modele = entrainer_et_predire(nom, variables, params, taux_neg, train, [val, test])
    yv, yt = val["y"].values, test["y"].values
    seuil = seuil_f1(yv, p_val)
    idx_v = indices_bootstrap(val["codeEquipement"].values, B=B)
    tab_v, valeurs_v = tableau(nom, yv, p_val, seuil, None, idx_v)
    logger.info(f"validation : {tab_v}")

    # 2. rétro-test glissant ----------------------------------------------------------------------------------
    lignes = []
    for i, pli in enumerate(PLIS, start=1):
        tr_, va_ = decouper_pli(snap, pli)
        (pf,), _ = entrainer_et_predire("LightGBM", variables, params if cfg["optimise"] else {}, taux_neg, tr_, [va_])   # LightGBM sert de substitut du stacking (coût)
        base_vars = S.variables_des_groupes(["base_historique", "base_recence", "base_preventif", "base_cout", "base_contexte"])
        (pb,), _ = entrainer_et_predire("LightGBM", base_vars, {}, 0.25, tr_, [va_])
        for etiquette, p in [("LightGBM, variables retenues (substitut du modèle final)", pf), ("LightGBM variables de base, réglages par défaut", pb),
                             ("référence : taux moyen", np.full(len(va_), tr_["y"].mean()))]:
            s = seuil_f1(va_["y"].values, p) if not etiquette.startswith("réf") else 0.5
            m = metriques_scalaires(va_["y"].values, p, s)
            lignes.append({"pli": i, "validation": f"{pli[1]} -> {pli[2]}", "n": len(va_), "taux_pannes": va_["y"].mean(),
                           "modèle": etiquette, **m})
    retro = pd.DataFrame(lignes)
    ecrire(retro, SORTIE / "retro_test_glissant.md", "Rétro-test glissant (5 plis temporels)")
    resume = retro.groupby("modèle")[["pr_auc", "roc_auc", "recall_top10", "brier"]].agg(["mean", "std"]).round(4)
    resume.columns = [f"{a}_{b}" for a, b in resume.columns]
    ecrire(resume.reset_index(), SORTIE / "retro_test_resume.md", "Rétro-test glissant : moyenne et écart-type sur 5 plis")

    # 3. test personnel (lecture unique) ----------------------------------------------------------------------
    idx_t = indices_bootstrap(test["codeEquipement"].values, B=B)
    tab_t, valeurs_t = tableau(nom, yt, p_test, seuil, None, idx_t)
    logger.info(f"test personnel (modèle entraîné sur train seul) : {tab_t}")
    ecrire(pd.DataFrame([{"ensemble": "validation", **tab_v}, {"ensemble": "test personnel", **tab_t}]),
           SORTIE / "resultats_finaux.md", f"Modèle final ({nom}) ; seuil {seuil:.4f} fixé sur la validation ; valeur [IC 95 %]")
    ecrire(courbe_calibration(yv, p_val).reset_index(), SORTIE / "calibration_finale_validation.md", "Calibration finale (validation)", 5)
    ecrire(courbe_calibration(yt, p_test).reset_index(), SORTIE / "calibration_finale_test.md", "Calibration finale (test personnel)", 5)
    ecrire(tableau_par_famille(test, p_test, seuil), SORTIE / "resultats_par_famille_test.md", "Résultats par famille (test personnel)", 3)

    # 4. modèle final sur train + validation, scores d'arbitrage ------------------------------------------------
    plein = pd.concat([train, val], ignore_index=True)
    cles = pd.read_parquet(CLES)
    arbitre = selection(snap, "2025-08-31", "2025-11-30")          # mêmes lignes que le test personnel
    (p_arb, p_test_plein), m_plein = entrainer_et_predire(nom, variables, params, taux_neg, plein, [arbitre, test])
    sc = arbitre[["codeEquipement", "date_coupure"]].assign(score=p_arb)
    sortie = cles.merge(sc, on=["codeEquipement", "date_coupure"], how="left")
    manquants = int(sortie["score"].isna().sum())
    sortie["score"] = sortie["score"].fillna(0.0).astype(float)      # G3 : sans score = score le plus bas
    assert len(sortie) == len(cles) == 123457
    (RACINE / "reports").mkdir(exist_ok=True)
    sortie[["codeEquipement", "date_coupure", "score"]].to_parquet(RACINE / "reports" / "scores_arbitre.parquet", index=False)
    tab_tp, valeurs_tp = tableau(nom + " (train+val)", yt, p_test_plein, seuil, None, idx_t)
    ecrire(pd.DataFrame([{"modèle": "entraîné sur train seul", **tab_t}, {"modèle": "entraîné sur train + validation (arbitrage)", **tab_tp}]),
           SORTIE / "test_personnel_train_vs_trainval.md", "Test personnel : effet du réentraînement sur train + validation (information)")
    logger.info(f"scores d'arbitrage : {len(sortie):,} lignes, {manquants} sans score ; test (train+val) {tab_tp}")

    MODELS_DIR.mkdir(exist_ok=True)
    joblib.dump({"modele": m_plein, "seuil": seuil, "variables": variables, "nom": nom, "params": params,
                 "taux_neg": taux_neg}, MODELS_DIR / "modele_final_features.joblib")

    livrable = {"agent": "features", "seuil": seuil, "modele": nom + (" (optimisé)" if cfg["optimise"] else ""),
                "variables": variables, "n_variables": len(variables), "hyperparametres": params, "taux_negatifs_gardes": taux_neg,
                "validation": valeurs_v, "test_personnel": valeurs_t, "test_personnel_modele_train_plus_val": valeurs_tp,
                "scores_arbitre": str(RACINE / "reports" / "scores_arbitre.parquet"),
                "temps_execution_min": cfg.get("temps_total_min")}
    (RACINE / "reports" / "livrable_agent.json").write_text(json.dumps(livrable, indent=1, ensure_ascii=False, default=float), encoding="utf-8")
    logger.info(f"terminé en {(time.time() - t0) / 60:.1f} min")
