"""Modèle final combiné : LightGBM 3 graines sur les variables retenues (voir 07_combinaison.py).

Ordre (le test n'intervient qu'à l'étape 2, après que tout est décidé) :
  1. entraînement sur `train`, seuil = meilleur F1 sur la VALIDATION, métriques de validation avec IC (bootstrap par équipement) ;
  2. test personnel (coupures du 31/08 au 30/11/2025), lecture unique, seuil de la validation ;
  3. réentraînement sur train + validation (règle fixée à l'avance), scores du jeu d'arbitrage, sauvegarde du modèle.

    python scripts/08_final_combine.py
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import joblib
import pandas as pd

from settings.params import MODELS_DIR
from src.models.final import GRAINES, TAUX_NEG, ModeleFinal
from src.models.incertitude import bootstrap, indices_bootstrap, seuil_f1, tableau_par_famille
from src.models.jeux import charger_snapshots, decouper, selection
from src.utils.logger import logger
from src.utils.tableaux import ecrire

RACINE = Path(__file__).resolve().parents[1]
SORTIE = RACINE / "reports" / "tables"
CLES = RACINE / "data" / "reference" / "test_arbitre_cles.parquet"
B = 200


def ligne(y, p, seuil, codes):
    res, _ = bootstrap(y, p, seuil, None, indices=indices_bootstrap(codes, B=B))
    return {m: f"{res.loc[m, 'valeur']:.4f} [{res.loc[m, 'ic_bas']:.4f} ; {res.loc[m, 'ic_haut']:.4f}]"
            for m in ["pr_auc", "roc_auc", "f1", "recall_top10", "brier"]}, res["valeur"].to_dict()


if __name__ == "__main__":
    t0 = time.time()
    snap = charger_snapshots()
    variables = json.loads((SORTIE / "combinaison_choix.json").read_text(encoding="utf-8"))["variables"]
    jeux = decouper(snap)
    train, val, test = jeux["train"], jeux["val"], jeux["test"]
    logger.info(f"{len(variables)} variables | train {len(train):,} | val {len(val):,} | test {len(test):,}")

    # 1. validation
    modele = ModeleFinal(variables).fit(train)
    p_val = modele.predict_proba(val)
    seuil = seuil_f1(val["y"].values, p_val)
    tab_v, vals_v = ligne(val["y"].values, p_val, seuil, val["codeEquipement"].values)
    logger.info(f"validation : {tab_v}")

    # 2. test personnel (lecture unique)
    p_test = modele.predict_proba(test)
    tab_t, vals_t = ligne(test["y"].values, p_test, seuil, test["codeEquipement"].values)
    logger.info(f"test personnel (train seul) : {tab_t}")
    ecrire(tableau_par_famille(test, p_test, seuil), SORTIE / "final_par_famille_test.md",
           "Modèle final combiné : résultats par famille (test personnel)", 3)

    # 3. réentraînement sur train + validation, scores d'arbitrage
    plein = ModeleFinal(variables).fit(pd.concat([train, val], ignore_index=True))
    arbitre = selection(snap, "2025-08-31", "2025-11-30")
    p_arb = plein.predict_proba(arbitre)
    cles = pd.read_parquet(CLES)
    sortie = cles.merge(arbitre[["codeEquipement", "date_coupure"]].assign(score=p_arb),
                        on=["codeEquipement", "date_coupure"], how="left")
    manquants = int(sortie["score"].isna().sum())
    sortie["score"] = sortie["score"].fillna(0.0).astype(float)       # sans score = score le plus bas
    assert len(sortie) == len(cles) == 123457
    sortie[["codeEquipement", "date_coupure", "score"]].to_parquet(RACINE / "reports" / "scores_arbitre.parquet", index=False)
    tab_tp, vals_tp = ligne(test["y"].values, plein.predict_proba(test), seuil, test["codeEquipement"].values)
    ecrire(pd.DataFrame([{"modèle": "train seul", **tab_t}, {"modèle": "train + validation (livré)", **tab_tp}]),
           SORTIE / "final_resultats.md", f"Modèle final combiné ; seuil {seuil:.4f} fixé sur la validation ; valeur [IC 95 %]")
    logger.info(f"scores d'arbitrage : {len(sortie):,} lignes, {manquants} sans score ; test (train+val) {tab_tp}")

    MODELS_DIR.mkdir(exist_ok=True)
    joblib.dump({"modele": plein, "seuil": seuil, "variables": variables, "horizon_jours": 30, "graines": list(GRAINES),
                 "taux_neg": TAUX_NEG}, MODELS_DIR / "modele_final_combine.joblib")
    (RACINE / "reports" / "livrable_final.json").write_text(json.dumps({
        "modele": "LightGBM 3 graines, correction du prior", "seuil": seuil, "variables": variables,
        "validation": vals_v, "test_personnel_train_seul": vals_t, "test_personnel_train_plus_val": vals_tp,
        "temps_execution_min": round((time.time() - t0) / 60, 1)}, indent=1, ensure_ascii=False, default=float), encoding="utf-8")
    logger.info(f"terminé en {(time.time() - t0) / 60:.1f} min")
