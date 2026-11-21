"""Étape S6 (suite) : applique la règle de décision (fixée à l'avance) aux résultats de 03_selection.py, puis vérifie
le jeu retenu contre le jeu complet sur les 5 plis de validation (rétro-test) et par bootstrap apparié sur le pli principal.

Règle :
  1. un groupe est RETIRÉ si l'ablation (retrait de ce seul groupe, plis 3-5) n'abaisse pas la PR-AUC moyenne
     (écart >= 0) ET ne l'abaisse dans aucun pli de plus de 0,001 ;
  2. dans les groupes gardés, une variable est RETIRÉE si sa baisse de PR-AUC par permutation est <= 0
     (aucune utilité) ;
  3. le jeu retenu est confirmé s'il n'est pas moins bon que le jeu complet de plus de 0,0005 de PR-AUC en moyenne
     sur les 5 plis ; sinon on garde le jeu complet (la parcimonie ne doit pas coûter de performance).

    python scripts/03b_choix_variables.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from src.features.variables import GROUPES
from src.models import selection as S
from src.models.incertitude import bootstrap, difference_appariee, indices_bootstrap, seuil_f1
from src.models.jeux import PLIS, charger_snapshots, decouper_pli
from src.utils.logger import logger
from src.utils.tableaux import ecrire

RACINE = Path(__file__).resolve().parents[1]
SORTIE = RACINE / "reports" / "tables"
NOUVEAUX = ["voisinage_plus", "activite"]
IMPOSES = ["base_cout"]        # décision de l'encadrant : log_cout_365j est gardée même si redondante
GROUPES_BASE = ["base_historique", "base_recence", "base_preventif", "base_cout", "base_contexte"]

def lire_md(chemin):
    """Relit un tableau Markdown écrit par src.utils.tableaux (colonnes numériques converties)."""
    lignes = [l for l in chemin.read_text(encoding="utf-8").splitlines() if l.startswith("|")]
    cols = [c.strip() for c in lignes[0].strip("|").split("|")]
    d = pd.DataFrame([[c.strip() for c in l.strip("|").split("|")] for l in lignes[2:]], columns=cols)
    for c in d.columns:
        try:
            d[c] = pd.to_numeric(d[c])
        except (ValueError, TypeError):
            pass
    return d


if __name__ == "__main__":
    # itération 1 : 14 groupes, référence = « complet » à 50 variables ; itération 2 : groupes voisinage_plus et activité
    # ajoutés, référence = « complet » à 67 variables (chaque écart est mesuré dans SON itération)
    retires, lignes = [], []
    for fichier, groupes in [("ablation_detail.parquet", [g for g in GROUPES if g not in NOUVEAUX]),
                             ("ablation_detail_iteration2.parquet", NOUVEAUX)]:
        detail = pd.read_parquet(SORTIE / fichier)
        ref = detail[detail["configuration"] == "complet"].set_index("pli")["pr_auc"]
        for g in groupes:
            d = detail[detail["configuration"] == f"retrait : {g}"].set_index("pli")["pr_auc"] - ref
            retire = bool(d.mean() >= 0 and d.min() > -0.001) and g not in IMPOSES
            lignes.append({"groupe": g, "itération": 1 if g not in NOUVEAUX else 2, "ecart_moyen_si_retire": d.mean(),
                           "pire_pli": d.min(), "décision": "RETIRER" if retire else "garder"})
            if retire:
                retires.append(g)
    ecrire(pd.DataFrame(lignes), SORTIE / "decision_groupes.md", "Décision par groupe (règle : retrait sans perte -> groupe retiré)")
    gardes = [g for g in GROUPES if g not in retires]
    imp = lire_md(SORTIE / "importance_permutation_variables.md")
    feats = S.variables_des_groupes(gardes)
    inutiles = []
    if imp is not None:
        inutiles = [v for v in imp.loc[imp["baisse_pr_auc"] <= 0.00005, "variable"] if v in feats and v != "log_cout_365j"]
        feats = [f for f in feats if f not in inutiles]
    logger.info(f"groupes retirés : {retires} | variables retirées (permutation <= 0) : {inutiles} | {len(feats)} variables")

    # confirmation sur les 5 plis
    snap = charger_snapshots()
    complet = S.variables_des_groupes(list(GROUPES))
    res = []
    for nom, fs in [("complet", complet), ("retenu", feats)]:
        r = S.evaluer_configuration(snap, list(enumerate(PLIS)), fs)
        r["jeu"] = nom
        res.append(r)
    res = pd.concat(res)
    moy = res.groupby("jeu")[["pr_auc", "roc_auc", "recall_top10"]].mean()
    ecrire(res, SORTIE / "confirmation_variables_5plis.md", "Jeu retenu contre jeu complet, 5 plis de validation")
    garde_retenu = moy.loc["retenu", "pr_auc"] >= moy.loc["complet", "pr_auc"] - 0.0005
    final = feats if garde_retenu else complet
    # bootstrap apparié sur le pli principal
    tr, va = decouper_pli(snap, PLIS[-1])
    idx = indices_bootstrap(va["codeEquipement"].values, B=100)
    tirs = {}
    for nom, fs in [("complet", complet), ("retenu", feats)]:
        p = S.predire(*S.ajuster(S.echantillon_negatifs(tr), fs), va)
        tirs[nom] = bootstrap(va["y"].values, p, seuil_f1(va["y"].values, p), None, indices=idx)[1]
    ecrire(difference_appariee(tirs["retenu"], tirs["complet"]).reset_index().rename(columns={"index": "métrique"}),
           SORTIE / "retenu_vs_complet_bootstrap.md", "Jeu retenu - jeu complet (pli principal, bootstrap apparié)")
    (SORTIE / "variables_retenues.json").write_text(json.dumps({
        "variables": final, "groupes_retires": retires, "variables_retirees_permutation": inutiles,
        "jeu_parcimonieux_confirme": bool(garde_retenu), "pr_auc_5plis": moy["pr_auc"].to_dict()}, ensure_ascii=False, indent=1), encoding="utf-8")
    logger.info(f"variables retenues : {len(final)} (parcimonieux confirmé : {garde_retenu}) ; PR-AUC 5 plis {moy['pr_auc'].to_dict()}")
