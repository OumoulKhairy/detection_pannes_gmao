"""Étape de combinaison des 4 agents : les apports retenus sont-ils meilleurs, pli par pli ?

Compare, sur les 5 plis du rétro-test glissant (validation uniquement, le test n'est pas lu) :
  A  variables de l'agent « features » (liste retenue)                         LightGBM, 1 graine
  B  A + variables de l'agent « données » (dépannages DEPAN, régime de saisie)  LightGBM, 1 graine
  C  B avec moyenne de 3 graines (apport de l'agent « validation »)             LightGBM, 3 graines

Règle de décision fixée à l'avance : les variables de l'agent « données » (B contre A) sont gardées si la PR-AUC
moyenne sur les plis est meilleure ET qu'elle l'est sur au moins 4 plis sur 5. La moyenne de 3 graines est toujours
gardée (elle réduit la variance du modèle, sans risque de fuite) ; C est montrée à titre d'information.

    python scripts/07_combinaison.py
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from src.models import selection as S
from src.models.incertitude import metriques_scalaires, seuil_f1
from src.models.jeux import PLIS, charger_snapshots, corriger_prior, decouper_pli
from src.utils.logger import logger
from src.utils.tableaux import ecrire

RACINE = Path(__file__).resolve().parents[1]
SORTIE = RACINE / "reports" / "tables"
GRAINES = (42, 43, 44)
TAUX_NEG = 0.25


def predire_moyenne(train, val, variables, graines):
    """Probabilités moyennes (corrigées du prior) de LightGBM entraîné avec chaque graine."""
    ent = S.echantillon_negatifs(train, TAUX_NEG)
    ps = []
    for g in graines:
        prep, m = S.ajuster(ent, variables, seed=g)
        ps.append(corriger_prior(S.predire(prep, m, val), ent["y"].mean(), train["y"].mean()))
    return np.mean(ps, axis=0)


if __name__ == "__main__":
    t0 = time.time()
    snap = charger_snapshots()
    base = json.loads((SORTIE / "variables_retenues.json").read_text(encoding="utf-8"))["variables"]
    nouvelles = S.variables_des_groupes(["depannage", "regime"])
    avec = base + [v for v in nouvelles if v not in base]
    variantes = {"A features": (base, GRAINES[:1]), "B + données (DEPAN, régime)": (avec, GRAINES[:1]),
                 "C B + 3 graines": (avec, GRAINES)}
    lignes = []
    for i, pli in enumerate(PLIS, start=1):
        train, val = decouper_pli(snap, pli)
        y = val["y"].values
        for nom, (variables, graines) in variantes.items():
            p = predire_moyenne(train, val, variables, graines)
            m = metriques_scalaires(y, p, seuil_f1(y, p))
            lignes.append({"pli": i, "variante": nom, **m})
        logger.info(f"pli {i}/5 terminé ({(time.time() - t0) / 60:.1f} min)")
    res = pd.DataFrame(lignes)
    ecrire(res, SORTIE / "combinaison_plis.md", "Combinaison des agents : 5 plis du rétro-test glissant")

    # écarts appariés par rapport à A
    piv = res.pivot(index="pli", columns="variante", values="pr_auc")
    piv_auc = res.pivot(index="pli", columns="variante", values="roc_auc")
    ecarts = []
    for nom in list(variantes)[1:]:
        d, da = piv[nom] - piv["A features"], piv_auc[nom] - piv_auc["A features"]
        ecarts.append({"variante": nom, "ecart_pr_auc_moyen": d.mean(), "plis_meilleurs_pr_auc": int((d > 0).sum()),
                       "ecart_auc_moyen": da.mean(), "plis_meilleurs_auc": int((da > 0).sum()),
                       "decision": "gardée" if d.mean() > 0 and (d > 0).sum() >= 4 else "écartée"})
    ecarts = pd.DataFrame(ecarts)
    ecrire(ecarts, SORTIE / "combinaison_decision.md", "Décision : écarts apparié PR-AUC / AUC par rapport à A")
    (SORTIE / "combinaison_choix.json").write_text(json.dumps({
        "variables": avec if ecarts.loc[0, "decision"] == "gardée" else base,
        "graines": list(GRAINES),            # la moyenne de graines réduit la variance, sans coût de fuite : toujours gardée
        "variables_ajoutees": nouvelles if ecarts.loc[0, "decision"] == "gardée" else []}, indent=1, ensure_ascii=False),
        encoding="utf-8")
    print(ecarts.to_string())
    logger.info(f"terminé en {(time.time() - t0) / 60:.1f} min")
