"""Étapes S4, S6, S7 : stabilité des variables, ablation par groupes, importance par permutation,
tests « jamais » (sentinelle vs manquant) et encodage des catégories. TOUT sur des plis de validation.

    python scripts/03_selection.py
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from src.features.variables import GROUPES
from src.models import selection as S
from src.models.jeux import PLIS, Pretraitement, charger_snapshots, decouper_pli
from src.utils.logger import logger
from src.utils.tableaux import ecrire

SORTIE = Path(__file__).resolve().parents[1] / "reports" / "tables"
GROUPES_BASE = ["base_historique", "base_recence", "base_preventif", "base_cout", "base_contexte"]
PLIS_ABLATION = list(enumerate(PLIS))[2:]            # plis 3, 4, 5 (les plus récents)

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--iteration2", action="store_true",
                    help="après l'ajout des groupes voisinage_plus et activité : ablation par retrait seulement, sans refaire les tests S7")
    ap.add_argument("--retraits", default=None, help="groupes à retirer un par un (séparés par des virgules)")
    args = ap.parse_args()
    t0 = time.time()
    snap = charger_snapshots()

    # --- S4 : stabilité des variables numériques (AUC univarié par période, PSI 2021 -> validation)
    nums = [f for f in S.variables_des_groupes(GROUPES) if f not in S.CATEGORIES]
    periodes = {"2021": ("2021-01-01", "2021-12-31"), "2022": ("2022-01-01", "2022-12-31"),
                "2023": ("2023-01-01", "2023-12-31"), "2024": ("2024-01-01", "2024-10-31"),
                "val": ("2024-11-01", "2025-04-30")}
    stab = S.stabilite_variables(snap, nums, periodes)
    groupe_de = {f: g for g, fs in GROUPES.items() for f in fs}
    stab.insert(1, "groupe", stab["variable"].map(groupe_de))
    stab["instable"] = (~stab["signe_stable"]) | (stab["psi_premiere_derniere"] > 0.25)
    ecrire(stab, SORTIE / ("stabilite_variables_iteration2.md" if args.iteration2 else "stabilite_variables.md"),
           "Stabilité des variables (AUC univarié par période, PSI 2021 -> validation)", 3)
    logger.info(f"stabilité : {int(stab['instable'].sum())} variables instables sur {len(stab)}")

    # --- S6 : ablation par groupes (plis 3 à 5)
    detail = S.ablation_par_groupes(snap, PLIS_ABLATION, list(GROUPES), GROUPES_BASE, journal=logger.info,
                                    avec_ajouts=not args.iteration2,
                                    retraits=args.retraits.split(",") if args.retraits else None)
    resume = S.resume_ablation(detail)
    suffixe = "_iteration2" if args.iteration2 else ""
    ecrire(resume, SORTIE / f"ablation_groupes{suffixe}.md", "Ablation par groupes de variables (validation, plis 3-5, LightGBM)")
    detail.to_parquet(SORTIE / f"ablation_detail{suffixe}.parquet")

    # --- importance par permutation sur le pli principal (variables et groupes)
    train, val = decouper_pli(snap, PLIS[-1])
    complet = S.variables_des_groupes(list(GROUPES))
    prep, modele = S.ajuster(S.echantillon_negatifs(train), complet)
    imp, base = S.importance_permutation(prep, modele, val, complet)
    impg, _ = S.importance_permutation_groupes(prep, modele, val, list(GROUPES))
    ecrire(imp, SORTIE / "importance_permutation_variables.md",
           f"Importance par permutation (baisse de PR-AUC ; PR-AUC de base {base:.4f})")
    ecrire(impg, SORTIE / "importance_permutation_groupes.md", "Importance par permutation, par groupe")

    if args.iteration2:
        logger.info(f"terminé en {(time.time() - t0) / 60:.1f} min")
        sys.exit(0)

    # --- S7 : « jamais » = sentinelle 3000 contre manquant + indicateur (variables de base)
    base_feats = S.variables_des_groupes(GROUPES_BASE)
    sent = ["jours_depuis_corr", "jours_depuis_prev", "ecart_moyen_corr"]
    num_b, _ = S.separer(base_feats)
    lignes = []
    for i, pli in PLIS_ABLATION:
        tr, va = decouper_pli(snap, pli)
        tr = S.echantillon_negatifs(tr)
        # variante A : sentinelle 3000, standardisation simple (l'ancien traitement)
        A_tr, A_va = tr[num_b].copy(), va[num_b].copy()
        for c in sent:
            A_tr[c], A_va[c] = A_tr[c].fillna(3000), A_va[c].fillna(3000)
        sc = StandardScaler().fit(A_tr)
        lr = LogisticRegression(max_iter=500).fit(sc.transform(A_tr), tr["y"])
        lignes.append({"pli": i, "variante": "Logistique : sentinelle 3000",
                       **S.scores(va["y"], lr.predict_proba(sc.transform(A_va))[:, 1])})
        # variante B : manquant -> médiane + indicateur, log1p, standardisation (nouveau traitement)
        pre = Pretraitement(num_b, [], "lineaire").fit(tr)
        lr = LogisticRegression(max_iter=500).fit(pre.transform(tr), tr["y"])
        lignes.append({"pli": i, "variante": "Logistique : manquant + indicateur + log",
                       **S.scores(va["y"], lr.predict_proba(pre.transform(va))[:, 1])})
        # LightGBM : sentinelle contre manquant
        tr_s = tr.assign(**{c: tr[c].fillna(3000) for c in sent})
        va_s = va.assign(**{c: va[c].fillna(3000) for c in sent})
        pp, mm = S.ajuster(tr_s, base_feats)
        lignes.append({"pli": i, "variante": "LightGBM : sentinelle 3000", **S.scores(va["y"], S.predire(pp, mm, va_s))})
        pp, mm = S.ajuster(tr, base_feats)
        lignes.append({"pli": i, "variante": "LightGBM : manquant", **S.scores(va["y"], S.predire(pp, mm, va))})
    jam = pd.DataFrame(lignes).groupby("variante").mean(numeric_only=True).drop(columns="pli").reset_index()
    ecrire(jam, SORTIE / "test_jamais_sentinelle.md",
           "« Jamais » : sentinelle 3000 contre manquant + indicateur (moyenne des plis 3-5)")

    # --- S7 : encodage des catégories (base + catégories sous diverses formes, LightGBM)
    lignes = []
    cat3 = ["familleEquipement", "zone", "fonction"]
    for i, pli in PLIS_ABLATION:
        tr, va = decouper_pli(snap, pli)
        tr = S.echantillon_negatifs(tr)
        for nom, feats in {"base seule": base_feats,
                           "base + catégories (regroupées, natives)": base_feats + cat3,
                           "base + taux passés (sans fuite)": base_feats + GROUPES["taux_categories"],
                           "base + catégories + taux": base_feats + cat3 + GROUPES["taux_categories"]}.items():
            pp, mm = S.ajuster(tr, feats)
            lignes.append({"pli": i, "variante": nom, **S.scores(va["y"], S.predire(pp, mm, va))})
        # catégories codées en entiers sans regroupement (ancien traitement)
        n_, c_ = S.separer(base_feats + cat3)
        pre = Pretraitement(n_, c_, "ordinal", rares_min=1).fit(tr)
        m = LGBMClassifier(random_state=42, n_jobs=3, verbose=-1, **S.PARAMS_LGBM).fit(pre.transform(tr), tr["y"])
        lignes.append({"pli": i, "variante": "base + catégories en entiers (ancien)",
                       **S.scores(va["y"], m.predict_proba(pre.transform(va))[:, 1])})
    enc = pd.DataFrame(lignes).groupby("variante").mean(numeric_only=True).drop(columns="pli").reset_index()
    ecrire(enc, SORTIE / "test_encodage_categories.md", "Encodage des catégories (moyenne des plis 3-5)")

    logger.info(f"terminé en {(time.time() - t0) / 60:.1f} min")
