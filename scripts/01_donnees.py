"""Étapes S1, S2, S3, S5 : chargement typé, qualité colonne par colonne, anomalies, types d'intervention,
distribution des variables construites. Écrit des tableaux Markdown dans reports/tables/.

    python scripts/01_donnees.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from settings.params import DATA_PROCESSED, FICHIER_OT
from src.data.make_dataset import load_data, verifier_schema
from src.data.preprocess import prepare, est_exclu
from src.features.variables import GROUPES, ot_visibles, preparer_ot
from src.utils.logger import logger
from src.utils.tableaux import ecrire

RACINE = Path(__file__).resolve().parents[1]
SORTIE = RACINE / "reports" / "tables"

DECISIONS = {
    "codeOT": ("garder", "identifiant ; 756 doublons (ligne avec l'unité gardée, l'autre « DD » supprimée)"),
    "codeEquipement": ("convertir en texte", "5 codes lus comme nombres par Excel ; clé de l'équipement"),
    "etatOT": ("écarter", "état administratif (décision de l'encadrant)"),
    "intervention": ("écarter", "répète typeIntervention en plus fin (106+ modalités)"),
    "typeIntervention": ("garder", "CORR = panne ; PREV et les 13 autres types servent de variables d'historique"),
    "classeIntervention": ("garder (dernière panne)", "7,3 % manquants ; sert à la nature de la dernière panne, modalités rares regroupées"),
    "zone": ("garder (catégorie)", "converti en texte (la zone « 1000 » était un nombre) ; modalités rares regroupées"),
    "fonction": ("garder (catégorie)", "154 modalités : regroupement des rares + taux de panne passé"),
    "familleEquipement": ("garder (catégorie)", "268 modalités : regroupement des rares + taux de panne passé ; sert au périmètre"),
    "entiteIntervention": ("garder pour le doublon", "sert à départager les doublons de codeOT"),
    "entiteAction": ("écarter", "répète fonction et zone"),
    "dateCreation": ("garder (date)", "date de saisie : un OT n'est visible qu'à partir de cette date"),
    "dateDebutPrevue": ("garder (date)", "date de réalisation = date de la panne"),
    "dateFinPrevue": ("écarter", "décrit l'intervention (durée)"),
    "numeroPlan": ("écarter", "vide à 78 %, préventifs seulement"),
    "coutMaintenance": ("garder (écrêté à 0, log)", "valeurs négatives mises à 0 ; très asymétrique : log1p"),
    "CoutMainDoeuvre": ("écarter", "détail de coutMaintenance"),
    "CoutMateriel": ("écarter", "détail de coutMaintenance"),
    "CoutService": ("écarter", "détail de coutMaintenance"),
    "CoutMoyen": ("écarter", "détail de coutMaintenance"),
    "DatePlanifiee": ("écarter", "décrit l'intervention"),
    "entiteEquipement": ("écarter", "vide à 72 %"),
    "SOURCE": ("écarter", "vide à 100 %"),
    "Equipement_Parent": ("garder (voisinage)", "11,9 % manquants : parent connu seulement pour une partie des équipements"),
    "Alimente_par": ("écarter", "vide à 91 % (décision de l'encadrant)"),
}

if __name__ == "__main__":
    # --- S1 : types avant / après
    brut = pd.read_excel(FICHIER_OT, nrows=2000)             # un échantillon suffit pour les types lus « par défaut »
    df = load_data()
    avant = brut.dtypes.astype(str)
    zone_mixte = pd.read_excel(FICHIER_OT, usecols=["zone", "codeEquipement"]).map(lambda v: type(v).__name__)
    t = pd.DataFrame({"type_avant (lecture par défaut)": avant, "type_après": df.dtypes.astype(str)})
    t["types_mélangés_avant"] = ""
    for c in ["zone", "codeEquipement"]:
        t.loc[c, "types_mélangés_avant"] = ", ".join(f"{k}: {v:,}" for k, v in zone_mixte[c].value_counts().items())
    ecrire(t.reset_index().rename(columns={"index": "colonne"}), SORTIE / "s1_types_avant_apres.md",
           "S1 : types avant / après la lecture typée")
    controles = verifier_schema(df)
    (SORTIE / "s1_controles_schema.json").write_text(json.dumps(controles, indent=1), encoding="utf-8")

    # --- S2 : qualité colonne par colonne
    lignes = []
    for c in df.columns:
        s = df[c]
        l = {"colonne": c, "type": str(s.dtype), "manquants_%": round(s.isna().mean() * 100, 1), "modalités_ou_valeurs_distinctes": s.nunique()}
        if str(s.dtype) == "category" or str(s.dtype) == "string":
            vc = s.value_counts(normalize=True)
            l["part_de_la_première_%"] = round(vc.iloc[0] * 100, 1) if len(vc) else np.nan
        if pd.api.types.is_numeric_dtype(s):
            l["min"], l["médiane"], l["p99"], l["max"] = s.min(), s.median(), s.quantile(.99), s.max()
        l["décision"], l["raison"] = DECISIONS[c]
        lignes.append(l)
    ecrire(pd.DataFrame(lignes), SORTIE / "s2_decisions_par_colonne.md", "S2 : qualité et décision par colonne", 1)

    d, c = df["dateDebutPrevue"], df["dateCreation"]
    q = df.duplicated(["codeEquipement", "dateDebutPrevue", "typeIntervention", "coutMaintenance"], keep=False)
    anomalies = {
        "OT": len(df), "codeOT dupliqués (lignes en trop)": int(df["codeOT"].duplicated().sum()),
        "quasi-doublons (même équipement, jour, type, coût ; lignes concernées)": int(q.sum()),
        "dont coût nul (probablement des OT distincts le même jour)": int((q & (df["coutMaintenance"] == 0)).sum()),
        "date de fin avant la date de début": int((df["dateDebutPrevue"] > df["dateFinPrevue"]).sum()),
        "saisie plus de 365 jours AVANT la réalisation (OT planifié)": int(((c.dt.normalize() - d).dt.days < -365).sum()),
        "saisie plus de 365 jours APRÈS la réalisation": int(((c.dt.normalize() - d).dt.days > 365).sum()),
        "réalisation après le 31/12/2025 (hors période)": int((d > "2025-12-31").sum()),
        "réalisation avant le 01/01/2019": int((d < "2019-01-01").sum()),
        "coût négatif": int((df["coutMaintenance"] < 0).sum()), "coût nul": int((df["coutMaintenance"] == 0).sum()),
        "coût > 100 millions": int((df["coutMaintenance"] > 1e8).sum()),
        "codes équipement lus comme nombres": 5,
    }
    ecrire(pd.DataFrame({"anomalie": anomalies.keys(), "nombre": anomalies.values()}), SORTIE / "s2_anomalies.md", "S2 : anomalies mesurées")
    # saisies en masse : jours avec plus de 1 000 OT créés
    par_jour = c.dt.normalize().value_counts()
    ecrire(par_jour[par_jour > 1000].sort_index().rename("OT saisis ce jour").reset_index().rename(columns={"dateCreation": "jour"}),
           SORTIE / "s2_saisies_en_masse.md", "S2 : jours de saisie en masse (plus de 1 000 OT créés)")

    # --- S2 : les autres types d'intervention
    ot = preparer_ot(prepare(df))
    tot = ot["typeIntervention"].value_counts()
    cutoffs = pd.date_range("2024-05-31", "2024-10-31", freq="ME")
    lift = {}
    pannes = ot[ot["typeIntervention"] == "CORR"][["codeEquipement", "date_realisation"]]
    for T in tot.index[:12]:
        a = b = n_a = n_b = 0
        for dc in cutoffs:
            v = ot_visibles(ot, dc)
            eq_all = v["codeEquipement"].unique()
            p = pannes[(pannes["date_realisation"] > dc) & (pannes["date_realisation"] <= dc + pd.Timedelta(days=30))]["codeEquipement"].unique()
            avec = v[(v["typeIntervention"] == T) & (v["date_realisation"] > dc - pd.Timedelta(days=365))]["codeEquipement"].unique()
            sans = np.setdiff1d(eq_all, avec)
            a += np.isin(avec, p).sum(); n_a += len(avec); b += np.isin(sans, p).sum(); n_b += len(sans)
        lift[T] = {"type": T, "OT": int(tot[T]), "part_%": round(tot[T] / tot.sum() * 100, 2),
                   "taux_panne_30j_avec_OT_365j_%": round(a / max(n_a, 1) * 100, 2), "taux_panne_30j_sans_%": round(b / max(n_b, 1) * 100, 2),
                   "rapport": round((a / max(n_a, 1)) / (b / max(n_b, 1)), 2)}
    ecrire(pd.DataFrame(lift.values()), SORTIE / "s2_types_intervention.md",
           "S2 : types d'intervention ; panne dans les 30 jours selon qu'un OT de ce type existe sur les 365 jours passés (6 coupures mai-oct 2024)", 2)

    # --- S3 : distribution des variables construites (entraînement, équipements du réseau)
    snap = pd.read_parquet(DATA_PROCESSED / "snapshots_v2.parquet")
    tr = snap[(snap["date_coupure"] <= "2024-10-31") & ~snap["hors_perimetre"] & snap["y_connu"]]
    lignes = []
    for g, fs in GROUPES.items():
        for f in fs:
            s = tr[f]
            if s.dtype == object or str(s.dtype) in ("category", "string"):
                vc = s.value_counts(normalize=True)
                lignes.append({"variable": f, "groupe": g, "type": "catégorie", "manquants_%": round(s.isna().mean() * 100, 1),
                               "modalités": s.nunique(), "modalités_rares_<300_lignes": int((s.value_counts() < 300).sum()),
                               "part_des_5_premières_%": round(vc.head(5).sum() * 100, 1), "traitement": "regroupement des modalités rares (ajusté sur le train) ; valeur manquante = modalité propre"})
                continue
            x = s.astype(float)
            sk = x.skew()
            lignes.append({"variable": f, "groupe": g, "type": "numérique", "manquants_%": round(x.isna().mean() * 100, 1),
                           "zéros_%": round((x == 0).mean() * 100, 1), "médiane": x.median(), "p99": x.quantile(.99), "max": x.max(), "asymétrie": sk,
                           "traitement": ("log1p pour le modèle linéaire (asymétrie > 2) ; arbres : inchangée" if sk > 2 and x.min() >= 0 else
                                          "inchangée") + ("; manquant + indicateur" if x.isna().any() else "")})
    ecrire(pd.DataFrame(lignes), SORTIE / "s3_univarie_variables.md", "S3 : distribution des variables construites (entraînement)", 2)

    # --- S5 : avant / après prétraitement
    brut_n = len(df)
    prep = prepare(df)
    ecrire(pd.DataFrame([{"étape": "OT lus", "lignes": brut_n}, {"étape": "après doublons de codeOT, hors période 2019-2025", "lignes": len(prep)},
                         {"étape": "équipements distincts", "lignes": prep["codeEquipement"].nunique()},
                         {"étape": "équipements hors périmètre (famille exclue)", "lignes": int(est_exclu(prep.drop_duplicates("codeEquipement")["familleEquipement"]).sum())}]),
           SORTIE / "s5_avant_apres.md", "S5 : avant / après prétraitement")

    # --- S4 : redondance (Spearman) et liens des catégories (V de Cramér entre elles, information mutuelle avec la cible)
    from sklearn.metrics import mutual_info_score
    from src.features.build import cramers_v, paires_redondantes
    ech = tr.sample(150_000, random_state=42)
    nums = [f for g, fs in GROUPES.items() for f in fs if f not in ("familleEquipement", "zone", "fonction", "classe_derniere_panne")]
    sp = ech[nums].rank().corr()
    paires = paires_redondantes(sp, 0.9)
    ecrire(paires, SORTIE / "s4_redondance_spearman.md", "S4 : paires de variables redondantes (|Spearman| > 0,9, échantillon d'entraînement)", 3)
    cats = ["familleEquipement", "zone", "fonction", "classe_derniere_panne"]
    cv = pd.DataFrame([{"a": a, "b": b, "V_de_Cramér": cramers_v(ech[a].fillna("?"), ech[b].fillna("?"))}
                       for i, a in enumerate(cats) for b in cats[i + 1:]])
    mi = pd.DataFrame([{"catégorie": a, "information_mutuelle_avec_la_cible": mutual_info_score(ech[a].fillna("?"), ech["y"]),
                        "modalités": ech[a].nunique()} for a in cats])
    ecrire(cv, SORTIE / "s4_cramer_categories.md", "S4 : V de Cramér entre catégories", 3)
    ecrire(mi, SORTIE / "s4_information_mutuelle.md", "S4 : information mutuelle catégorie / cible", 5)
    logger.info("tableaux S1-S5 écrits")
