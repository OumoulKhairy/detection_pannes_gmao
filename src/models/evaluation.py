"""Métriques d'évaluation pour des données censurées.

  - C-index (version d'Uno)  : le modèle classe-t-il bien les équipements du plus au moins risqué ?
                               0,5 = hasard, 1 = parfait. Métrique principale.
  - AUC à h jours            : sépare-t-il bien "panne avant h jours" et "pas de panne avant h jours" ?
  - Score de Brier à h jours : les probabilités sont-elles justes ? 0 = parfait, plus bas = meilleur.
  - PR-AUC à h jours         : qualité de détection de la classe rare (les pannes), sans seuil.
  - Au seuil « à risque »    : chaque mois, les 10 % d'équipements les plus risqués sont alertés.
      matrice de confusion (VP, FP, VN, FN), accuracy, précision, rappel, F1, spécificité,
      taux de faux positifs, MCC (corrélation entre alerte et panne, de -1 à 1, 0 = hasard ; robuste
      quand les pannes sont rares). L'accuracy est affichée mais trompeuse quand les pannes sont rares.
C-index, AUC et Brier corrigent la censure (IPCW) ; les métriques au seuil et la PR-AUC n'utilisent que
les lignes dont on sait s'il y a eu panne avant h jours.
"""
import numpy as np
import pandas as pd
from sksurv.metrics import brier_score, concordance_index_ipcw, cumulative_dynamic_auc
from sksurv.util import Surv

from settings.params import DUREE, EVENEMENT, HORIZONS, TAU_CINDEX, TOP_FRAC
from src.features.build import etiquette_horizon, kaplan_meier, proba_panne


def cible_sksurv(df):
    """Cible au format attendu par scikit-survival."""
    return Surv.from_arrays(df[EVENEMENT].astype(bool).to_numpy(), df[DUREE].to_numpy(float))


def c_index(df_ref, df, risque, tau=TAU_CINDEX):
    return float(concordance_index_ipcw(cible_sksurv(df_ref), cible_sksurv(df), np.asarray(risque), tau=tau)[0])


def alertes(df, risque, frac=TOP_FRAC):
    """Alerte = faire partie des frac équipements les plus risqués de sa date de coupure
    (ex aequo départagés au hasard, de façon reproductible)."""
    d = pd.DataFrame({"date": df["date_coupure"].to_numpy(), "risque": np.asarray(risque),
                      "alea": np.random.default_rng(0).random(len(df))}, index=df.index)
    d = d.sort_values(["date", "risque", "alea"], ascending=[True, False, False])
    alerte = d.groupby("date").cumcount() < d.groupby("date")["risque"].transform("size") * frac
    return alerte.reindex(df.index).to_numpy()


def metriques_seuil(df, risque, h, frac=TOP_FRAC):
    """Matrice de confusion et métriques au seuil « à risque » pour l'horizon h.
    Seules les lignes dont on sait s'il y a eu panne avant h jours sont comptées."""
    from sklearn.metrics import average_precision_score
    panne = etiquette_horizon(df, h).to_numpy()
    alerte = alertes(df, risque, frac)
    connu = ~np.isnan(panne)
    y, a, r = panne[connu] == 1, alerte[connu], np.asarray(risque)[connu]
    vp, fp = int((a & y).sum()), int((a & ~y).sum())
    fn, vn = int((~a & y).sum()), int((~a & ~y).sum())
    precision = vp / max(vp + fp, 1)
    rappel = vp / max(vp + fn, 1)
    denom = np.sqrt(float(vp + fp) * (vp + fn) * (vn + fp) * (vn + fn))
    mcc = (vp * vn - fp * fn) / denom if denom > 0 else 0.0
    return {"VP": vp, "FP": fp, "VN": vn, "FN": fn,
            "accuracy": (vp + vn) / max(len(y), 1), "precision": precision, "rappel": rappel,
            "f1": 2 * precision * rappel / max(precision + rappel, 1e-12),
            "specificite": vn / max(vn + fp, 1), "taux_faux_positifs": fp / max(vn + fp, 1), "mcc": mcc,
            "pr_auc": float(average_precision_score(y, r)) if y.any() else np.nan,
            "taux_de_pannes": float(y.mean()), "lignes_connues": int(connu.sum())}


def _risques(modele, X, horizons, tau):
    """Risque de panne à chaque horizon et à tau ; pour une règle sans probabilités, le score de la règle."""
    try:
        S = modele.survie(X, list(horizons) + [tau])
        return {h: 1 - S[:, i] for i, h in enumerate(horizons)}, 1 - S[:, -1], S[:, :-1]
    except NotImplementedError:
        s = modele.score(X)
        return {h: s for h in horizons}, s, None


def tableau_seuil(df, modele, X, horizons=HORIZONS, tau=TAU_CINDEX, frac=TOP_FRAC):
    """Une ligne par horizon : matrice de confusion et métriques au seuil « à risque »."""
    risque_h, _, _ = _risques(modele, X, horizons, tau)
    return pd.DataFrame({f"{h} jours": metriques_seuil(df, risque_h[h], h, frac) for h in horizons}).T


def evaluer(df_ref, df, modele, X, horizons=HORIZONS, tau=TAU_CINDEX, h_seuil=30):
    """Métriques principales d'un modèle sur un ensemble. df_ref = ensemble d'entraînement du modèle
    (sert à corriger la censure). Pour une règle sans probabilités, Brier vaut NaN."""
    ref, cible = cible_sksurv(df_ref), cible_sksurv(df)
    risque_h, risque_tau, S = _risques(modele, X, horizons, tau)
    brier = brier_score(ref, cible, S, horizons)[1] if S is not None else [np.nan] * len(horizons)
    out = {"c_index": float(concordance_index_ipcw(ref, cible, risque_tau, tau=tau)[0])}
    for i, h in enumerate(horizons):
        out[f"auc_{h}j"] = float(cumulative_dynamic_auc(ref, cible, risque_h[h], [h])[0][0])
        out[f"brier_{h}j"] = float(brier[i])
    for h in horizons:
        out[f"pr_auc_{h}j"] = metriques_seuil(df, risque_h[h], h)["pr_auc"]
    m = metriques_seuil(df, risque_h[h_seuil], h_seuil)
    out.update({k: m[k] for k in ["accuracy", "precision", "rappel", "f1", "specificite", "taux_faux_positifs", "mcc"]})
    out["gain"] = m["precision"] / m["taux_de_pannes"] if m["taux_de_pannes"] > 0 else np.nan
    return out


def c_index_par_date(df_ref, df, risque, tau=TAU_CINDEX):
    """C-index de chaque date de coupure : le modèle est-il stable dans le temps ?"""
    risque = pd.Series(np.asarray(risque), index=df.index)
    return pd.Series({d.date(): c_index(df_ref, g, risque.loc[g.index], tau)
                      for d, g in df.groupby("date_coupure")}, name="c_index")


def calibration(df, proba, h=30, n_groupes=10):
    """Risque prédit contre risque observé (Kaplan-Meier), par groupe de risque prédit (déciles)."""
    d = df[[DUREE, EVENEMENT]].copy()
    d["proba"] = np.asarray(proba)
    d["groupe"] = pd.qcut(d["proba"].rank(method="first"), n_groupes, labels=False) + 1
    lignes = []
    for g, part in d.groupby("groupe"):
        km = kaplan_meier(part[DUREE], part[EVENEMENT])
        lignes.append({"groupe": int(g), "lignes": len(part), "risque_predit": part["proba"].mean(),
                       "risque_observe": proba_panne(km, h)})
    return pd.DataFrame(lignes).set_index("groupe")


def evaluer_long_terme(df_ref, df, modele, X, horizons=(180, 365)):
    """AUC et Brier aux horizons longs, sur un ensemble où chaque ligne est suivie au moins h jours sans
    panne ou a eu sa panne avant h : l'état à h est alors CONNU pour toutes les lignes, pas besoin de
    corriger la censure. On calcule directement l'AUC (sklearn) et le Brier = moyenne de (P - panne)².
    df_ref n'est pas utilisé (gardé pour la même interface que evaluer)."""
    from sklearn.metrics import roc_auc_score
    S = modele.survie(X, list(horizons))
    km = kaplan_meier(df[DUREE], df[EVENEMENT])
    out = {}
    for i, h in enumerate(horizons):
        y = etiquette_horizon(df, h).to_numpy()
        connu = ~np.isnan(y)
        p = 1 - S[connu, i]
        out[f"lignes_connues_{h}j"] = int(connu.sum())
        out[f"auc_{h}j"] = float(roc_auc_score(y[connu], p))
        out[f"brier_{h}j"] = float(np.mean((p - y[connu]) ** 2))
        out[f"risque_moyen_predit_{h}j"] = float(p.mean())
        out[f"pannes_observees_{h}j"] = float(y[connu].mean())
        out[f"risque_observe_km_{h}j"] = proba_panne(km, h)
    return out


def bootstrap_equipements(df_ref, df, risque_tau, risque_30, n=200, graine=0, tau=TAU_CINDEX):
    """Intervalles de confiance à 95 % par bootstrap PAR ÉQUIPEMENT : on tire des équipements avec remise
    (toutes leurs lignes viennent ensemble, car les lignes d'un même équipement sont liées), on recalcule
    les métriques, n fois. Renvoie un tableau : valeur, borne basse (2,5 %), borne haute (97,5 %)."""
    rng = np.random.default_rng(graine)
    eq = df["codeEquipement"].to_numpy()
    codes, inverse = np.unique(eq, return_inverse=True)
    lignes_par_eq = pd.Series(np.arange(len(df))).groupby(inverse).apply(np.array).to_list()
    risque_tau, risque_30 = np.asarray(risque_tau), np.asarray(risque_30)
    ref = cible_sksurv(df_ref)

    def metriques(idx):
        part = df.iloc[idx].reset_index(drop=True)
        cible = cible_sksurv(part)
        m = metriques_seuil(part, risque_30[idx], 30)
        return {"c_index": float(concordance_index_ipcw(ref, cible, risque_tau[idx], tau=tau)[0]),
                "auc_30j": float(cumulative_dynamic_auc(ref, cible, risque_30[idx], [30])[0][0]),
                "precision_30j": m["precision"], "rappel_30j": m["rappel"], "mcc_30j": m["mcc"]}

    valeur = metriques(np.arange(len(df)))
    tirages = []
    for _ in range(n):
        choix = rng.integers(0, len(codes), len(codes))
        tirages.append(metriques(np.concatenate([lignes_par_eq[i] for i in choix])))
    t = pd.DataFrame(tirages)
    return pd.DataFrame({"valeur": valeur, "IC 95 % bas": t.quantile(0.025), "IC 95 % haut": t.quantile(0.975)})


def metriques_par_groupe(df_ref, df, risque_tau, risque_30, groupes, min_lignes=2000, tau=TAU_CINDEX):
    """C-index et métriques à 30 jours (alertes du top 10 % de chaque date, calculées sur TOUTE la
    population) pour chaque groupe d'équipements (famille, nouveaux / connus...)."""
    alerte = alertes(df, risque_30)
    panne = etiquette_horizon(df, 30).to_numpy()
    groupes = pd.Series(np.asarray(groupes), index=df.index)
    lignes = []
    for g, idx in groupes.groupby(groupes).groups.items():
        pos = df.index.get_indexer(idx)
        if len(pos) < min_lignes:
            continue
        part = df.iloc[pos]
        connu = ~np.isnan(panne[pos])
        y, a = panne[pos][connu] == 1, alerte[pos][connu]
        vp, fp, fn = int((a & y).sum()), int((a & ~y).sum()), int((~a & y).sum())
        try:
            c = c_index(df_ref, part, np.asarray(risque_tau)[pos], tau)
        except ValueError:
            c = np.nan
        lignes.append({"groupe": g, "lignes": len(pos), "taux de pannes 30 j": float(y.mean()) if len(y) else np.nan,
                       "c_index": c, "part alertée": float(a.mean()) if len(a) else np.nan,
                       "precision_30j": vp / max(vp + fp, 1), "rappel_30j": vp / max(vp + fn, 1)})
    return pd.DataFrame(lignes).set_index("groupe").sort_values("lignes", ascending=False)
