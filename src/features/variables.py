"""Feature engineering v2 : variables à une date de coupure, regroupées par GROUPES (pour l'ablation).

Règle anti-fuite (identique à build.py) : à la date de coupure d, on n'utilise que les OT réalisés au plus
tard le jour d ET saisis au plus tard le jour d (`date_connue` <= d). Les valeurs « jamais » restent MANQUANTES
(NaN) avec un indicateur, au lieu de la valeur sentinelle 3000.

Chaque variable est rattachée à un groupe (GROUPES) avec son hypothèse métier (HYPOTHESES).
"""
import numpy as np
import pandas as pd

from settings.params import TYPE_PANNE, TYPE_PREVENTIF, TROU_DEBUT, TROU_FIN
from src.data.preprocess import est_exclu
from src.utils.logger import logger

EQ = "codeEquipement"
R = "date_realisation"
CLASSES_GRAVITE = ["ELEC", "POSTE", "BT_AER", "MECA", "ENTRET", "DEPAN", "MAINT", "HTA_S", "HTA_A"]

# ----------------------------------------------------------------------------
# Groupes de variables et hypothèses métier
# ----------------------------------------------------------------------------
GROUPES = {
    "base_historique": ["n_corr_7j", "n_corr_30j", "n_corr_90j", "n_corr_365j", "n_corr_total"],
    "base_recence": ["jours_depuis_corr", "jamais_corr", "ecart_moyen_corr"],
    "base_preventif": ["n_prev_365j", "n_prev_total", "jours_depuis_prev", "jamais_prev"],
    "base_cout": ["log_cout_365j"],
    "base_contexte": ["anciennete_jours", "mois", "parent_corr_90j"],
    "tendance": ["n_corr_180j", "n_corr_730j", "accel_30_90", "accel_90_365", "delta_90_precedent"],
    "decroissance": ["decay_30", "decay_90", "decay_365"],
    "regularite": ["ecart_std_corr", "ecart_dernier", "retard_relatif", "cv_ecart", "n_jours_panne_365"],
    "gravite": ["log_cout_moyen_corr", "log_cout_derniere_panne", "classe_derniere_panne", "delai_saisie_moyen"],
    "autres_ot": ["n_autres_365j", "jours_depuis_autre", "jours_depuis_dernier_ot"],
    "saisonnalite": ["n_corr_meme_periode_an_passe", "n_corr_saison_hist"],
    "categories": ["familleEquipement", "zone", "fonction"],
    "taux_categories": ["taux_famille_365", "taux_fonction_365", "taux_zone_365", "taux_famille_30j", "taux_zone_30j"],
    "voisinage": ["enfants_corr_90j", "freres_corr_90j", "poste_taux_90j", "poste_n_equip"],
    # --- deuxième itération (après l'ablation : voisinage, catégories, activité récente sont les plus utiles)
    "voisinage_plus": ["freres_corr_30j", "freres_corr_365j", "poste_taux_30j", "poste_taux_365j",
                       "fonction_taux_30j", "fonction_taux_90j", "fonction_famille_taux_90j"],
    "activite": ["n_ot_30j", "n_ot_90j", "n_ot_365j", "decay_prev_90", "decay_180"],
    # --- combinaison des agents : apports de l'agent « données » (classe d'intervention, régime de saisie)
    "depannage": ["n_depan_90j", "n_depan_365j", "jours_depuis_depan", "part_depan_365j"],
    "regime": ["avant_rattrapage"],
}
REGIME = pd.Timestamp("2024-10-01")   # après le rattrapage de saisie de juillet-septembre 2024 (étude des données)
FEATURES_V2_NUM = [f for g, fs in GROUPES.items() for f in fs if g != "categories" and f != "classe_derniere_panne"]
FEATURES_V2_CAT = ["familleEquipement", "zone", "fonction", "classe_derniere_panne"]

HYPOTHESES = {
    "n_corr_*j / n_corr_total": "Une panne récente ou fréquente annonce la suivante (équipement fragile).",
    "jours_depuis_corr, jamais_corr": "Le risque dépend du temps écoulé ; « jamais en panne » est un cas à part (manquant + indicateur).",
    "ecart_moyen_corr": "Rythme moyen des pannes ; manquant si moins de 2 jours de panne.",
    "n_prev_365j, jours_depuis_prev": "Une maintenance préventive récente réduit (ou signale) le risque.",
    "log_cout_365j": "Des pannes coûteuses traduisent des pannes graves.",
    "n_corr_180j, n_corr_730j, accel_*, delta_90": "Tendance : des pannes qui s'accélèrent signalent une dégradation.",
    "decay_30/90/365": "Mémoire à décroissance exponentielle : une panne pèse moins avec l'âge, sans coupure brutale des fenêtres.",
    "ecart_std_corr, cv_ecart, retard_relatif": "Régularité : un équipement qui panne à rythme régulier est « en retard » quand son délai habituel est dépassé.",
    "log_cout_moyen_corr, log_cout_derniere_panne, classe_derniere_panne": "Gravité et nature de la dernière panne.",
    "delai_saisie_moyen": "Qualité de saisie (candidate : instable à cause des saisies en masse de 2024).",
    "n_autres_365j, jours_depuis_autre, jours_depuis_dernier_ot": "Les travaux / améliorations / projets signalent un équipement en attention ; l'activité récente de la GMAO.",
    "n_corr_meme_periode_an_passe, n_corr_saison_hist": "Saisonnalité propre à l'équipement (orages, chaleur) : pannes dans la même fenêtre de 30 jours les années précédentes.",
    "taux_famille/zone_30j": "Choc local récent : pannes moyennes du dernier mois dans la même famille / zone (orage, coupure de zone).",
    "taux_famille/fonction/zone_365": "Encodage sans fuite des catégories à forte cardinalité : nombre moyen de mois avec panne sur 365 j (lissé) des équipements de la même catégorie, passé seul.",
    "enfants_corr_90j, freres_corr_90j, poste_taux_90j, poste_n_equip": "Voisinage réseau : pannes des équipements enfants, des équipements de même parent / même poste (code[:6]).",
}


def preparer_ot(ot):
    """Colonnes auxiliaires (sans aucune fuite : propres à chaque OT) : coût positif, délai de saisie, poste."""
    ot = ot.copy()
    ot["cout"] = ot["coutMaintenance"].fillna(0).clip(lower=0)
    saisie = pd.to_datetime(ot["dateCreation"]).dt.normalize()
    ot["delai_saisie"] = (saisie - ot[R]).dt.days.clip(lower=0, upper=365)
    ot["classe_g"] = ot["classeIntervention"].where(ot["classeIntervention"].isin(CLASSES_GRAVITE), "AUTRE")
    ot.loc[ot["classeIntervention"].isna(), "classe_g"] = np.nan
    return ot


def _poste(codes):
    """Poste = 6 premiers caractères du code pour les codes de la forme « LM0421… » (lettres + 4 chiffres)."""
    c = pd.Series(np.asarray(codes, dtype=object), index=codes)
    ok = c.str.match(r"^[A-Z]{2}\d{4}", na=False)
    return c.str[:6].where(ok)


def ot_visibles(ot, d):
    """OT réalisés au plus tard le jour d et déjà saisis le jour d."""
    return ot[(ot[R] <= d) & (ot["date_connue"] <= d)]


def _somme_par_equipement(valeurs, codes):
    return pd.Series(valeurs).groupby(np.asarray(codes)).sum()


def variables_a_date(ot, d):
    """Une ligne par équipement connu le jour d, avec toutes les variables v2. `ot` doit avoir été passé par
    `preparer_ot`."""
    d = pd.Timestamp(d)
    v = ot_visibles(ot, d)
    corr = v[v["typeIntervention"] == TYPE_PANNE].sort_values([EQ, R])
    prev = v[v["typeIntervention"] == TYPE_PREVENTIF]
    autre = v[~v["typeIntervention"].isin([TYPE_PANNE, TYPE_PREVENTIF])]
    j = lambda n: pd.Timedelta(days=n)
    age = (d - corr[R]).dt.days.values                       # âge (jours) de chaque panne connue

    res = pd.DataFrame(index=pd.Index(v[EQ].unique(), name=EQ))
    res["anciennete_jours"] = (d - v.groupby(EQ)["date_connue"].min()).dt.days

    # --- base : historique, récence, préventif, coût
    for w in (7, 30, 90, 180, 365, 730):
        res[f"n_corr_{w}j"] = corr[corr[R] > d - j(w)].groupby(EQ).size()
    res["n_corr_total"] = corr.groupby(EQ).size()
    res["n_prev_365j"] = prev[prev[R] > d - j(365)].groupby(EQ).size()
    res["n_prev_total"] = prev.groupby(EQ).size()
    res["jours_depuis_corr"] = (d - corr.groupby(EQ)[R].max()).dt.days          # NaN si jamais
    res["jours_depuis_prev"] = (d - prev.groupby(EQ)[R].max()).dt.days          # NaN si jamais
    cout365 = corr[corr[R] > d - j(365)].groupby(EQ)["cout"].sum()
    res["log_cout_365j"] = np.log1p(cout365)

    cnt = [c for c in res.columns if c.startswith("n_")]
    res[cnt] = res[cnt].fillna(0).astype(int)
    res["log_cout_365j"] = res["log_cout_365j"].fillna(0)
    res["jamais_corr"] = (res["n_corr_total"] == 0).astype(int)
    res["jamais_prev"] = (res["n_prev_total"] == 0).astype(int)
    res["mois"] = d.month

    # --- régularité : écarts entre jours de panne distincts
    cj = corr[[EQ, R]].drop_duplicates()
    ecart = cj.groupby(EQ)[R].diff().dt.days
    g = pd.DataFrame({EQ: cj[EQ].values, "e": ecart.values}).dropna()
    gg = g.groupby(EQ)["e"]
    nj = cj.groupby(EQ).size()
    res["ecart_moyen_corr"] = (((cj.groupby(EQ)[R].max() - cj.groupby(EQ)[R].min()).dt.days) / (nj - 1)).where(nj >= 2)
    res["ecart_std_corr"] = gg.std().where(gg.count() >= 2)                       # >= 3 jours de panne
    res["ecart_dernier"] = gg.last()
    res["cv_ecart"] = res["ecart_std_corr"] / res["ecart_moyen_corr"].where(res["ecart_moyen_corr"] > 0)
    res["retard_relatif"] = res["jours_depuis_corr"] / res["ecart_moyen_corr"].where(res["ecart_moyen_corr"] > 0)
    res["n_jours_panne_365"] = cj[cj[R] > d - j(365)].groupby(EQ).size()
    res["n_jours_panne_365"] = res["n_jours_panne_365"].fillna(0).astype(int)

    # --- tendance
    res["accel_30_90"] = (res["n_corr_30j"] + .5) / ((res["n_corr_90j"] - res["n_corr_30j"]) / 2 + .5)
    res["accel_90_365"] = (res["n_corr_90j"] + .5) / ((res["n_corr_365j"] - res["n_corr_90j"]) * 90 / 275 + .5)
    res["delta_90_precedent"] = res["n_corr_90j"] - (res["n_corr_180j"] - res["n_corr_90j"])

    # --- décroissance exponentielle
    for tau in (30, 90, 365):
        res[f"decay_{tau}"] = _somme_par_equipement(np.exp(-age / tau), corr[EQ].values)
        res[f"decay_{tau}"] = res[f"decay_{tau}"].fillna(0.0)

    # --- gravité
    dernier = corr.groupby(EQ).tail(1).set_index(EQ)
    res["log_cout_derniere_panne"] = np.log1p(dernier["cout"])
    res["classe_derniere_panne"] = dernier["classe_g"]
    res["log_cout_moyen_corr"] = np.log1p(corr.groupby(EQ)["cout"].mean())
    res["delai_saisie_moyen"] = corr[corr[R] > d - j(365)].groupby(EQ)["delai_saisie"].mean()

    # --- autres types d'OT
    res["n_autres_365j"] = autre[autre[R] > d - j(365)].groupby(EQ).size()
    res["n_autres_365j"] = res["n_autres_365j"].fillna(0).astype(int)
    res["jours_depuis_autre"] = (d - autre.groupby(EQ)[R].max()).dt.days
    res["jours_depuis_dernier_ot"] = (d - v.groupby(EQ)[R].max()).dt.days

    # --- dépannages : pannes de classe « DEPAN » (intervention d'urgence). La classe d'intervention est informative
    #     (V de Cramér 0,44 avec la récidive à 30 jours, étude des données de l'agent « données »)
    dep = corr[corr["classeIntervention"].astype("string") == "DEPAN"]
    age_d = (d - dep[R]).dt.days
    res["n_depan_90j"] = dep[age_d < 90].groupby(EQ).size().reindex(res.index).fillna(0).astype(int)
    res["n_depan_365j"] = dep[age_d < 365].groupby(EQ).size().reindex(res.index).fillna(0).astype(int)
    res["jours_depuis_depan"] = (d - dep.groupby(EQ)[R].max()).dt.days          # NaN si jamais
    res["part_depan_365j"] = (res["n_depan_365j"] / res["n_corr_365j"]).where(res["n_corr_365j"] > 0)

    # --- régime de visibilité : avant le rattrapage de saisie de 2024, l'historique visible des régions est incomplet
    res["avant_rattrapage"] = int(d < REGIME)

    # --- saisonnalité propre à l'équipement : mêmes 30 jours (d, d+30] aux années précédentes
    saison = np.zeros(len(corr), dtype=int)
    for k in range(1, 7):
        debut = d - j(365 * k)
        saison += ((corr[R] > debut) & (corr[R] <= debut + j(30))).values.astype(int)
    res["n_corr_saison_hist"] = _somme_par_equipement(saison, corr[EQ].values)
    res["n_corr_saison_hist"] = res["n_corr_saison_hist"].reindex(res.index).fillna(0).astype(int)
    an = corr[(corr[R] > d - j(365)) & (corr[R] <= d - j(335))].groupby(EQ).size()
    res["n_corr_meme_periode_an_passe"] = an.reindex(res.index).fillna(0).astype(int)

    # --- descriptions de l'équipement (dernière valeur connue) et parent
    for col in ("familleEquipement", "zone", "fonction", "Equipement_Parent"):
        res[col] = v.dropna(subset=[col]).groupby(EQ)[col].last()

    # --- encodage sans fuite : mois avec panne sur 365 j, moyenne par catégorie (lissée vers la moyenne générale)
    mois_panne = corr[corr[R] > d - j(365)].assign(m=lambda x: ((d - x[R]).dt.days // 30))
    nm = mois_panne.drop_duplicates([EQ, "m"]).groupby(EQ).size()
    res["_nm"] = nm.reindex(res.index).fillna(0)
    glob = res["_nm"].mean()
    for nom, col in (("taux_famille_365", "familleEquipement"), ("taux_fonction_365", "fonction"),
                     ("taux_zone_365", "zone")):
        s = res.groupby(col, dropna=False)["_nm"].agg(["sum", "count"])
        lisse = (s["sum"] + 20 * glob) / (s["count"] + 20)
        res[nom] = res[col].map(lisse) if res[col].notna().any() else glob
        res[nom] = res[nom].fillna(glob)

    res["taux_famille_30j"] = res.groupby("familleEquipement", dropna=False)["n_corr_30j"].transform("mean")
    res["taux_zone_30j"] = res.groupby("zone", dropna=False)["n_corr_30j"].transform("mean")

    # --- activité : tous types d'OT confondus, et mémoire du préventif
    for w in (30, 90, 365):
        res[f"n_ot_{w}j"] = v[v[R] > d - j(w)].groupby(EQ).size()
        res[f"n_ot_{w}j"] = res[f"n_ot_{w}j"].fillna(0).astype(int)
    age_p = (d - prev[R]).dt.days.values
    res["decay_prev_90"] = _somme_par_equipement(np.exp(-age_p / 90), prev[EQ].values).reindex(res.index).fillna(0.0)
    res["decay_180"] = _somme_par_equipement(np.exp(-age / 180), corr[EQ].values).reindex(res.index).fillna(0.0)

    # --- voisinage réseau
    res["parent_corr_90j"] = res["Equipement_Parent"].map(res["n_corr_90j"]).fillna(0).astype(int)
    s_par = res.groupby("Equipement_Parent")["n_corr_90j"].sum()
    res["enfants_corr_90j"] = pd.Series(res.index, index=res.index).map(s_par).fillna(0).astype(int)
    gp = res.groupby("Equipement_Parent")["n_corr_90j"].agg(["sum", "count"])
    s_f = res["Equipement_Parent"].map(gp["sum"]) - res["n_corr_90j"]
    res["freres_corr_90j"] = s_f.where(res["Equipement_Parent"].notna(), 0).fillna(0)
    res["poste"] = _poste(res.index)
    gpo = res.groupby("poste")["n_corr_90j"].agg(["sum", "count"])
    n_p = res["poste"].map(gpo["count"])
    res["poste_n_equip"] = n_p.fillna(1).astype(int)
    res["poste_taux_90j"] = ((res["poste"].map(gpo["sum"]) - res["n_corr_90j"]) / (n_p - 1).where(n_p > 1)).where(
        res["poste"].notna())

    # voisinage multi-horizons : somme chez les frères (même parent), moyenne chez les équipements du même poste /
    # de la même fonction, soi-même exclu
    for w in (30, 365):
        sp = res["Equipement_Parent"].map(res.groupby("Equipement_Parent")[f"n_corr_{w}j"].sum())
        res[f"freres_corr_{w}j"] = (sp - res[f"n_corr_{w}j"]).where(res["Equipement_Parent"].notna(), 0).fillna(0)
        res[f"poste_taux_{w}j"] = _moyenne_voisins(res, "poste", f"n_corr_{w}j")
    for w in (30, 90):
        res[f"fonction_taux_{w}j"] = _moyenne_voisins(res, "fonction", f"n_corr_{w}j")
    res["_ff"] = res["fonction"].astype(str) + "|" + res["familleEquipement"].astype(str)
    res["fonction_famille_taux_90j"] = _moyenne_voisins(res, "_ff", "n_corr_90j")

    res = res.drop(columns=["Equipement_Parent", "poste", "_nm", "_ff"]).reset_index()
    res.insert(1, "date_coupure", d)
    return res


def _moyenne_voisins(res, cle, col):
    """Moyenne de `col` chez les AUTRES équipements du même groupe `cle` (soi-même exclu ; NaN si seul)."""
    g = res.groupby(cle)[col].agg(["sum", "count"])
    n = res[cle].map(g["count"])
    return ((res[cle].map(g["sum"]) - res[col]) / (n - 1).where(n > 1)).where(res[cle].notna())


def dates_coupure(debut, fin):
    """Derniers jours de chaque mois entre debut et fin, sans le trou d'extraction."""
    dates = pd.date_range(debut, fin, freq="ME")
    return dates[(dates < TROU_DEBUT) | (dates > TROU_FIN)]


def etiquette_30j(snap, ot, horizon=30, fin_obs_train="2025-05-31", fin_obs_test="2025-12-31"):
    """Ajoute `y` : panne (CORR réalisé) dans les `horizon` jours qui suivent la date de coupure, et `y_connu` :
    False quand le suivi n'est pas complet (fin d'observation, ou trou d'extraction juin-juillet 2025).
    Règles identiques à build.ajouter_cible + etiquette_horizon (testé dans tests/unit/test_features.py)."""
    pannes = ot.loc[ot["typeIntervention"] == TYPE_PANNE, [EQ, R]]
    sortie = []
    for d, g in snap.groupby("date_coupure"):
        fin_obs = pd.Timestamp(fin_obs_train if d < TROU_DEBUT else fin_obs_test)
        fin = d + pd.Timedelta(days=horizon)
        p = pannes[(pannes[R] > d) & (pannes[R] <= fin)]
        g = g.copy()
        g["y"] = g[EQ].isin(p[EQ].unique()).astype(int)
        g["y_connu"] = bool(fin <= fin_obs and not (d < TROU_DEBUT and fin >= TROU_DEBUT))
        sortie.append(g)
    return pd.concat(sortie, ignore_index=True)


def construire_snapshots(ot, debut="2019-01-01", fin="2025-11-30", log=True):
    """Variables v2 + étiquette à 30 jours à chaque date de coupure entre debut et fin."""
    ot = preparer_ot(ot)
    morceaux = []
    for d in dates_coupure(debut, fin):
        morceaux.append(variables_a_date(ot, d))
        if log:
            logger.info(f"  coupure {d:%Y-%m-%d} : {len(morceaux[-1]):,} équipements")
    snap = pd.concat(morceaux, ignore_index=True)
    snap = etiquette_30j(snap, ot)
    snap["hors_perimetre"] = est_exclu(snap["familleEquipement"])
    return snap
