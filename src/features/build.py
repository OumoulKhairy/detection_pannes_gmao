"""Feature engineering au jour près, cible de survie, découpage temporel, mesures de lien entre variables,
règle de redondance (0,85), contrôles anti-fuite et fenêtres glissantes.

Principe
  - On se place à une "date de coupure" d (le dernier jour de chaque mois).
  - Pour chaque équipement déjà connu à d, les variables résument son passé, en n'utilisant que les OT
    RÉALISÉS au plus tard le jour d ET DÉJÀ SAISIS dans la GMAO le jour d (aucune information du futur).
  - La cible est le délai (en jours) entre d et la prochaine panne réalisée :
      evenement = 1 : une panne est observée, duree = nombre de jours jusqu'à elle ;
      evenement = 0 : aucune panne observée avant la fin du suivi (censure), duree = durée du suivi.
    Le suivi s'arrête au plus tard après H_MAX jours, à la fin d'observation de l'ensemble, ou au début
    du trou d'extraction (juin-juillet 2025).
"""
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency

from settings.params import (TYPE_PANNE, TYPE_PREVENTIF, FENETRES, JOURS_JAMAIS, RYTHME_INCONNU,
                             COLONNES_DESCRIPTION, H_MAX, DEBUT, TROU_DEBUT, TROU_FIN, COUPURES_TRAIN, FIN_OBS_TRAIN,
                             COUPURES_VAL, FIN_OBS_VAL, COUPURES_TEST, FIN_OBS_TEST, COUPURES_DATASET, FIN, DUREE,
                             EVENEMENT, FENETRES_GLISSANTES)
from src.data.preprocess import est_exclu
from src.utils.logger import logger

EQ = "codeEquipement"
R = "date_realisation"


# ----------------------------------------------------------------------------
# 1. Variables à une date de coupure
# ----------------------------------------------------------------------------
def ot_visibles(ot, d):
    """OT réalisés au plus tard le jour d ET déjà saisis le jour d : tout ce que la GMAO savait le jour d."""
    return ot[(ot[R] <= d) & (ot["date_connue"] <= d)]


def variables_a_date(ot, d):
    """Une ligne par équipement connu le jour d (au moins un OT visible), avec ses variables calculées
    uniquement sur les OT visibles le jour d. "Jamais" veut dire "pas depuis le 01/01/2019"."""
    d = pd.Timestamp(d)
    v = ot_visibles(ot, d).sort_values([EQ, "date_connue", R])      # ordre des dates : "dernière valeur connue"
    corr = v[v["typeIntervention"] == TYPE_PANNE]
    prev = v[v["typeIntervention"] == TYPE_PREVENTIF]
    jours = lambda n: pd.Timedelta(days=n)
    age_corr = (d - corr[R]).dt.days                                  # âge de chaque panne visible (jours)

    res = pd.DataFrame(index=pd.Index(v[EQ].unique(), name=EQ))
    res["anciennete_jours"] = (d - v.groupby(EQ)["date_connue"].min()).dt.days

    # Historique des pannes : correctifs sur 7, 30, 90, 365 jours, et depuis 2019
    for w in FENETRES:
        res[f"n_corr_{w}j"] = corr[corr[R] > d - jours(w)].groupby(EQ).size()
    res["n_corr_total"] = corr.groupby(EQ).size()

    # Décroissance : somme des exp(-âge / w) ; une panne d'hier vaut ~1, une panne de w jours vaut 0,37
    for w in (90, 180, 365):
        res[f"decay_{w}"] = np.exp(-age_corr / w).groupby(corr[EQ]).sum()

    # Maintenance préventive
    res["n_prev_365j"] = prev[prev[R] > d - jours(365)].groupby(EQ).size()
    res["n_prev_total"] = prev.groupby(EQ).size()

    # Récence : jours depuis la dernière panne, le dernier préventif, la dernière intervention (tout type)
    res["jours_depuis_corr"] = (d - corr.groupby(EQ)[R].max()).dt.days
    res["jours_depuis_prev"] = (d - prev.groupby(EQ)[R].max()).dt.days
    res["jours_depuis_dernier_ot"] = (d - v.groupby(EQ)[R].max()).dt.days

    # Rythme des pannes : écart moyen (en jours) entre deux pannes connues
    gc = corr.groupby(EQ)[R]
    n = gc.count()
    res["ecart_moyen_corr"] = ((gc.max() - gc.min()).dt.days / (n - 1)).where(n >= 2)

    # Gravité : coût total des pannes sur 365 jours, en log(1 + coût)
    cout = corr[corr[R] > d - jours(365)].groupby(EQ)["coutMaintenance"].sum().clip(lower=0)
    res["log_cout_365j"] = np.log1p(cout)

    # Descriptions de l'équipement : dernière valeur connue le jour d (dans l'ordre des dates)
    for col in COLONNES_DESCRIPTION + ["Equipement_Parent"]:
        res[col] = v.dropna(subset=[col]).groupby(EQ)[col].last()

    comptes = [f"n_corr_{w}j" for w in FENETRES] + ["n_corr_total", "n_prev_365j", "n_prev_total"]
    res[comptes] = res[comptes].fillna(0).astype(int)
    res[["decay_90", "decay_180", "decay_365"]] = res[["decay_90", "decay_180", "decay_365"]].fillna(0.0)
    res["a_deja_eu_panne"] = (res["n_corr_total"] > 0).astype(int)

    # Régularité : jours depuis la dernière panne / écart moyen habituel (> 1 = "en retard" sur son rythme)
    res["retard_relatif"] = (res["jours_depuis_corr"] / res["ecart_moyen_corr"].clip(lower=1)).clip(upper=50)
    res["retard_relatif"] = res["retard_relatif"].where(res["n_corr_total"] >= 2, RYTHME_INCONNU)

    # Voisinage : pannes du parent (90 j) et des équipements frères, même parent, sans l'équipement (30 j)
    parent = res["Equipement_Parent"]
    res["parent_corr_90j"] = parent.map(res["n_corr_90j"]).fillna(0).astype(int)
    pannes_enfants = res.groupby("Equipement_Parent")["n_corr_30j"].sum()
    res["freres_corr_30j"] = (parent.map(pannes_enfants).fillna(0) - res["n_corr_30j"].where(parent.notna(), 0)).astype(int)

    # Taux par catégorie : part des AUTRES équipements de même famille et même fonction ayant eu une panne
    # sur 90 jours (l'équipement lui-même est exclu) ; taux global si l'équipement est seul dans son groupe
    cle = res["familleEquipement"].astype(object).fillna("INCONNU") + " | " + res["fonction"].astype(object).fillna("INCONNU")
    a_panne = (res["n_corr_90j"] > 0).astype(int)
    tot, nb = a_panne.groupby(cle).transform("sum"), a_panne.groupby(cle).transform("size")
    res["taux_famille_fonction_90j"] = ((tot - a_panne) / (nb - 1)).where(nb > 1, a_panne.mean())

    # Valeurs quand l'intervention n'a jamais eu lieu (depuis le 01/01/2019)
    jamais = ["jours_depuis_corr", "jours_depuis_prev", "ecart_moyen_corr"]
    res[jamais] = res[jamais].fillna(JOURS_JAMAIS)
    res["log_cout_365j"] = res["log_cout_365j"].fillna(0)
    res["mois"] = d.month
    res["jours_historique"] = min((d - DEBUT).days + 1, 365)          # passé visible (plafonné à 365 jours)

    res = res.drop(columns="Equipement_Parent").reset_index()
    res.insert(1, "date_coupure", d)
    return res


def dates_coupure(debut, fin):
    """Derniers jours de chaque mois entre debut et fin, sans le trou d'extraction."""
    dates = pd.date_range(debut, fin, freq="ME")
    return dates[(dates < TROU_DEBUT) | (dates > TROU_FIN)]


def build_snapshots(ot, debut, fin):
    """Variables à chaque date de coupure entre debut et fin (une ligne par équipement et par date)."""
    snap = pd.concat([variables_a_date(ot, d) for d in dates_coupure(debut, fin)], ignore_index=True)
    for col in COLONNES_DESCRIPTION:          # texte ; les catégories du modèle sont apprises sur l'entraînement
        snap[col] = snap[col].astype("string")    # (Preparation), pas fixées ici
    snap["hors_perimetre"] = est_exclu(snap["familleEquipement"])
    return snap


# ----------------------------------------------------------------------------
# 2. Cible de survie
# ----------------------------------------------------------------------------
def ajouter_cible(snap, ot, fin_obs, h_max=H_MAX):
    """Ajoute duree (jours jusqu'à la prochaine panne ou fin du suivi) et evenement (1 = panne observée).
    Le suivi d'une date d s'arrête au plus tôt de : d + h_max, fin_obs, veille du trou d'extraction."""
    fin_obs = pd.Timestamp(fin_obs)
    pannes = ot.loc[ot["typeIntervention"] == TYPE_PANNE, [EQ, R]]
    morceaux = []
    for d, g in snap.groupby("date_coupure"):
        limite = min(d + pd.Timedelta(days=h_max), fin_obs)
        if d < TROU_DEBUT:
            limite = min(limite, TROU_DEBUT - pd.Timedelta(days=1))
        if limite <= d:                      # aucun jour de suivi possible (ex. veille du trou d'extraction)
            continue
        p = pannes[(pannes[R] > d) & (pannes[R] <= limite)]
        premiere = p.groupby(EQ)[R].min().to_dict()                     # première panne de chaque équipement
        prochaine = pd.to_datetime(g[EQ].astype(object).map(premiere))
        g = g.copy()
        g[EVENEMENT] = prochaine.notna().astype(int)
        g[DUREE] = np.where(prochaine.notna(), (prochaine - d).dt.days, (limite - d).days).astype(int)
        morceaux.append(g)
    out = pd.concat(morceaux, ignore_index=True)
    return out[out[DUREE] > 0].reset_index(drop=True)


def etiquette_horizon(df, h):
    """Panne dans les h jours ? 1 = oui ; 0 = non (suivi d'au moins h jours sans panne) ;
    NaN = on ne sait pas (suivi arrêté avant h jours sans panne)."""
    oui = (df[EVENEMENT] == 1) & (df[DUREE] <= h)
    non = ~oui & (df[DUREE] >= h)
    return pd.Series(np.where(oui, 1.0, np.where(non, 0.0, np.nan)), index=df.index)


# ----------------------------------------------------------------------------
# 3. Découpage temporel
# ----------------------------------------------------------------------------
def construire_dataset(ot):
    """Le DataFrame du feature engineering : une ligne = un équipement à une fin de mois, de janvier 2019
    à décembre 2025, avec ses variables et sa cible suivie jusqu'à la fin des données (FIN, sans traverser
    le trou de juin-juillet 2025). Le splitting raccourcit ensuite le suivi de chaque ensemble (recensurer)."""
    debut, fin = COUPURES_DATASET
    out = ajouter_cible(build_snapshots(ot, debut, fin), ot, FIN)
    logger.info(f"dataset : {len(out):,} lignes, {out[EQ].nunique():,} équipements, "
                f"{out['date_coupure'].nunique()} dates de coupure")
    return out


ENSEMBLES = {"train": (COUPURES_TRAIN, FIN_OBS_TRAIN), "val": (COUPURES_VAL, FIN_OBS_VAL),
             "test": (COUPURES_TEST, FIN_OBS_TEST)}


def decouper(dataset):
    """Splitting : coupe le dataset en entraînement, validation et test selon les dates de coupure
    (70 / 15 / 15 % des lignes, dans l'ordre du temps), puis raccourcit le suivi de chaque ensemble à sa
    fin d'observation : la cible d'une ligne ne regarde jamais la période de l'ensemble suivant."""
    out = {}
    for nom, ((debut, fin), fin_obs) in ENSEMBLES.items():
        part = dataset[dataset["date_coupure"].between(pd.Timestamp(debut), pd.Timestamp(fin))]
        out[nom] = recensurer(part, fin_obs)
        logger.info(f"{nom} : {len(out[nom]):,} lignes, {out[nom]['date_coupure'].nunique()} dates de coupure")
    return out


def ensemble_train_val(dataset):
    """Entraînement + validation réunis (modèle final) : suivi raccourci à la fin d'observation de la
    validation. Le test commence après : aucune fuite vers le test."""
    part = dataset[dataset["date_coupure"] <= pd.Timestamp(COUPURES_VAL[1])]
    return recensurer(part, FIN_OBS_VAL)


def proportions_ensembles(ensembles, ot):
    """Contrôle du splitting, sans rien modifier : pour chaque ensemble, lignes, équipements, OT de sa
    période (correctifs / non correctifs) et risque de panne à 30 jours (équipements du réseau)."""
    bornes = {"train": (None, FIN_OBS_TRAIN), "val": (FIN_OBS_TRAIN, FIN_OBS_VAL), "test": (FIN_OBS_VAL, FIN_OBS_TEST)}
    ot_reseau = ot[~est_exclu(ot["familleEquipement"])]
    total = sum(int((~d["hors_perimetre"]).sum()) for d in ensembles.values())
    lignes = []
    for nom, d in ensembles.items():
        reel = d[~d["hors_perimetre"]]
        a, b = bornes[nom]
        periode = ot_reseau[(ot_reseau[R] <= pd.Timestamp(b)) & ((ot_reseau[R] > pd.Timestamp(a)) if a else True)]
        corr = int((periode["typeIntervention"] == TYPE_PANNE).sum())
        p30 = etiquette_horizon(reel, 30)
        lignes.append({"ensemble": nom, "dates": d["date_coupure"].nunique(),
                       "de": d["date_coupure"].min().date(), "à": d["date_coupure"].max().date(),
                       "lignes (réseau)": len(reel), "% des lignes": round(100 * len(reel) / total, 1),
                       "équipements": reel[EQ].nunique(), "OT de la période": len(periode),
                       "correctifs": corr, "non correctifs": len(periode) - corr,
                       "% correctifs": round(100 * corr / max(len(periode), 1), 1),
                       "lignes avec panne ≤ 30 j": int(p30.sum()),
                       "risque de panne à 30 j (%)": round(100 * proba_panne(kaplan_meier(reel[DUREE], reel[EVENEMENT]), 30), 2)})
    return pd.DataFrame(lignes).set_index("ensemble")


def recensurer(df, fin_obs):
    """Raccourcit le suivi à une fin d'observation plus précoce, sans relire les OT.
    La première panne après d est connue jusqu'à l'ancienne limite ; si elle tombe après fin_obs,
    la ligne devient censurée à fin_obs. Les lignes dont la date de coupure est >= fin_obs sont retirées."""
    fin_obs = pd.Timestamp(fin_obs)
    df = df[df["date_coupure"] < fin_obs].copy()
    reste = (fin_obs - df["date_coupure"]).dt.days                # jours disponibles avant fin_obs
    garde = (df[EVENEMENT] == 1) & (df[DUREE] <= reste)
    df[EVENEMENT] = garde.astype(int)
    df[DUREE] = np.where(garde, df[DUREE], np.minimum(df[DUREE], reste)).astype(int)
    return df.reset_index(drop=True)


# ----------------------------------------------------------------------------
# 4. Courbe de survie de Kaplan-Meier
# ----------------------------------------------------------------------------
def kaplan_meier(duree, evenement):
    """Probabilité d'être encore sans panne après t jours, en tenant compte de la censure.
    À chaque jour t : survie(t) = survie(t-1) x (1 - pannes ce jour / équipements encore suivis)."""
    duree, evenement = np.asarray(duree), np.asarray(evenement)
    jours, idx = np.unique(duree, return_inverse=True)
    pannes = np.bincount(idx, weights=evenement)
    a_risque = np.bincount(idx)[::-1].cumsum()[::-1]
    survie = np.cumprod(1 - pannes / a_risque)
    return pd.DataFrame({"jour": jours, "survie": survie, "a_risque": a_risque, "pannes": pannes.astype(int)})


def proba_panne(km, h):
    """Probabilité de panne dans les h jours = 1 - survie(h)."""
    s = km.loc[km["jour"] <= h, "survie"]
    return 1 - (s.iloc[-1] if len(s) else 1.0)


def delai_median(km):
    """Jour où la moitié des équipements a eu une panne (NaN si jamais atteint dans le suivi)."""
    j = km.loc[km["survie"] <= 0.5, "jour"]
    return j.iloc[0] if len(j) else np.nan


# ----------------------------------------------------------------------------
# 5. Lien entre variables et règle de redondance
# ----------------------------------------------------------------------------
def cramers_v(x, y):
    """V de Cramér : force du lien entre deux variables catégorielles, de 0 (aucun) à 1 (total)."""
    t = pd.crosstab(x, y)
    chi2 = chi2_contingency(t, correction=False)[0]
    return np.sqrt(chi2 / (t.values.sum() * (min(t.shape) - 1)))


def correlation_cible(df, variables, cible):
    """Corrélation de Spearman de chaque variable avec la cible, triée par valeur absolue."""
    rangs = df[variables + [cible]].rank()
    c = rangs.corr()[cible].drop(cible)
    return c.reindex(c.abs().sort_values(ascending=False).index)


def c_index_univarie(df, variables, duree=DUREE, evenement=EVENEMENT):
    """Pertinence de chaque variable SEULE pour la survie : C-index de Harrell en utilisant la variable
    comme score de risque. Si la variable va "à l'envers" (plus grande = panne plus tardive), on retourne
    le sens : C = max(c, 1 - c). 0,5 = aucune information. Variables catégorielles : le score est le taux
    de panne observé de leur modalité. Renvoie un tableau trié (C-index, sens)."""
    from lifelines.utils import concordance_index
    lignes = []
    for v in variables:
        x = df[v]
        if not pd.api.types.is_numeric_dtype(x):
            x = x.astype(object).fillna("INCONNU")
            x = x.map(df.groupby(x)[evenement].mean())
        c = concordance_index(df[duree], -x.to_numpy(float), df[evenement])   # risque élevé = panne tôt
        lignes.append({"variable": v, "c_index_univarie": max(c, 1 - c),
                       "sens": "plus grand = panne plus tôt" if c >= 0.5 else "plus grand = panne plus tard"})
    return pd.DataFrame(lignes).set_index("variable").sort_values("c_index_univarie", ascending=False)


def paires_redondantes(matrice, seuil):
    """Paires de variables dont l'association (en valeur absolue) dépasse le seuil."""
    m = matrice.abs()
    haut = m.where(np.triu(np.ones(m.shape, dtype=bool), 1)).stack()
    p = haut[haut > seuil].sort_values(ascending=False).reset_index()
    p.columns = ["variable_1", "variable_2", "association"]
    p["association"] = [matrice.loc[a, b] for a, b in zip(p["variable_1"], p["variable_2"])]
    return p


def regle_redondance(matrice, pertinence, seuil, variables=None, imposees=()):
    """Règle des 0,85 (pour Cox). On parcourt les variables de la plus pertinente à la moins pertinente
    (meilleur C-index univarié d'abord ; les variables imposées passent en premier) et on garde une variable
    seulement si son association (en valeur absolue) avec CHAQUE variable déjà gardée est au plus égale au
    seuil. Ainsi, chaque variable retirée est redondante avec une variable gardée plus pertinente.
    variables : si donné, la règle ne s'applique qu'à ces variables (appliquée APRÈS l'ablation).
    Renvoie (tableau des variables retirées et de la variable gardée qui les rend redondantes, liste retirée)."""
    cand = [v for v in matrice.columns if variables is None or v in variables]
    ordre = sorted(cand, key=lambda v: (v not in imposees, -pertinence[v]))
    gardees, lignes = [], []
    for v in ordre:
        assoc = matrice.loc[v, gardees].abs() if gardees else pd.Series(dtype=float)
        trop = assoc[assoc > seuil]
        if v in imposees or trop.empty:
            gardees.append(v)
            continue
        cause = trop.idxmax()
        lignes.append({"retirée": v, "C-index univarié": pertinence[v], "redondante avec (gardée)": cause,
                       "C-index univarié de la gardée": pertinence[cause], "association": matrice.loc[v, cause]})
    cols = ["retirée", "C-index univarié", "redondante avec (gardée)", "C-index univarié de la gardée", "association"]
    return pd.DataFrame(lignes, columns=cols), [l["retirée"] for l in lignes]


# ----------------------------------------------------------------------------
# 6. Contrôles anti-fuite
# ----------------------------------------------------------------------------
def recalcul_a_la_main(ot, variables, d, codes):
    """Recalcule, avec des boucles simples et uniquement les OT réalisés ET saisis au plus tard le jour d,
    quelques variables pour quelques équipements, et les compare à variables_a_date.
    Renvoie un tableau : une ligne par équipement, une colonne par variable (True = identique)."""
    d = pd.Timestamp(d)
    lignes = []
    for code in codes:
        o = ot[(ot[EQ] == code) & (ot[R] <= d) & (ot["date_connue"] <= d)]
        c = o[o["typeIntervention"] == TYPE_PANNE]
        age = [(d - x).days for x in c[R]]
        attendu = {
            "n_corr_30j": sum(a < 30 for a in age),
            "n_corr_365j": sum(a < 365 for a in age),
            "decay_90": sum(np.exp(-a / 90) for a in age),
            "decay_365": sum(np.exp(-a / 365) for a in age),
            "jours_depuis_corr": min(age) if age else JOURS_JAMAIS,
            "jours_depuis_dernier_ot": min((d - x).days for x in o[R]),
            "a_deja_eu_panne": int(len(age) > 0),
            "retard_relatif": (min(min(age) / max((max(age) - min(age)) / (len(age) - 1), 1), 50)
                               if len(age) >= 2 else RYTHME_INCONNU),
        }
        ligne = variables[variables[EQ] == code].iloc[0]
        lignes.append({EQ: code, **{k: bool(np.isclose(ligne[k], val)) for k, val in attendu.items()}})
    return pd.DataFrame(lignes).set_index(EQ)


def test_invariance_futur(ot, d, graine=0):
    """Les variables du jour d ne doivent pas changer quand on modifie ce qui n'est pas encore visible :
      1. on supprime tous les OT non visibles le jour d (réalisés après d, ou saisis après d) ;
      2. on ajoute 500 fausses pannes futures (réalisées après d) sur des équipements existants ;
      3. on change la famille, la fonction et le parent de tous les OT futurs.
    Renvoie un dictionnaire : nom du test -> identique (True / False), et le nombre d'OT concernés."""
    d = pd.Timestamp(d)
    ref = variables_a_date(ot, d).set_index(EQ).sort_index()
    visibles = ot_visibles(ot, d)
    futurs = ot.drop(visibles.index)
    rng = np.random.default_rng(graine)
    faux = ot.sample(500, random_state=graine).copy()
    faux["typeIntervention"] = TYPE_PANNE
    faux[R] = d + pd.to_timedelta(rng.integers(1, 200, len(faux)), unit="D")
    faux["date_connue"] = faux[R]                    # règle de prepare : connu = le plus tardif (réalisé, saisi)
    modifie = ot.copy()
    masque = modifie.index.isin(futurs.index)
    for col in ["familleEquipement", "fonction", "Equipement_Parent"]:
        modifie[col] = modifie[col].astype(object)
        modifie.loc[masque, col] = "MODIFIE"
    essais = {"OT non visibles supprimés": visibles,
              "fausses pannes futures ajoutées": pd.concat([ot, faux], ignore_index=True),
              "descriptions des OT futurs modifiées": modifie}
    out = {}
    for nom, o in essais.items():
        autre = variables_a_date(o, d).set_index(EQ).sort_index()
        try:
            pd.testing.assert_frame_equal(ref, autre, check_dtype=False)
            out[nom] = True
        except AssertionError:
            out[nom] = False
    out["OT non visibles le jour d"] = len(futurs)
    return out


def controle_cible(dataset, ot, n=200, graine=0):
    """Recalcule la cible à la main pour n lignes tirées au hasard : première panne strictement après la
    date de coupure, dans la limite du suivi. Renvoie le nombre de lignes vérifiées et d'erreurs."""
    corr = ot[ot["typeIntervention"] == TYPE_PANNE]
    erreurs = 0
    ech = dataset.sample(n, random_state=graine)
    for _, r in ech.iterrows():
        d = r["date_coupure"]
        limite = min(d + pd.Timedelta(days=H_MAX), FIN)
        if d < TROU_DEBUT:
            limite = min(limite, TROU_DEBUT - pd.Timedelta(days=1))
        p = corr.loc[(corr[EQ] == r[EQ]) & (corr[R] > d) & (corr[R] <= limite), R]
        ev, du = (1, (p.min() - d).days) if len(p) else (0, (limite - d).days)
        erreurs += (ev != r[EVENEMENT]) or (du != r[DUREE])
    return {"lignes vérifiées": n, "erreurs": int(erreurs)}


# ----------------------------------------------------------------------------
# 7. Validation glissante
# ----------------------------------------------------------------------------
def fenetres_glissantes(train, fenetres=FENETRES_GLISSANTES):
    """Découpe l'entraînement en fenêtres (apprentissage, évaluation), dans l'ordre du temps.
    Apprentissage : coupures avant le début de la fenêtre, suivi arrêté au début de la fenêtre.
    Évaluation : coupures de la fenêtre, suivies jusqu'à sa fin d'observation."""
    out = []
    for debut, fin, fin_obs in fenetres:
        debut, fin = pd.Timestamp(debut), pd.Timestamp(fin)
        app = recensurer(train[train["date_coupure"] < debut], debut)
        eva = recensurer(train[train["date_coupure"].between(debut, fin)], fin_obs)
        out.append({"nom": f"{debut:%m/%Y} → {fin:%m/%Y}", "app": app, "eva": eva})
    return out
