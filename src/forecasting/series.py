"""Forecasting (04) : combien de pannes attendre, et quand.

Deux approches, chacune comparée à SON observé :
  A. à partir du modèle de survie : N_h = somme des P(T_i <= h), nombre moyen d'ÉQUIPEMENTS ayant au
     moins une panne dans les h jours (le modèle de survie ne regarde que la première panne) ;
  B. série temporelle du nombre de PANNES par mois (un équipement peut tomber plusieurs fois) :
     naïf saisonnier (référence), lissage exponentiel, SARIMA.
Le trou d'extraction (juin-juillet 2025) et les mois incomplets (saisies en retard) sont des valeurs
MANQUANTES, pas des zéros : sinon la série ferait croire à une chute des pannes.
"""
import warnings

import numpy as np
import pandas as pd

from settings.params import FIN, TROU_DEBUT, TROU_FIN, TYPE_PANNE
from src.data.preprocess import est_exclu

R = "date_realisation"


# ----------------------------------------------------------------------------
# Série mensuelle et complétude
# ----------------------------------------------------------------------------
def date_extraction(ot, min_par_jour=20):
    """Date d'extraction estimée : dernier jour où au moins min_par_jour OT ont été saisis
    (quelques saisies isolées plus tardives sont ignorées)."""
    saisies = ot["dateCreation"].dt.normalize().value_counts()
    return saisies[saisies >= min_par_jour].index.max()


def completude_mois(ot, extraction, annees_ref=(2023, 2024), delai_max=365):
    """Part attendue des pannes de chaque mois déjà saisies à la date d'extraction, d'après les délais de
    saisie observés sur les années de référence : pour chaque jour du mois, P(délai <= extraction - jour),
    puis moyenne sur le mois. Les saisies de plus de delai_max jours (rattrapages d'anciens OT) sont
    mises de côté : elles touchent tous les mois de la même façon. 1 = mois complet."""
    corr = ot[ot["typeIntervention"] == TYPE_PANNE]
    ref = corr[corr[R].dt.year.isin(annees_ref)]
    delais = (ref["date_connue"] - ref[R]).dt.days.to_numpy()
    delais = np.sort(delais[delais <= delai_max])
    mois = pd.period_range(corr[R].min(), FIN, freq="M")
    out = {}
    for m in mois:
        jours = pd.date_range(m.start_time, min(m.end_time.normalize(), FIN))
        marge = (extraction - jours).days.to_numpy()
        out[m] = float(np.mean(np.searchsorted(delais, marge, side="right") / len(delais)))
    return pd.Series(out, name="complétude")


def serie_mensuelle(ot, par=None, reseau=True):
    """Nombre de pannes (OT correctifs) par mois de réalisation, de 2019 à FIN. Les mois du trou
    d'extraction valent NaN. par : colonne de regroupement (ex. 'zone') -> une colonne par groupe."""
    corr = ot[ot["typeIntervention"] == TYPE_PANNE]
    if reseau:
        corr = corr[~est_exclu(corr["familleEquipement"])]
    mois = corr[R].dt.to_period("M")
    tous = pd.period_range(mois.min(), FIN, freq="M")
    if par is None:
        s = corr.groupby(mois).size().reindex(tous, fill_value=0).astype(float)
    else:
        s = corr.groupby([mois, corr[par].astype(object).fillna("INCONNU")]).size().unstack(fill_value=0)
        s = s.reindex(tous, fill_value=0).astype(float)
    trou = (tous.start_time >= TROU_DEBUT) & (tous.start_time <= TROU_FIN)
    s[trou] = np.nan
    return s


# ----------------------------------------------------------------------------
# Modèles de série temporelle
# ----------------------------------------------------------------------------
def _remplir(s):
    """Valeurs manquantes remplacées, POUR L'AJUSTEMENT SEULEMENT (lissage exponentiel), par la moyenne
    du même mois des autres années, mise à l'échelle du niveau de l'année. Jamais utilisé pour évaluer."""
    s = s.copy()
    for t in s.index[s.isna()]:
        meme_mois = s[(s.index.month == t.month) & s.notna()]
        voisins = s[(s.index >= t - 6) & (s.index <= t + 6)].dropna()
        ratio = voisins.mean() / s.dropna().mean() if len(voisins) else 1.0
        s[t] = meme_mois.mean() * ratio if len(meme_mois) else s.dropna().mean()
    return s


def prevoir(s, h, methode, niveau=0.95):
    """Prévision des h mois qui suivent la série s (index mensuel, NaN possibles).
    methode : 'naif_saisonnier', 'lissage' (Holt-Winters additif amorti) ou 'sarima' (1,1,1)(0,1,1)12.
    Renvoie un DataFrame : prevision, borne_basse, borne_haute (intervalle à niveau %)."""
    from scipy.stats import norm
    futur = pd.period_range(s.index[-1] + 1, periods=h, freq="M")
    z = norm.ppf(0.5 + niveau / 2)
    if methode == "naif_saisonnier":
        base = _remplir(s)
        prev = np.array([base[f - 12] if (f - 12) in base.index else base.iloc[-12 + (i % 12)]
                         for i, f in enumerate(futur)])
        erreurs = (base - base.shift(12)).dropna()
        sigma = erreurs.std() * np.sqrt(1 + np.arange(h) // 12)
        return pd.DataFrame({"prevision": prev, "borne_basse": prev - z * sigma, "borne_haute": prev + z * sigma},
                            index=futur)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if methode == "lissage":
            from statsmodels.tsa.holtwinters import ExponentialSmoothing
            base = _remplir(s)
            m = ExponentialSmoothing(base.to_timestamp(), trend="add", damped_trend=True, seasonal="add",
                                     seasonal_periods=12, initialization_method="estimated").fit()
            prev = m.forecast(h).to_numpy()
            sigma = np.std(m.resid) * np.sqrt(1 + np.arange(h) * 0.15)
            return pd.DataFrame({"prevision": prev, "borne_basse": prev - z * sigma, "borne_haute": prev + z * sigma},
                                index=futur)
        if methode == "sarima":
            from statsmodels.tsa.statespace.sarimax import SARIMAX
            m = SARIMAX(s.to_timestamp(), order=(1, 1, 1), seasonal_order=(0, 1, 1, 12)).fit(disp=False)
            f = m.get_forecast(h)
            ic = f.conf_int(alpha=1 - niveau)
            return pd.DataFrame({"prevision": f.predicted_mean.to_numpy(), "borne_basse": ic.iloc[:, 0].to_numpy(),
                                 "borne_haute": ic.iloc[:, 1].to_numpy()}, index=futur)
    raise ValueError("methode : 'naif_saisonnier', 'lissage' ou 'sarima'")


def erreurs(observe, prevision, borne_basse=None, borne_haute=None):
    """MAE, RMSE, MAPE (%) et couverture de l'intervalle, sur les mois observés (NaN ignorés)."""
    ok = observe.notna()
    o, p = observe[ok].to_numpy(float), prevision[ok].to_numpy(float)
    out = {"mois évalués": int(ok.sum()), "MAE": float(np.mean(np.abs(o - p))),
           "RMSE": float(np.sqrt(np.mean((o - p) ** 2))), "MAPE (%)": float(100 * np.mean(np.abs(o - p) / o))}
    if borne_basse is not None:
        out["couverture IC 95 %"] = float(np.mean((o >= borne_basse[ok].to_numpy()) & (o <= borne_haute[ok].to_numpy())))
    return out


# ----------------------------------------------------------------------------
# Approche A : à partir du modèle de survie
# ----------------------------------------------------------------------------
def equipements_attendus_par_mois(predicteur, df, n_mois=12):
    """Pour les équipements de df (une date de coupure d), nombre attendu d'équipements dont la PREMIÈRE
    panne tombe dans chacun des n_mois mois suivant d : somme des [S(début du mois) - S(fin du mois)].
    Le mois 1 couvre les jours 1 à 30, etc. (limité à 365 jours)."""
    bornes = [min(30 * k, 365) for k in range(n_mois + 1)]
    S = predicteur.modele.survie(predicteur._X(df), [b for b in bornes[1:]])
    S = np.column_stack([np.ones(len(df)), S])
    attendus = (S[:, :-1] - S[:, 1:]).sum(axis=0)
    return pd.DataFrame({"jours": [f"{a + 1}-{b}" for a, b in zip(bornes[:-1], bornes[1:])],
                         "équipements attendus (1re panne)": attendus,
                         "cumul": attendus.cumsum()}, index=range(1, n_mois + 1)).rename_axis("mois")


# ----------------------------------------------------------------------------
# Prévision après la période de test (à partir d'une date d, par exemple la fin des données)
# ----------------------------------------------------------------------------
def courbe_survie_parc(predicteur, variables):
    """Courbes de survie de tous les équipements, pour h = 1..365 jours (tableau n x 365)."""
    return predicteur.modele.survie(predicteur._X(variables), np.arange(1, predicteur.h_max + 1))


def courbe_equipements_attendus(S, d):
    """Nombre attendu d'équipements ayant eu au moins une panne entre d et d + h, pour h = 1..365 :
    N_h = somme des P(T <= h) = somme des (1 - S(h)). Renvoie une série indexée par la date d + h."""
    attendus = (1 - S).sum(axis=0)
    dates = pd.Timestamp(d) + pd.to_timedelta(np.arange(1, S.shape[1] + 1), unit="D")
    return pd.Series(attendus, index=dates, name="équipements en panne attendus (cumul)")


def attendus_par_mois_calendaire(S, d, n_mois=12):
    """Nombre attendu d'équipements dont la PREMIÈRE panne tombe dans chaque mois civil qui suit d :
    somme des [S(fin du mois précédent) - S(fin du mois)], limité à 365 jours."""
    d = pd.Timestamp(d)
    fins = [min((d + pd.offsets.MonthEnd(k) - d).days, S.shape[1]) for k in range(1, n_mois + 1)]
    S_ = np.column_stack([np.ones(len(S))] + [S[:, f - 1] for f in fins])
    attendus = (S_[:, :-1] - S_[:, 1:]).sum(axis=0)
    mois = [(d + pd.offsets.MonthEnd(k)).to_period("M") for k in range(1, n_mois + 1)]
    return pd.DataFrame({"équipements attendus (1re panne)": attendus, "cumul": attendus.cumsum()},
                        index=pd.PeriodIndex(mois, name="mois"))


def dates_panne_attendues(S, variables, d, colonnes=("codeEquipement", "familleEquipement", "zone")):
    """Pour chaque équipement : risques à 30 et 365 jours, délai médian (premier jour où la probabilité de
    panne atteint 50 %) et date de panne attendue = d + délai médian. Si 50 % n'est pas atteint en
    365 jours, la date est vide : la panne est attendue au-delà d'un an (on ne l'invente pas)."""
    atteint = S <= 0.5
    delai = np.where(atteint.any(axis=1), atteint.argmax(axis=1) + 1, np.nan)
    out = variables[list(colonnes)].copy().reset_index(drop=True)
    out["risque_30j"] = 1 - S[:, 29]
    out["risque_365j"] = 1 - S[:, -1]
    out["delai_median_jours"] = pd.array(delai, dtype="Int64")
    out["date_panne_attendue"] = pd.Timestamp(d) + pd.to_timedelta(delai, unit="D")
    return out.sort_values("risque_30j", ascending=False).reset_index(drop=True)
