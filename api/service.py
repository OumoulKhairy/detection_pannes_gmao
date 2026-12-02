"""Le service de l'API : charge le prédicteur et les OT UNE fois au démarrage, calcule les variables de tous
les équipements à la date de référence (dernier jour des données) et leur courbe de survie sur 365 jours.
Les requêtes lisent ensuite ces résultats en mémoire : elles sont rapides.

Tout le calcul vient de src/ (le même code que les notebooks) : rien n'est recodé ici."""
import numpy as np
import pandas as pd

from settings.params import FICHIER_OT, FICHIER_PREDICTEUR, FIN, HORIZONS_API, TOP_FRAC, TYPE_PANNE, TYPE_PREVENTIF
from src.data.make_dataset import charger_ensemble, load_data
from src.features.build import etiquette_horizon
from src.data.preprocess import prepare
from src.forecasting.series import attendus_par_mois_calendaire
from src.models.predicteur import PredicteurPannes

REGROUPEMENTS = {"zone": "zone", "famille": "familleEquipement", "fonction": "fonction"}


class EquipementInconnu(KeyError):
    pass


class ServicePannes:

    def __init__(self, fichier_predicteur=FICHIER_PREDICTEUR, fichier_ot=FICHIER_OT, date_reference=FIN, ot=None):
        self.predicteur = PredicteurPannes.charger(fichier_predicteur)
        self.ot = ot if ot is not None else prepare(load_data(fichier_ot))
        self.date = pd.Timestamp(date_reference).normalize()
        v = self.predicteur._variables(self.ot, self.date)                 # équipements du réseau à la date
        self.variables = v.reset_index(drop=True)
        self.index = pd.Series(self.variables.index, index=self.variables["codeEquipement"])
        h = np.arange(1, self.predicteur.h_max + 1)
        self.S = self.predicteur.modele.survie(self.predicteur._X(self.variables), h)   # n x 365
        atteint = self.S <= 0.5
        self.delai = np.where(atteint.any(axis=1), atteint.argmax(axis=1) + 1, -1)     # -1 : > 365 jours
        self.S0 = np.column_stack([np.ones(len(self.S)), self.S])                       # S0[:, k] = S(k), S(0) = 1
        self.familles = self.variables["familleEquipement"].astype(object).fillna("INCONNU").to_numpy()
        self.zones = self.variables["zone"].astype(object).fillna("INCONNU").to_numpy()
        self._validation = None

    # ------------------------------------------------------------------ outils
    def _horizon(self, h):
        return self.predicteur._horizon(h)            # ValueError si h n'est pas un entier de 1 à 365

    def risque(self, h):
        return 1 - self.S[:, self._horizon(h) - 1]

    def _jours(self, jour):
        """Date -> nombre de jours après la date de référence (1 à 365)."""
        k = (pd.Timestamp(jour).normalize() - self.date).days
        if not 1 <= k <= self.predicteur.h_max:
            fin = self.date + pd.Timedelta(days=int(self.predicteur.h_max))
            raise ValueError(f"date {pd.Timestamp(jour).date()} hors prévision : entre le "
                             f"{(self.date + pd.Timedelta(days=1)).date()} et le {fin.date()}")
        return k

    def periode(self, debut=None, fin=None, horizon=30):
        """Bornes (a, b) en jours de la période [debut, fin] ; par défaut les horizon jours qui suivent."""
        a = 1 if debut is None else self._jours(debut)
        b = (a + self._horizon(horizon) - 1 if debut is None else self.predicteur.h_max) if fin is None else self._jours(fin)
        b = min(b, self.predicteur.h_max)
        if b < a:
            raise ValueError("la date de fin doit être après la date de début")
        return a, b

    def risque_periode(self, a, b):
        """Probabilité que la (prochaine) panne tombe entre le jour a et le jour b : S(a - 1) - S(b)."""
        return self.S0[:, a - 1] - self.S0[:, b]

    def date_attendue(self, i):
        d = int(self.delai[i])
        return (self.date + pd.Timedelta(days=d)).date() if d > 0 else None

    def _filtre(self, famille=None, zone=None):
        m = np.ones(len(self.variables), dtype=bool)
        if famille:
            m &= self.familles == famille
        if zone:
            m &= self.zones == zone
        return m

    def _ligne(self, code):
        if code not in self.index.index:
            raise EquipementInconnu(code)
        return int(self.index[code])

    @staticmethod
    def _texte(x):
        return None if pd.isna(x) else str(x)

    # ------------------------------------------------------------------ services
    def sante(self):
        return {"statut": "ok", "modele": self.predicteur.nom_modele, "version": self.predicteur.version,
                "date_reference": self.date.date(), "equipements": len(self.variables),
                "fin_prevision": (self.date + pd.Timedelta(days=int(self.predicteur.h_max))).date()}

    def filtres(self):
        """Familles et zones connues (pour les listes déroulantes), de la plus fréquente à la moins fréquente."""
        return {"familles": pd.Series(self.familles).value_counts().index.tolist(),
                "zones": pd.Series(self.zones).value_counts().index.tolist()}

    def predire(self, code, horizon=30, expliquer=True):
        i, h = self._ligne(code), self._horizon(horizon)
        r = float(1 - self.S[i, h - 1])
        d = int(self.delai[i])
        ligne = self.variables.iloc[[i]]
        return {
            "code_equipement": code, "famille": self._texte(ligne["familleEquipement"].iloc[0]),
            "zone": self._texte(ligne["zone"].iloc[0]), "date_reference": self.date.date(), "horizon_jours": h,
            "risque": round(r, 4), "a_risque": bool(r >= self.predicteur.seuils[h]),
            "seuil_a_risque": round(float(self.predicteur.seuils[h]), 4),
            "risques": {f"{k}j": round(float(1 - self.S[i, k - 1]), 4) for k in sorted(set(HORIZONS_API) | {h})},
            "delai_median_jours": d if d > 0 else None,
            "delai_median_texte": f"{d} jours" if d > 0 else f"supérieur à {self.predicteur.h_max} jours",
            "date_panne_attendue": (self.date + pd.Timedelta(days=d)).date() if d > 0 else None,
            "explication": self.predicteur.expliquer(ligne).iloc[0] if expliquer else None,
            "courbe": [{"date": (self.date + pd.Timedelta(days=k)).date(), "risque": round(float(1 - self.S[i, k - 1]), 4)}
                       for k in range(1, self.predicteur.h_max + 1)] if expliquer else None,
            "historique": self.historique(code) if expliquer else None,
        }

    def historique(self, code, n=200):
        """Les interventions passées de l'équipement (pannes et préventifs), connues à la date de référence."""
        h = self.ot[(self.ot["codeEquipement"] == code) & (self.ot["date_connue"] <= self.date)]
        h = h[h["typeIntervention"].isin([TYPE_PANNE, TYPE_PREVENTIF])].sort_values("date_realisation").tail(n)
        return [{"date": r.date_realisation.date(), "type": "panne" if r.typeIntervention == TYPE_PANNE else "préventif"}
                for r in h.itertuples()]

    def predire_lot(self, codes, horizon=30):
        connus = [c for c in dict.fromkeys(codes) if c in self.index.index]
        inconnus = [c for c in dict.fromkeys(codes) if c not in self.index.index]
        return {"predictions": [self.predire(c, horizon, expliquer=False) for c in connus], "inconnus": inconnus}

    def classement(self, horizon=30, n=50, famille=None, zone=None, par_famille=False, debut=None, fin=None,
                   seulement_a_risque=False):
        """Les n équipements les plus susceptibles de tomber en panne pendant une période : les horizon jours
        qui suivent la date de référence, ou la période [debut, fin]. Risque = probabilité que la panne tombe
        dans la période. « À risque » = parmi les 10 % les plus risqués du parc (ou de SA famille si par_famille)."""
        a, b = self.periode(debut, fin, horizon)
        t = self.variables[["codeEquipement"]].copy()
        t["famille"], t["zone"] = self.familles, self.zones
        t["risque"] = self.risque_periode(a, b)
        t["delai"] = self.delai
        if par_famille:
            seuil = t.groupby("famille")["risque"].transform(lambda x: x.quantile(1 - TOP_FRAC))
            t["a_risque"] = t["risque"] >= seuil
        elif a == 1:
            t["a_risque"] = t["risque"] >= self.predicteur.seuils[b]
        else:
            t["a_risque"] = t["risque"] >= t["risque"].quantile(1 - TOP_FRAC)
        t = t[self._filtre(famille, zone)]
        if seulement_a_risque:
            t = t[t["a_risque"]]
        total = int(len(t))
        t = t.sort_values("risque", ascending=False).head(n)
        lignes = [{"rang": k + 1, "code_equipement": r.codeEquipement, "famille": r.famille, "zone": r.zone,
                   "risque": round(float(r.risque), 4), "a_risque": bool(r.a_risque),
                   "delai_median_jours": int(r.delai) if r.delai > 0 else None,
                   "date_panne_attendue": (self.date + pd.Timedelta(days=int(r.delai))).date() if r.delai > 0 else None}
                  for k, r in enumerate(t.itertuples())]
        return {"date_reference": self.date.date(), "horizon_jours": b - a + 1,
                "debut": (self.date + pd.Timedelta(days=int(a))).date(), "fin": (self.date + pd.Timedelta(days=int(b))).date(),
                "seuil": "par_famille" if par_famille else "global", "total": total, "lignes": lignes}

    def calendrier(self, mois, famille=None, zone=None):
        """Équipements dont la date de panne attendue (délai médian) tombe dans le mois, jour par jour."""
        m = pd.Period(mois, freq="M")
        dates = pd.Series(self.date + pd.to_timedelta(np.where(self.delai > 0, self.delai, np.nan), unit="D"))
        garde = (dates.dt.to_period("M") == m).to_numpy() & self._filtre(famille, zone)
        idx = np.flatnonzero(garde)
        r30 = 1 - self.S[:, 29]
        jours = {}
        for i in idx:
            jours.setdefault(dates[i].date(), []).append(
                {"code_equipement": self.variables["codeEquipement"].iat[i], "famille": self.familles[i],
                 "zone": self.zones[i], "risque_30j": round(float(r30[i]), 4), "delai_median_jours": int(self.delai[i])})
        premier = (self.date + pd.Timedelta(days=1)).to_period("M")
        dernier = (self.date + pd.Timedelta(days=int(self.predicteur.h_max))).to_period("M")
        return {"mois": str(m), "date_reference": self.date.date(), "total": int(len(idx)),
                "mois_disponibles": [str(p) for p in pd.period_range(premier, dernier, freq="M")],
                "jours": [{"date": d, "equipements": sorted(e, key=lambda x: -x["risque_30j"])}
                          for d, e in sorted(jours.items())]}

    def zones_mois(self, famille=None, n_mois=12, n_zones=15):
        """Équipements attendus en panne (1re panne) par zone et par mois civil : tableau zone x mois."""
        m = self._filtre(famille)
        lignes = []
        for z in pd.Series(self.zones[m]).value_counts().index:
            sel = m & (self.zones == z)
            c = attendus_par_mois_calendaire(self.S[sel], self.date, n_mois)
            lignes.append({"zone": z, "equipements": int(sel.sum()),
                           "valeurs": [round(float(v), 1) for v in c.iloc[:, 0]], "total": round(float(c.iloc[:, 0].sum()), 1)})
        lignes.sort(key=lambda x: -x["total"])
        mois = [str(p) for p in attendus_par_mois_calendaire(self.S[:1], self.date, n_mois).index]
        return {"date_reference": self.date.date(), "mois": mois, "lignes": lignes[:n_zones]}

    def validation(self, horizon=30, taille_lot=20_000):
        """Prévision comparée au réel sur la période de test : à chaque date de coupure du test, nombre attendu
        d'équipements en panne dans les h jours (somme des probabilités) et nombre réellement tombés en panne.
        Calculé à la première demande puis gardé en mémoire."""
        if self._validation is None:
            test = charger_ensemble("test")
            p = np.concatenate([1 - self.predicteur.modele.survie(self.predicteur._X(test.iloc[k:k + taille_lot]), [horizon])[:, 0]
                                for k in range(0, len(test), taille_lot)])
            obs = etiquette_horizon(test, horizon).to_numpy()
            points = []
            for d, idx in test.groupby("date_coupure").indices.items():
                if np.mean(~np.isnan(obs[idx])) < 0.99:
                    continue                          # suivi trop court : on ne sait pas encore
                points.append({"date": pd.Timestamp(d).date(), "equipements": int(len(idx)),
                               "attendus": round(float(p[idx].sum()), 1), "observes": int(np.nansum(obs[idx]))})
            a, o = sum(x["attendus"] for x in points), sum(x["observes"] for x in points)
            self._validation = {"horizon_jours": horizon, "points": points, "total_attendus": round(a, 1),
                                "total_observes": int(o), "ecart_pct": round(100 * (a / o - 1), 1) if o else None}
        return self._validation

    def prevision(self, horizon=30, par="zone"):
        """Nombre d'équipements attendus en panne dans les h jours (somme des probabilités), par groupe."""
        if par not in REGROUPEMENTS:
            raise ValueError(f"regroupement possible : {list(REGROUPEMENTS)}")
        h = self._horizon(horizon)
        col = REGROUPEMENTS[par]
        t = pd.DataFrame({"groupe": self.variables[col].astype(object).fillna("INCONNU"), "p": self.risque(h)})
        g = t.groupby("groupe")["p"].agg(["size", "sum"]).sort_values("sum", ascending=False)
        return {"date_reference": self.date.date(), "horizon_jours": h, "regroupement": par,
                "total_attendus": round(float(g["sum"].sum()), 1),
                "lignes": [{"groupe": str(k), "equipements": int(r["size"]), "en_panne_attendus": round(float(r["sum"]), 1)}
                           for k, r in g.iterrows()]}

    def courbe(self, n_mois=12):
        """Équipements attendus en panne (première panne) dans chacun des mois qui suivent la date de référence."""
        c = attendus_par_mois_calendaire(self.S, self.date, n_mois)
        return {"date_reference": self.date.date(),
                "points": [{"mois": str(m), "equipements_attendus": round(float(r.iloc[0]), 1),
                            "cumul": round(float(r.iloc[1]), 1)} for m, r in c.iterrows()]}
