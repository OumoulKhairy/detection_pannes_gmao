"""Résumés statistiques utilisés par les notebooks d'analyse (univariée, bivariée)."""
import numpy as np
import pandas as pd


def role_colonne(col):
    """Rôle d'une colonne d'après settings/params.py : identifiant, qualitative, quantitative ou date."""
    from settings.params import (COLONNES_IDENTIFIANTS, COLONNES_QUALITATIVES,
                                 COLONNES_QUANTITATIVES, COLONNES_DATES)
    for role, liste in [("identifiant", COLONNES_IDENTIFIANTS), ("qualitative", COLONNES_QUALITATIVES),
                        ("quantitative", COLONNES_QUANTITATIVES), ("date", COLONNES_DATES)]:
        if col in liste:
            return role
    return "autre"


def resume_colonnes(df):
    """Une ligne par colonne : type, rôle, nombre de valeurs distinctes, part de valeurs manquantes, exemple."""
    lignes = []
    for col in df.columns:
        s = df[col]
        exemple = s.dropna().iloc[0] if s.notna().any() else None
        lignes.append({"colonne": col, "type": str(s.dtype), "rôle": role_colonne(col),
                       "valeurs distinctes": int(s.nunique()), "% manquant": round(100 * s.isna().mean(), 1),
                       "exemple": exemple})
    return pd.DataFrame(lignes).set_index("colonne")


def resume_qualitative(s, n=10):
    """Modalités les plus fréquentes (effectif et part) et résumé : nombre de modalités, manquants,
    part couverte par la première modalité et par les n premières."""
    effectifs = s.value_counts()
    table = pd.DataFrame({"effectif": effectifs.head(n), "%": (100 * effectifs.head(n) / len(s)).round(1)})
    resume = {"modalités": int(effectifs.size), "% manquant": round(100 * s.isna().mean(), 1),
              "% 1re modalité": round(100 * effectifs.iloc[0] / len(s), 1) if effectifs.size else 0.0,
              f"% {n} premières": round(100 * effectifs.head(n).sum() / len(s), 1)}
    return table, resume


def resume_quantitative(s):
    """Statistiques d'une variable numérique : position, dispersion, valeurs nulles, asymétrie."""
    x = s.dropna()
    return pd.Series({
        "effectif": int(x.size), "% manquant": round(100 * s.isna().mean(), 1),
        "% égal à 0": round(100 * (x == 0).mean(), 1), "moyenne": x.mean(), "écart-type": x.std(),
        "minimum": x.min(), "1er quartile": x.quantile(0.25), "médiane": x.median(),
        "3e quartile": x.quantile(0.75), "95e centile": x.quantile(0.95), "maximum": x.max(),
        "asymétrie": x.skew(),
    })


def part_somme_egale(df, total, parties, tolerance=1.0):
    """Part des lignes où la somme des colonnes `parties` est égale à `total` (à `tolerance` près)."""
    return float(((df[parties].sum(axis=1) - df[total]).abs() <= tolerance).mean())


def delai_jours(debut, fin):
    """Nombre de jours entre deux dates (fin - début), calculé sur les jours calendaires."""
    return (fin.dt.normalize() - debut.dt.normalize()).dt.days


# ----------------------------------------------------------------------------
# Analyse bivariée (01_02) et liens entre variables (01_03)
# ----------------------------------------------------------------------------
def stats_par_groupe(df, variable, groupe, noms=None):
    """Statistiques d'une variable numérique pour chaque groupe (ex. correctif / non correctif)."""
    out = {}
    for g, part in df.groupby(groupe):
        out[noms.get(g, g) if noms else g] = resume_quantitative(part[variable])
    return pd.DataFrame(out)


def taux_par_modalite(df, colonne, cible, n=15):
    """Pour les n modalités les plus fréquentes : nombre de lignes et part de cible = 1 (en %)."""
    t = df.groupby(colonne, observed=True)[cible].agg(lignes="size", taux="mean")
    t["taux"] = (100 * t["taux"]).round(1)
    return t.sort_values("lignes", ascending=False).head(n).rename(columns={"taux": "% correctifs"})


def classes_cout(cout):
    """Coût découpé en classes (pour le V de Cramér) : nul, puis quartiles des coûts non nuls."""
    s = pd.Series(cout, dtype="float64")
    out = pd.Series("nul", index=s.index, dtype="object")
    non_nul = s > 0
    out[non_nul] = pd.qcut(s[non_nul], 4, labels=["Q1", "Q2", "Q3", "Q4"]).astype(str)
    out[s.isna()] = "INCONNU"
    return out


def classes_delai(delai):
    """Délai de saisie (jours) découpé en classes : avant l'intervention, le jour même, 1-7, 8-30, plus de 30 jours."""
    return pd.cut(pd.Series(delai, dtype="float64"), [-np.inf, -1, 0, 7, 30, np.inf],
                  labels=["avant", "jour même", "1-7 j", "8-30 j", "> 30 j"]).astype(str)


def cramer_avec_cible(df, colonnes, cible):
    """V de Cramér de chaque colonne avec la cible, trié du plus fort au plus faible."""
    from src.features.build import cramers_v
    v = {c: cramers_v(df[c].astype(str), df[cible]) for c in colonnes}
    return pd.DataFrame({"V de Cramér": pd.Series(v), "modalités": df[colonnes].nunique()}) \
        .sort_values("V de Cramér", ascending=False)


def cramer_paires(df, colonnes):
    """V de Cramér de toutes les paires de colonnes, trié du plus fort au plus faible."""
    from itertools import combinations
    from src.features.build import cramers_v
    lignes = [{"variable_1": a, "variable_2": b, "V de Cramér": cramers_v(df[a].astype(str), df[b].astype(str))}
              for a, b in combinations(colonnes, 2)]
    return pd.DataFrame(lignes).sort_values("V de Cramér", ascending=False).reset_index(drop=True)


def resume_par_groupe(df, variables, groupe, noms=None):
    """Moyenne, écart-type et médiane de plusieurs variables, pour chaque groupe (ex. panne / pas de panne).
    Une ligne par variable ; colonnes = (groupe, statistique)."""
    stats = df.groupby(groupe)[variables].agg(["mean", "std", "median"]).T      # index (variable, stat)
    stats = stats.unstack(level=1)                                              # colonnes (groupe, stat)
    stats = stats.rename(columns={"mean": "moyenne", "std": "écart-type", "median": "médiane"}, level=1)
    if noms:
        stats = stats.rename(columns=noms, level=0)
    return stats.reindex(variables)
