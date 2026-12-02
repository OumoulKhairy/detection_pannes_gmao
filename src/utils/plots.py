"""Graphiques réutilisables (Plotly).

Les boxplots sont construits à partir de statistiques déjà calculées (quartiles, moustaches) :
on peut ainsi les tracer sur plus d'un million de lignes sans alourdir le notebook.
"""
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots


def stats_box(x):
    """Quartiles et moustaches (1,5 x écart interquartile) d'une série."""
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    q1, med, q3 = np.percentile(x, [25, 50, 75])
    iqr = q3 - q1
    bas = x[x >= q1 - 1.5 * iqr].min()
    haut = x[x <= q3 + 1.5 * iqr].max()
    return dict(q1=[q1], median=[med], q3=[q3], lowerfence=[bas], upperfence=[haut], mean=[x.mean()])


def boxplots_par_classe(df, variables, classe, noms_classes, couleurs, titre, ncols=3, log=False):
    """Un boxplot par variable, une boîte par classe (par exemple panne / pas de panne).
    log=True : on trace log(1 + valeur), utile pour les comptages et les coûts très asymétriques."""
    nrows = int(np.ceil(len(variables) / ncols))
    fig = make_subplots(rows=nrows, cols=ncols, subplot_titles=variables)
    for i, v in enumerate(variables):
        r, c = i // ncols + 1, i % ncols + 1
        for k, nom in noms_classes.items():
            x = df.loc[df[classe] == k, v].to_numpy(float)
            if log:
                x = np.log1p(np.clip(x, 0, None))
            fig.add_trace(go.Box(name=nom, x=[nom], marker_color=couleurs[k], showlegend=(i == 0),
                                 legendgroup=nom, **stats_box(x)), row=r, col=c)
    fig.update_layout(title=titre + (" (échelle log(1 + valeur))" if log else ""),
                      height=320 * nrows, template="plotly_white")
    return fig


def courbes_survie(df, groupes, titre, ordre=None, horizons=(7, 30, 90), duree="duree", evenement="evenement"):
    """Une courbe "probabilité de panne dans les h jours" (Kaplan-Meier) par groupe d'équipements,
    et un tableau résumé : probabilité de panne à quelques horizons et délai médian.
    Renvoie (figure, tableau)."""
    import pandas as pd
    import plotly.express as px
    from src.features.build import kaplan_meier, proba_panne, delai_median
    ordre = list(ordre) if ordre is not None else sorted(pd.unique(pd.Series(groupes).dropna()))
    couleurs = px.colors.sequential.Reds[2:] if len(ordre) <= 7 else px.colors.qualitative.Plotly
    fig, lignes = go.Figure(), []
    for i, g in enumerate(ordre):
        m = (np.asarray(groupes) == g)
        if m.sum() == 0:
            continue
        k = kaplan_meier(df.loc[m, duree], df.loc[m, evenement])
        fig.add_trace(go.Scatter(x=k["jour"], y=1 - k["survie"], name=str(g), line_color=couleurs[i % len(couleurs)]))
        lignes.append({"groupe": g, "lignes": int(m.sum()),
                       **{f"P(panne ≤ {h} j)": round(proba_panne(k, h), 3) for h in horizons},
                       "délai médian (jours)": delai_median(k)})
    fig.update_layout(title=titre, template="plotly_white", height=420, yaxis_tickformat=".0%",
                      xaxis_title="horizon h (jours)", yaxis_title="probabilité de panne dans les h jours")
    return fig, pd.DataFrame(lignes)


# ----------------------------------------------------------------------------
# Analyse univariée
# ----------------------------------------------------------------------------
def barres_modalites(s, titre, n=15):
    """Les n modalités les plus fréquentes d'une variable qualitative (barres horizontales, en % des lignes)."""
    import pandas as pd
    eff = s.value_counts().head(n)
    part = 100 * eff / len(s)
    fig = go.Figure(go.Bar(x=part.values[::-1], y=[str(v) for v in eff.index[::-1]], orientation="h",
                           text=[f"{p:.1f} %" for p in part.values[::-1]], textposition="outside",
                           marker_color="#2a78d6"))
    fig.update_layout(title=titre, template="plotly_white", height=max(300, 26 * len(eff) + 120),
                      xaxis_title="% des lignes", margin={"l": 160})
    return fig


def histogramme(x, titre, axe_x, log=False, nbins=60):
    """Histogramme d'une variable numérique (classes calculées avec numpy) ; log=True trace log(1 + valeur) pour les variables très asymétriques."""
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    if log:
        x = np.log1p(np.clip(x, 0, None))
        axe_x = f"log(1 + {axe_x})"
    effectifs, bords = np.histogram(x, bins=nbins)          # calculé ici : le graphique reste léger
    centres = (bords[:-1] + bords[1:]) / 2
    fig = go.Figure(go.Bar(x=centres, y=effectifs, width=np.diff(bords), marker_color="#2a78d6"))
    fig.update_layout(title=titre, template="plotly_white", height=380, xaxis_title=axe_x,
                      yaxis_title="nombre de lignes", bargap=0.05)
    return fig


def boxplot_simple(x, titre, axe, log=False):
    """Boxplot d'une seule variable (à partir des quartiles calculés)."""
    x = np.asarray(x, float)
    if log:
        x = np.log1p(np.clip(x, 0, None))
        axe = f"log(1 + {axe})"
    fig = go.Figure(go.Box(name=axe, x=[axe], marker_color="#2a78d6", **stats_box(x)))
    fig.update_layout(title=titre, template="plotly_white", height=380, showlegend=False)
    return fig


def serie_mensuelle(dates, titre, couleur=None, par=None):
    """Nombre de lignes par mois (une courbe par modalité de `par` si donné)."""
    import pandas as pd
    d = pd.DataFrame({"mois": pd.to_datetime(dates).dt.to_period("M").dt.to_timestamp()})
    fig = go.Figure()
    if par is None:
        n = d.groupby("mois").size()
        fig.add_trace(go.Scatter(x=n.index, y=n.values, mode="lines+markers", line_color=couleur or "#2a78d6",
                                 name="lignes"))
    else:
        d["groupe"] = np.asarray(par)
        for g, part in d.groupby("groupe"):
            n = part.groupby("mois").size()
            fig.add_trace(go.Scatter(x=n.index, y=n.values, mode="lines", name=str(g)))
    fig.update_layout(title=titre, template="plotly_white", height=380, xaxis_title="mois",
                      yaxis_title="nombre de lignes")
    return fig


# ----------------------------------------------------------------------------
# Analyse bivariée et liens
# ----------------------------------------------------------------------------
def barres_taux(table, titre, taux_moyen, colonne="% correctifs"):
    """Part de correctifs par modalité (barres horizontales), avec le taux moyen en pointillés."""
    t = table.iloc[::-1]
    fig = go.Figure(go.Bar(x=t[colonne], y=[str(i) for i in t.index], orientation="h", marker_color="#2a78d6",
                           text=[f"{v:.0f} % ({n:,} OT)".replace(",", " ") for v, n in zip(t[colonne], t["lignes"])],
                           textposition="outside"))
    fig.add_vline(x=taux_moyen, line_dash="dash", line_color="#d1495b",
                  annotation_text=f"moyenne {taux_moyen:.0f} %", annotation_position="top")
    fig.update_layout(title=titre, template="plotly_white", height=max(320, 28 * len(t) + 140),
                      xaxis_title=colonne, xaxis_range=[0, 115], margin={"l": 170})
    return fig


def barres_valeurs(serie, titre, axe_x, seuil=None):
    """Barres horizontales d'une série de valeurs (ex. V de Cramér), avec un seuil éventuel en pointillés."""
    s = serie.iloc[::-1]
    fig = go.Figure(go.Bar(x=s.values, y=[str(i) for i in s.index], orientation="h", marker_color="#2a78d6",
                           text=[f"{v:.2f}" for v in s.values], textposition="outside"))
    if seuil is not None:
        fig.add_vline(x=seuil, line_dash="dash", line_color="#d1495b", annotation_text=f"seuil {seuil}")
    fig.update_layout(title=titre, template="plotly_white", height=max(320, 28 * len(s) + 140),
                      xaxis_title=axe_x, xaxis_range=[0, 1.1], margin={"l": 260})
    return fig
