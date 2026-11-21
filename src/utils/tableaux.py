"""Écriture de tableaux pandas en Markdown (sans dépendance) pour les rapports."""
import numpy as np
import pandas as pd


def _fmt(v, d):
    if isinstance(v, (float, np.floating)):
        return "" if np.isnan(v) else f"{v:.{d}f}"
    return str(v)


def md(df, decimales=4, index=False):
    """DataFrame -> tableau Markdown."""
    df = df.reset_index() if index else df
    ent = "| " + " | ".join(map(str, df.columns)) + " |"
    sep = "|" + "|".join("---" for _ in df.columns) + "|"
    lignes = ["| " + " | ".join(_fmt(v, decimales) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join([ent, sep] + lignes)


def ecrire(df, chemin, titre=None, decimales=4, index=False):
    """Enregistre le tableau dans `chemin` (Markdown) et le renvoie sous forme de texte."""
    texte = (f"### {titre}\n\n" if titre else "") + md(df, decimales, index) + "\n"
    chemin.parent.mkdir(parents=True, exist_ok=True)
    chemin.write_text(texte, encoding="utf-8")
    return texte
