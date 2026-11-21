"""Tests de l'interprétation : groupes, importance par groupe, phrase d'explication."""
import numpy as np
import pandas as pd

from src.models import interpret
from src.models import selection as S


def test_groupe_de_variable_connue_et_inconnue():
    une = next(iter(S.GROUPES.values()))[0]
    assert interpret.groupe_de(une) in S.GROUPES
    assert interpret.groupe_de("variable_inexistante") == "autre"


def test_importance_par_groupe_somme_a_un():
    rng = np.random.default_rng(0)
    cols = [S.GROUPES[g][0] for g in list(S.GROUPES)[:3]]
    contrib = pd.DataFrame(rng.normal(size=(50, 3)), columns=cols)
    part = interpret.importance_par_groupe(contrib)
    assert abs(part.sum() - 1) < 1e-9 and (part >= 0).all()


def test_explication_cite_les_variables_qui_montent_et_celle_qui_baisse():
    contrib = pd.Series({"a": 1.0, "b": 0.5, "c": 0.1, "d": -0.4})
    valeurs = pd.Series({"a": 12.3456789, "b": "X", "c": 3, "d": 7})
    txt = interpret.explication(contrib, valeurs, n=2)
    assert "a = 12.35" in txt and "b = X" in txt and "c" not in txt.split("Réduit")[0]
    assert txt.endswith("Réduit surtout par : d = 7")


def test_explication_sans_variable_qui_baisse():
    txt = interpret.explication(pd.Series({"a": 1.0, "b": 0.2}), pd.Series({"a": 1, "b": 2}), n=3)
    assert "Réduit" not in txt
