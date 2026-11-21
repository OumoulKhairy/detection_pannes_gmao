"""Tests unitaires de la chaîne de modélisation (données synthétiques, quelques secondes)."""
import numpy as np
import pandas as pd
import pytest

from settings.params import FEATURES_ALL, FEATURES_CAT, FEATURES_NUM
from src.models.data import equilibrer, preparer
from src.models.evaluate import choisir_seuil, metriques
from src.models.pipelines import MODELES, creer_modele, variables_du_modele


@pytest.fixture
def jeu():
    rng = np.random.default_rng(0)
    n = 600
    d = pd.DataFrame({c: rng.integers(0, 5, n) for c in FEATURES_NUM})
    for c in FEATURES_CAT:
        d[c] = pd.Categorical(rng.choice(["A", "B", "C"], n))
    d["y"] = (d["n_corr_365j"] + rng.normal(0, 1, n) > 3).astype(int)    # lien réel avec une variable
    return d


def test_equilibrer_donne_50_50_et_garde_toutes_les_pannes(jeu):
    eq = equilibrer(jeu)
    assert eq["y"].mean() == 0.5
    assert (eq["y"] == 1).sum() == (jeu["y"] == 1).sum()


def test_preparer_retire_hors_perimetre_et_issues_inconnues():
    d = pd.DataFrame({"hors_perimetre": [False, True, False, False], "evenement": [1, 1, 0, 0],
                      "duree": [10, 10, 40, 5]})
    p = preparer(d, horizon=30)
    assert list(p["y"]) == [1, 0]            # la ligne hors périmètre et la ligne à suivi trop court sont retirées


def test_seuil_et_metriques_sur_cas_parfait():
    y = np.array([0, 0, 0, 1, 1])
    p = np.array([0.1, 0.2, 0.3, 0.8, 0.9])
    seuil = choisir_seuil(y, p)
    m = metriques(y, p, seuil)
    assert m["f1"] == 1.0 and m["fp"] == 0 and m["fn"] == 0 and m["roc_auc"] == 1.0


@pytest.mark.parametrize("nom", ["Régression linéaire", "Régression logistique", "Forêt aléatoire", "LightGBM"])
def test_les_modeles_apprennent_un_signal_simple(jeu, nom):
    m = creer_modele(nom).fit(jeu[FEATURES_ALL], jeu["y"])
    p = m.predict_proba(jeu[FEATURES_ALL])[:, 1]
    assert metriques(jeu["y"], p, 0.5)["roc_auc"] > 0.8


def test_catalogue_variables_coherentes():
    for nom in MODELES:
        assert set(variables_du_modele(nom)) <= set(FEATURES_ALL)
    assert variables_du_modele("LightGBM (optimisé)") == variables_du_modele("LightGBM")
