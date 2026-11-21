"""Tests de l'incertitude, de la calibration, du découpage v2 et de la sélection de variables."""
import numpy as np
import pandas as pd
import pytest

from src.models.incertitude import (bootstrap, courbe_calibration, difference_appariee, indices_bootstrap,
                                    metriques_scalaires, seuil_f1, tableau_par_famille)
from src.models.jeux import PLIS, selection
from src.models.selection import psi, stabilite_variables


def jeu(n=3000, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    y = (x + rng.normal(size=n) > 1.5).astype(int)
    return y, 1 / (1 + np.exp(-(x - 1.5))), np.repeat(np.arange(n // 3), 3)


def test_bootstrap_intervalle_contient_la_valeur_et_respecte_les_groupes():
    y, p, g = jeu()
    idx = indices_bootstrap(g, B=40, seed=1)
    # chaque tirage contient des équipements entiers : taille multiple de 3
    assert all(len(i) % 3 == 0 for i in idx)
    res, tir = bootstrap(y, p, seuil_f1(y, p), g, indices=idx)
    assert (res["ic_bas"] <= res["valeur"] + 1e-9).all() and (res["valeur"] <= res["ic_haut"] + 1e-9).all()
    assert len(tir) == 40


def test_difference_appariee_detecte_un_ecart_net():
    y, p, g = jeu()
    idx = indices_bootstrap(g, B=40)
    _, ta = bootstrap(y, p, .3, g, indices=idx)
    _, tb = bootstrap(y, np.random.default_rng(1).random(len(y)), .3, g, indices=idx)   # modèle aléatoire
    d = difference_appariee(ta, tb)
    assert d.loc["roc_auc", "significatif"] and d.loc["roc_auc", "diff"] > 0.2
    assert not difference_appariee(ta, ta).loc["pr_auc", "significatif"]


def test_calibration_et_familles():
    y, p, _ = jeu(6000)
    cal = courbe_calibration(y, p)
    assert len(cal) == 10 and cal["freq_observee"].is_monotonic_increasing
    df = pd.DataFrame({"familleEquipement": np.where(np.arange(len(y)) % 2, "A", "B"), "y": y})
    t = tableau_par_famille(df, p, .3)
    assert set(t["famille"]) == {"A", "B"} and (t["auc"] > .6).all()


def test_psi_nul_sur_meme_loi_et_grand_sur_derive():
    rng = np.random.default_rng(0)
    a = rng.normal(size=5000)
    assert psi(a, rng.normal(size=5000)) < 0.05
    assert psi(a, rng.normal(2, 1, 5000)) > 0.25


def snap_synth():
    rng = np.random.default_rng(0)
    d = pd.DataFrame({"date_coupure": rng.choice(pd.date_range("2022-01-31", "2025-11-30", freq="ME"), 6000),
                      "codeEquipement": rng.integers(0, 500, 6000).astype(str)})
    d["x"] = rng.normal(size=len(d))
    d["y"] = (d["x"] + rng.normal(size=len(d)) > 1.2).astype(int)
    d["hors_perimetre"] = False
    d["y_connu"] = ~d["date_coupure"].between("2025-05-31", "2025-07-31")
    return d


def test_selection_ne_depasse_jamais_le_31_mai_2025():
    s = snap_synth()
    for pli in PLIS:
        for a, b in [(pli[0], pli[0]), (pli[1], pli[2])]:
            d = selection(s, "2022-01-31", b) if a == pli[0] else selection(s, a, b)
            assert (d["date_coupure"] + pd.Timedelta(days=30)).max() <= pd.Timestamp("2025-05-31")
    # le test n'est lisible que par une demande explicite de ses dates
    t = selection(s, "2025-08-31", "2025-11-30")
    assert t["date_coupure"].min() >= pd.Timestamp("2025-08-31")


def test_plis_glissants_sont_ordonnes_sans_chevauchement():
    for fin_tr, d_val, f_val in PLIS:
        assert pd.Timestamp(fin_tr) < pd.Timestamp(d_val) <= pd.Timestamp(f_val)
        assert pd.Timestamp(d_val) - pd.Timestamp(fin_tr) >= pd.Timedelta(days=30)     # la cible du train est finie
    assert [p[1] for p in PLIS] == sorted(p[1] for p in PLIS)


def test_stabilite_variable_informative_est_stable():
    s = snap_synth()
    t = stabilite_variables(s, ["x"], {"a": ("2022-01-01", "2023-12-31"), "b": ("2024-01-01", "2025-04-30")})
    assert t.loc[0, "signe_stable"] and t.loc[0, "auc_min"] > .6
