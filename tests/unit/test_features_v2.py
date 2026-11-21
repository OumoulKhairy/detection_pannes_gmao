"""Tests des variables v2 : anti-fuite (invariance + recalcul à la main), étiquette, prétraitement sans fuite."""
import numpy as np
import pandas as pd
import pytest

from src.data.make_dataset import SchemaError, typer, verifier_schema, SCHEMA
from src.features.build import ajouter_cible, etiquette_horizon
from src.features.variables import (GROUPES, etiquette_30j, preparer_ot, variables_a_date, ot_visibles)
from src.models.jeux import Pretraitement, corriger_prior, sous_echantillonner

R = "date_realisation"


def faux_ot(n_eq=30, n_ot=900, seed=0):
    """OT synthétiques : réalisés sur 2 ans, saisis 0 à 40 jours plus tard."""
    rng = np.random.default_rng(seed)
    real = pd.Timestamp("2022-01-01") + pd.to_timedelta(rng.integers(0, 730, n_ot), unit="D")
    saisie = real + pd.to_timedelta(rng.integers(0, 40, n_ot), unit="D")
    eq = rng.integers(0, n_eq, n_ot)
    ot = pd.DataFrame({
        "codeOT": np.arange(n_ot), "codeEquipement": [f"LM{1000 + e // 5}X{e}" for e in eq],
        "typeIntervention": rng.choice(["CORR", "PREV", "TRVX"], n_ot, p=[.7, .2, .1]),
        R: real, "date_connue": saisie, "dateCreation": saisie,
        "coutMaintenance": rng.choice([0, 1000.0, 50000.0, -5.0], n_ot),
        "classeIntervention": rng.choice(["ELEC", "POSTE", None, "RARE"], n_ot),
        "familleEquipement": [f"F{e % 3}" for e in eq], "zone": [f"Z{e % 2}" for e in eq],
        "fonction": [f"FN{e % 4}" for e in eq],
        "Equipement_Parent": [f"P{e // 10}" if e % 7 else None for e in eq],
    })
    return preparer_ot(ot)


D = pd.Timestamp("2023-03-31")


def test_aucune_fuite_invariance_au_futur():
    """Les variables à la date D ne changent pas si on supprime tout ce qui n'est pas visible à D
    (OT réalisés après D, ou réalisés avant D mais saisis après D)."""
    ot = faux_ot()
    a = variables_a_date(ot, D).set_index("codeEquipement").sort_index()
    visible = ot[(ot[R] <= D) & (ot["date_connue"] <= D)]
    assert len(visible) < len(ot) and (ot[(ot[R] <= D) & (ot["date_connue"] > D)]).shape[0] > 0
    b = variables_a_date(visible, D).set_index("codeEquipement").sort_index()
    pd.testing.assert_frame_equal(a, b, check_dtype=False)


def test_un_ot_saisi_apres_la_coupure_est_invisible():
    ot = faux_ot()
    eq = ot["codeEquipement"].iloc[0]
    avant = variables_a_date(ot, D).set_index("codeEquipement").loc[eq]
    extra = ot.iloc[[0]].copy()
    extra["codeOT"], extra["typeIntervention"] = 999999, "CORR"
    extra[R], extra["date_connue"] = D - pd.Timedelta(days=2), D + pd.Timedelta(days=3)   # réalisé avant, saisi après
    apres = variables_a_date(pd.concat([ot, extra]), D).set_index("codeEquipement").loc[eq]
    pd.testing.assert_series_equal(avant, apres, check_names=False)


def test_recalcul_a_la_main_sur_un_echantillon():
    """Recalcule à la main, avec des boucles simples, quelques variables pour 6 équipements."""
    ot = faux_ot()
    res = variables_a_date(ot, D).set_index("codeEquipement")
    vis = ot[(ot[R] <= D) & (ot["date_connue"] <= D)]
    for eq in res.index[:6]:
        c = vis[(vis["codeEquipement"] == eq) & (vis["typeIntervention"] == "CORR")]
        j = (D - c[R]).dt.days
        assert res.loc[eq, "n_corr_30j"] == (j < 30).sum()
        assert res.loc[eq, "n_corr_365j"] == (j < 365).sum()
        assert res.loc[eq, "n_corr_total"] == len(c)
        if len(c):
            assert res.loc[eq, "jours_depuis_corr"] == j.min()
            assert res.loc[eq, "decay_90"] == pytest.approx(np.exp(-j / 90).sum())
            assert res.loc[eq, "jamais_corr"] == 0
        else:
            assert np.isnan(res.loc[eq, "jours_depuis_corr"]) and res.loc[eq, "jamais_corr"] == 1
        jours = np.sort(c[R].dt.normalize().unique())
        if len(jours) >= 3:
            ecarts = np.diff(jours).astype("timedelta64[D]").astype(int)
            assert res.loc[eq, "ecart_std_corr"] == pytest.approx(ecarts.std(ddof=1))
            assert res.loc[eq, "ecart_dernier"] == ecarts[-1]


def test_pas_de_valeur_sentinelle():
    res = variables_a_date(faux_ot(), D)
    assert res["jours_depuis_corr"].max() < 3000 and res["jours_depuis_corr"].isna().sum() >= 0
    assert (res["jamais_corr"] == res["jours_depuis_corr"].isna().astype(int)).all()


def test_toutes_les_variables_des_groupes_existent():
    res = variables_a_date(faux_ot(), D)
    for g, fs in GROUPES.items():
        assert set(fs) <= set(res.columns), g


def test_taux_categorie_n_utilise_que_le_passe():
    """Le taux par catégorie à D ne change pas si on ajoute des pannes futures (> D) à la catégorie."""
    ot = faux_ot()
    avant = variables_a_date(ot, D).set_index("codeEquipement")["taux_famille_365"]
    futur = ot[ot[R] > D].copy()
    futur["typeIntervention"] = "CORR"
    futur[R] = futur[R] + pd.Timedelta(days=1)
    apres = variables_a_date(pd.concat([ot, futur]), D).set_index("codeEquipement")["taux_famille_365"]
    pd.testing.assert_series_equal(avant, apres)


def test_etiquette_identique_a_la_cible_de_survie_historique():
    """G4 : la cible « panne dans les 30 jours » de v2 = celle de build.ajouter_cible + etiquette_horizon."""
    ot = faux_ot()
    ot = ot.assign(typeIntervention=ot["typeIntervention"])
    dates = [pd.Timestamp("2022-06-30"), pd.Timestamp("2022-10-31"), pd.Timestamp("2023-01-31")]
    snap = pd.concat([variables_a_date(ot, d) for d in dates], ignore_index=True)[["codeEquipement", "date_coupure"]]
    v2 = etiquette_30j(snap, ot, fin_obs_train="2023-06-30", fin_obs_test="2023-06-30")
    ancien = ajouter_cible(snap.copy(), ot, "2023-06-30")
    ancien["y"] = etiquette_horizon(ancien, 30)
    ancien = ancien.dropna(subset=["y"])
    m = v2[v2["y_connu"]].merge(ancien[["codeEquipement", "date_coupure", "y"]], on=["codeEquipement", "date_coupure"],
                                suffixes=("", "_ancien"))
    assert len(m) == len(ancien) > 50
    assert (m["y"] == m["y_ancien"]).all()


# ---------------------------------------------------------------- prétraitement
def tab(n, seed, cats):
    rng = np.random.default_rng(seed)
    d = pd.DataFrame({"a": rng.exponential(3, n), "b": rng.normal(0, 1, n), "c": rng.choice(cats, n)})
    d.loc[rng.random(n) < .2, "a"] = np.nan
    return d


@pytest.mark.parametrize("mode", ["gbm", "ordinal", "lineaire"])
def test_pretraitement_ajuste_sur_le_train_seul(mode):
    train, val = tab(2000, 0, ["x", "y", "z"]), tab(500, 1, ["x", "y", "z", "NOUVEAU"])
    val["a"] += 1000                                         # une valeur extrême en val ne doit rien changer au train
    p1 = Pretraitement(["a", "b"], ["c"], mode, rares_min=50).fit(train)
    p2 = Pretraitement(["a", "b"], ["c"], mode, rares_min=50).fit(train)
    pd.testing.assert_frame_equal(p1.transform(train), p2.transform(pd.concat([train, val]).iloc[:len(train)]))
    if mode == "lineaire":                                   # moyennes / médianes proviennent du train seul
        assert p1.mediane_["a"] == pytest.approx(train["a"].median())
    sortie = p1.transform(val)                               # catégorie inconnue gérée
    assert len(sortie) == len(val) and not sortie.isna().all().any()
    if mode == "lineaire":
        assert not sortie.isna().any().any()


def test_modalites_rares_regroupees_et_inconnues_en_autre():
    train = pd.DataFrame({"c": ["A"] * 100 + ["B"] * 100 + ["rare"] * 3, "a": 1.0})
    p = Pretraitement(["a"], ["c"], "gbm", rares_min=10).fit(train)
    assert p.modalites_["c"] == ["A", "B"]
    out = p.transform(pd.DataFrame({"c": ["rare", "jamais_vu", None, "A"], "a": 1.0}))
    assert list(out["c"].astype(str)) == ["_rare_", "_rare_", "_absent_", "A"]


def test_sous_echantillonnage_et_correction_du_prior():
    d = pd.DataFrame({"y": [1] * 50 + [0] * 950, "x": range(1000)})
    s = sous_echantillonner(d)
    assert s["y"].mean() == .5 and (s["y"] == 1).sum() == 50
    assert corriger_prior(np.array([.5]), .5, .05)[0] == pytest.approx(.05)


# ---------------------------------------------------------------- chargement et schéma
def brut_minimal():
    cols = list(SCHEMA)
    d = pd.DataFrame({c: [None, None] for c in cols})
    d["codeOT"], d["codeEquipement"], d["typeIntervention"] = [1, 2], ["A1", 12], ["corr ", "PREV"]
    d["dateDebutPrevue"] = ["2024-01-02 00:00:00.000", "2024-02-03 00:00:00.000"]
    d["dateCreation"] = ["2024-01-05 10:00:00.000"] * 2
    d["coutMaintenance"] = [10.0, 0.0]
    return d


def test_typer_donne_les_types_attendus():
    t = typer(brut_minimal())
    assert str(t["codeEquipement"].dtype) == "string" and t["codeEquipement"].tolist() == ["A1", "12"]
    assert str(t["typeIntervention"].dtype) == "category"
    assert pd.api.types.is_datetime64_any_dtype(t["dateDebutPrevue"])
    assert verifier_schema(t)["n_lignes"] == 2


def test_schema_echoue_avec_message_clair():
    t = typer(brut_minimal())
    with pytest.raises(SchemaError, match="colonnes absentes"):
        verifier_schema(t.drop(columns=["zone"]))
    t2 = t.copy()
    t2.loc[0, "codeEquipement"] = pd.NA
    with pytest.raises(SchemaError, match="codeEquipement"):
        verifier_schema(t2)
    b = brut_minimal()
    b["coutMaintenance"] = ["abc", "0"]
    with pytest.raises(SchemaError, match="coutMaintenance"):
        typer(b)
    b = brut_minimal()
    b["dateDebutPrevue"] = ["pas une date", "2024-01-01"]
    with pytest.raises(SchemaError, match="dateDebutPrevue"):
        typer(b)
