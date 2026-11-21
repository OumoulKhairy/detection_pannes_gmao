"""Tests du calcul des variables à partir d'un export brut (chemin utilisé par POST /predict/export et par 09_predire.py)."""
import io

import numpy as np
import pandas as pd
import pytest

from settings.params import DATA_PROCESSED
from src.data.make_dataset import SCHEMA, SchemaError
from src.features.en_ligne import derniere_coupure_possible, lire_export, variables_a_la_date

OT_TYPE = DATA_PROCESSED / "ot_type.parquet"
SNAPSHOTS = DATA_PROCESSED / "snapshots_v2.parquet"


def export_minimal(n=6):
    """Petit export valide : toutes les colonnes du schéma, quelques OT sur 2 équipements."""
    lignes = []
    for i in range(n):
        lignes.append({"codeOT": i + 1, "codeEquipement": "LM0421AAAA" if i % 2 else "LM0421BBBB", "etatOT": "TERMINE", "intervention": "x",
                       "typeIntervention": "CORR" if i % 3 else "PREV", "classeIntervention": "ELEC", "zone": "DAKAR", "fonction": "DEP",
                       "familleEquipement": "DEPART_BT", "entiteIntervention": "E", "entiteAction": "E",
                       "dateCreation": pd.Timestamp("2025-01-10") + pd.Timedelta(days=20 * i),
                       "dateDebutPrevue": pd.Timestamp("2025-01-05") + pd.Timedelta(days=20 * i),
                       "dateFinPrevue": pd.Timestamp("2025-01-06") + pd.Timedelta(days=20 * i), "numeroPlan": 1.0, "coutMaintenance": 100.0,
                       "CoutMainDoeuvre": 1.0, "CoutMateriel": 1.0, "CoutService": 1.0, "CoutMoyen": 1.0,
                       "DatePlanifiee": pd.Timestamp("2025-01-01"), "entiteEquipement": "E", "SOURCE": 1.0,
                       "Equipement_Parent": "P", "Alimente_par": "Q"})
    return pd.DataFrame(lignes)[list(SCHEMA)]


def en_parquet(df):
    tampon = io.BytesIO()
    df.to_parquet(tampon)
    tampon.seek(0)
    return tampon


def test_lire_export_accepte_un_export_valide():
    ot = lire_export(en_parquet(export_minimal()), nom="export.parquet")
    assert len(ot) == 6 and str(ot["codeEquipement"].dtype) == "string"


def test_lire_export_refuse_colonne_absente_et_format_inconnu():
    with pytest.raises(SchemaError, match="zone"):
        lire_export(en_parquet(export_minimal().drop(columns=["zone"])), nom="e.parquet")
    with pytest.raises(SchemaError, match="non pris en charge"):
        lire_export(io.BytesIO(b"abc"), nom="e.txt")


def test_derniere_coupure_possible_est_un_mois_clos():
    ot = export_minimal()
    ot["dateCreation"] = pd.Timestamp("2025-11-15")
    assert derniere_coupure_possible(ot) == pd.Timestamp("2025-10-31")
    ot["dateCreation"] = pd.Timestamp("2025-11-30")
    assert derniere_coupure_possible(ot) == pd.Timestamp("2025-11-30")


def test_variables_a_la_date_signale_une_donnee_ancienne_et_une_date_hors_fin_de_mois():
    ot = lire_export(en_parquet(export_minimal()), nom="e.parquet")
    _, infos = variables_a_la_date(ot, "2025-08-15")
    assert any("dernière saisie" in a for a in infos["avertissements"])
    assert any("fin de mois" in a for a in infos["avertissements"])


def test_variables_n_utilisent_que_les_ot_connus_a_la_date():
    ot = lire_export(en_parquet(export_minimal()), nom="e.parquet")
    tot, _ = variables_a_la_date(ot, "2025-05-31")
    tard, _ = variables_a_la_date(ot, "2025-05-01")
    n = lambda v: int(v["n_corr_total"].sum())
    assert n(tard) <= n(tot)


@pytest.mark.skipif(not (OT_TYPE.exists() and SNAPSHOTS.exists()), reason="données absentes")
def test_variables_recalculees_identiques_aux_snapshots_stockes():
    """Le chemin « export brut -> variables » donne exactement les variables de l'entraînement (octobre 2025)."""
    d = pd.Timestamp("2025-10-31")
    variables, _ = variables_a_la_date(pd.read_parquet(OT_TYPE), d)
    stock = pd.read_parquet(SNAPSHOTS, filters=[("date_coupure", "==", d)])
    stock = stock[~stock["hors_perimetre"]]
    m = stock.merge(variables, on="codeEquipement", suffixes=("_s", "_r"))
    assert len(m) == len(stock) == len(variables)
    for c in variables.columns:
        if c == "codeEquipement":
            continue
        a, b = m[c + "_s"], m[c + "_r"]
        egal = (a.isna() & b.isna()) | (a.astype(object) == b.astype(object))
        if not egal.all():                          # flottants : tolérance
            egal |= (pd.to_numeric(a, errors="coerce") - pd.to_numeric(b, errors="coerce")).abs() < 1e-9
        assert egal.all(), f"colonne {c} différente"
