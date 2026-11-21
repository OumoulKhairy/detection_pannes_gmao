"""Tests de l'API : routes, validation des entrées, alerte au seuil, équipements inconnus.

Un service factice (modèle qui renvoie des probabilités fixes) évite de charger le vrai modèle ; un test
d'intégration avec le vrai modèle est ignoré si le fichier du modèle ou les données sont absents.
"""
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.api import config
from src.api.main import app
from src.api.model_loader import Service


class ModeleFactice:
    """predict_proba = la colonne `p_test` du tableau (pas de modèle réel)."""

    def predict_proba(self, df):
        return df["p_test"].values.astype(float)


@pytest.fixture
def client():
    d1, d2 = pd.Timestamp("2025-10-31"), pd.Timestamp("2025-11-30")
    snap = pd.DataFrame({"codeEquipement": ["A", "B", "C", "A", "B", "C"], "date_coupure": [d1] * 3 + [d2] * 3,
                         "familleEquipement": ["DEPART_BT", "CABLE_HTA", "ITI"] * 2,
                         "p_test": [0.01, 0.20, 0.05, 0.02, 0.60, 0.10]})
    service = Service({"modele": ModeleFactice(), "seuil": 0.12, "variables": ["x"] * 3, "horizon_jours": 30}, snap)
    app.state.service = service
    with TestClient(app) as c:
        yield c
    del app.state.service


def test_health(client):
    assert client.get("/health").json() == {"status": "ok"}


def test_info_modele(client):
    r = client.get("/model/info").json()
    assert r["horizon_jours"] == 30 and r["seuil"] == 0.12 and r["nb_variables"] == 3
    assert r["dates_disponibles"] == ["2025-10-31", "2025-11-30"]


def test_predict_alerte_au_seuil_et_inconnus(client):
    corps = {"equipements": [{"codeEquipement": "B", "date_coupure": "2025-11-30"},
                             {"codeEquipement": "A", "date_coupure": "2025-11-30"},
                             {"codeEquipement": "ZZZ", "date_coupure": "2025-11-30"}], "expliquer": False}
    r = client.post("/predict", json=corps).json()
    par_code = {x["codeEquipement"]: x for x in r["resultats"]}
    assert par_code["B"]["alerte"] is True and par_code["B"]["probabilite"] == 0.6
    assert par_code["A"]["alerte"] is False
    assert r["inconnus"] == ["ZZZ @ 2025-11-30"]


def test_predict_refuse_une_liste_vide_et_une_date_invalide(client):
    assert client.post("/predict", json={"equipements": []}).status_code == 422
    assert client.post("/predict", json={"equipements": [{"codeEquipement": "A", "date_coupure": "pas-une-date"}]}).status_code == 422


def test_top_classe_par_risque_decroissant(client):
    r = client.get("/top", params={"n": 2, "expliquer": False}).json()
    assert r["date_coupure"] == "2025-11-30"          # défaut : dernière coupure
    assert [x["codeEquipement"] for x in r["resultats"]] == ["B", "C"]
    probas = [x["probabilite"] for x in r["resultats"]]
    assert probas == sorted(probas, reverse=True)


def test_top_date_sans_donnees_renvoie_404(client):
    assert client.get("/top", params={"date_coupure": "2020-01-31"}).status_code == 404


@pytest.mark.skipif(not (config.MODEL_PATH.exists() and config.SNAPSHOTS_PATH.exists()), reason="modèle ou données absents")
def test_integration_vrai_modele():
    with TestClient(app) as c:          # sans service injecté : chargement réel
        r = c.get("/top", params={"n": 3}).json()
    probas = np.array([x["probabilite"] for x in r["resultats"]])
    assert len(probas) == 3 and ((probas > 0) & (probas < 1)).all()
    assert all(x["explication"].startswith("Risque augmenté par") for x in r["resultats"])


def test_export_format_inconnu_renvoie_422(client):
    r = client.post("/predict/export", files={"fichier": ("export.txt", b"abc")})
    assert r.status_code == 422 and "non pris en charge" in r.json()["detail"]


def test_routes_a_variables_precalculees_renvoient_503_sans_snapshots():
    app.state.service = Service({"modele": ModeleFactice(), "seuil": 0.12, "variables": ["x"], "horizon_jours": 30}, None)
    try:
        with TestClient(app) as c:
            assert c.get("/top").status_code == 503
            assert c.post("/predict", json={"equipements": [{"codeEquipement": "A", "date_coupure": "2025-11-30"}]}).status_code == 503
            assert c.get("/health").status_code == 200
    finally:
        del app.state.service


@pytest.mark.skipif(not (config.MODEL_PATH.exists() and config.SNAPSHOTS_PATH.exists() and (config.SNAPSHOTS_PATH.parent / "ot_type.parquet").exists()),
                    reason="modèle ou données absents")
def test_integration_export_brut_donne_les_memes_scores_que_les_variables_stockees():
    import io
    tampon = io.BytesIO()
    pd.read_parquet(config.SNAPSHOTS_PATH.parent / "ot_type.parquet").to_parquet(tampon)
    with TestClient(app) as c:
        via_export = c.post("/predict/export", files={"fichier": ("e.parquet", tampon.getvalue())},
                            data={"date_coupure": "2025-11-30", "n": 5, "expliquer": "false"}).json()
        via_stock = c.get("/top", params={"n": 5, "expliquer": False}).json()
    assert [(x["codeEquipement"], x["probabilite"]) for x in via_export["resultats"]] == \
           [(x["codeEquipement"], x["probabilite"]) for x in via_stock["resultats"]]
    assert via_export["n_alertes"] > 0 and via_export["n_equipements"] > 1000
