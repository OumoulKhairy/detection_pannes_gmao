"""Tests de l'API. Lancer depuis la racine du projet : pytest api/tests -q
Le service est créé une seule fois pour tous les tests (chargement des OT : environ 1 à 2 minutes)."""
import pytest
from fastapi.testclient import TestClient

import api.main as m
from api.service import ServicePannes


@pytest.fixture(scope="module")
def client():
    m.service = ServicePannes()
    with TestClient(m.app) as c:
        yield c


@pytest.fixture(scope="module")
def code(client):
    return client.get("/classement", params={"n": 1}).json()["lignes"][0]["code_equipement"]


def test_sante(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["statut"] == "ok" and r.json()["equipements"] > 0


def test_predire(client, code):
    r = client.get(f"/predict/{code}", params={"horizon": 34})
    assert r.status_code == 200
    p = r.json()
    assert 0 <= p["risque"] <= 1 and p["horizon_jours"] == 34
    assert set(p["risques"]) >= {"7j", "30j", "90j", "180j", "365j"}
    assert p["risques"]["7j"] <= p["risques"]["30j"] <= p["risques"]["365j"]      # le risque monte avec h
    assert p["explication"]


def test_equipement_inconnu(client):
    assert client.get("/predict/CODE_QUI_N_EXISTE_PAS").status_code == 404


@pytest.mark.parametrize("h", [0, 366, -5])
def test_horizon_invalide(client, code, h):
    assert client.get(f"/predict/{code}", params={"horizon": h}).status_code == 422


def test_lot(client, code):
    r = client.post("/predict/batch", json={"codes": [code, "INCONNU"], "horizon": 30})
    assert r.status_code == 200 and len(r.json()["predictions"]) == 1 and r.json()["inconnus"] == ["INCONNU"]


def test_classement(client):
    lignes = client.get("/classement", params={"n": 20}).json()["lignes"]
    risques = [l["risque"] for l in lignes]
    assert len(lignes) == 20 and risques == sorted(risques, reverse=True)


def test_classement_par_famille(client):
    r = client.get("/classement", params={"famille": "CELLULE_DEPART", "par_famille": True, "n": 1000}).json()
    assert r["seuil"] == "par_famille" and any(l["a_risque"] for l in r["lignes"])   # la famille a enfin des alertes


def test_prevision(client):
    r = client.get("/forecast", params={"par": "zone", "horizon": 30}).json()
    assert r["total_attendus"] > 0 and abs(sum(l["en_panne_attendus"] for l in r["lignes"]) - r["total_attendus"]) < 1


def test_courbe(client):
    pts = client.get("/forecast/courbe").json()["points"]
    assert len(pts) == 12 and all(a["cumul"] <= b["cumul"] for a, b in zip(pts, pts[1:]))


# ---------------------------------------------------------------- prévision dans le temps
def test_classement_periode(client):
    r = client.get("/classement", params={"debut": "2026-04-01", "fin": "2026-04-30", "n": 20})
    assert r.status_code == 200
    c = r.json()
    assert c["debut"] == "2026-04-01" and c["fin"] == "2026-04-30" and c["horizon_jours"] == 30
    risques = [l["risque"] for l in c["lignes"]]
    assert risques == sorted(risques, reverse=True) and all(0 <= x <= 1 for x in risques)


def test_classement_hors_prevision(client):
    assert client.get("/classement", params={"debut": "2028-01-01"}).status_code == 422
    assert client.get("/classement", params={"debut": "2026-05-01", "fin": "2026-04-01"}).status_code == 422


def test_seulement_a_risque(client):
    c = client.get("/classement", params={"seulement_a_risque": True, "n": 1000}).json()
    assert all(l["a_risque"] for l in c["lignes"])


def test_calendrier(client):
    c = client.get("/calendrier", params={"mois": "2026-03"}).json()
    assert c["mois_disponibles"][0] == "2026-02" and c["mois_disponibles"][-1] == "2027-01"
    n = sum(len(j["equipements"]) for j in c["jours"])
    assert n == c["total"] and all(j["date"].startswith("2026-03") for j in c["jours"])


def test_predire_details(client, code):
    p = client.get(f"/predict/{code}").json()
    assert len(p["courbe"]) == 365 and p["courbe"][0]["risque"] <= p["courbe"][-1]["risque"]
    assert isinstance(p["historique"], list)


def test_zones_mois(client):
    z = client.get("/forecast/zones-mois").json()
    assert len(z["mois"]) == 12 and all(len(l["valeurs"]) == 12 for l in z["lignes"])


def test_validation(client):
    v = client.get("/forecast/validation").json()
    assert v["points"] and v["total_observes"] > 0


def test_filtres_et_accueil(client):
    f = client.get("/filtres").json()
    assert "DEPART_BT" in f["familles"] and f["zones"]
    assert client.get("/", follow_redirects=False).status_code in (302, 307)
