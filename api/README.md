# API FastAPI

Sert les prévisions du modèle de survie. Au démarrage, elle charge `models/predicteur_pannes.pkl` et `data/raw/FaitOT.xlsx`, calcule les variables de tous les équipements au **31/01/2026** (fin des données), puis leurs courbes de survie sur 365 jours. Démarrage : environ 30 secondes.

## Lancer
Depuis la **racine du projet** (pas depuis `api/`) :
```bash
uvicorn api.main:app --reload
```
Documentation interactive (tester chaque route) : **http://localhost:8000/docs**

## Routes

| Méthode | Route | Rôle |
|---|---|---|
| GET | `/health` | État de l'API : modèle, date de référence, nombre d'équipements, fin de la prévision |
| GET | `/filtres` | Familles et zones connues (listes déroulantes du front) |
| GET | `/predict/{code}?horizon=30` | Risque d'un équipement, délai médian, date de panne attendue, explication, courbe de risque sur 365 jours, historique |
| POST | `/predict/batch` | Risque de plusieurs équipements (jusqu'à 500) |
| GET | `/classement` | Équipements les plus susceptibles de tomber en panne sur une période (`horizon`, ou `debut` / `fin`), filtres `famille`, `zone`, `par_famille`, `seulement_a_risque` |
| GET | `/calendrier?mois=2026-03` | Équipements attendus en panne jour par jour dans le mois |
| GET | `/forecast?horizon=30&par=zone` | Nombre attendu d'équipements en panne par zone, famille ou fonction |
| GET | `/forecast/courbe` | Équipements attendus en panne mois par mois sur l'année |
| GET | `/forecast/zones-mois` | Tableau zone × mois des pannes attendues |
| GET | `/forecast/validation` | Prévu contre réel sur la période de test |

Exemple :
```bash
curl "http://localhost:8000/classement?debut=2026-04-01&fin=2026-04-30&n=20"
```

## Fichiers
| Fichier | Rôle |
|---|---|
| `main.py` | Application FastAPI : routes, validation des paramètres, CORS pour le front |
| `service.py` | Calculs : chargement, courbes de survie, classement, calendrier, prévisions |
| `schemas.py` | Formats des réponses (Pydantic) |
| `tests/test_api.py` | 19 tests (`pytest api/tests -q`) |

## Règles de calcul
- **Risque sur une période** [début, fin] = probabilité que la prochaine panne tombe dans la période = `S(début − 1) − S(fin)`.
- **À risque** = parmi les 10 % les plus risqués du parc (ou de sa famille avec `par_famille=true`).
- **Date de panne attendue** = date de référence + délai médian (jour où le risque atteint 50 %) ; vide si 50 % n'est pas atteint en 365 jours.
