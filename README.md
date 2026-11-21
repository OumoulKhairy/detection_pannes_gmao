# Détection de pannes avec la GMAO

**Question :** pour chaque équipement du réseau, à une date donnée :
- est-il **à risque de panne** (intervention corrective `CORR`) dans les **h prochains jours**, h étant choisi librement (10, 34, 90 jours…) ?
- **dans combien de jours** la prochaine panne est-elle attendue ?

On y répond avec une **approche de survie** : la cible est le délai jusqu'à la prochaine panne.

## Organisation

```
detection_pannes_gmao/
├── data/
│   ├── raw/FaitOT.xlsx                  # export GMAO brut (non versionné)
│   └── processed/                       # train / val / test en Parquet (non versionnés)
├── notebooks/
│   ├── 01_01_exploration_donnees.ipynb  # exploration et feature engineering
│   ├── 01_02_splitting.ipynb            # variables, cible, découpage temporel, répartition, sauvegarde
│   ├── 02_modeling.ipynb                # comparaison de 12 modèles, Optuna, MLflow, champion
│   ├── 03_features_selection_v2.ipynb   # variables v2 et sélection
│   └── 03_interpretability.ipynb        # SHAP, permutation, familles, alertes expliquées, stabilité
├── settings/params.py                   # tous les paramètres
├── src/
│   ├── data/                            # chargement (make_dataset.py), nettoyage (preprocess.py)
│   ├── features/build.py                # variables au jour, cible de survie, découpage, Kaplan-Meier
│   ├── models/                          # jeux, selection, final (ModeleFinal), interpret, incertitude ; v1 : pipelines, train, optimize
│   ├── api/                             # API FastAPI : /predict/export, /predict, /top, /health, /model/info
│   ├── features/en_ligne.py             # export brut -> variables à une date (API et scripts/09_predire.py)
│   └── utils/                           # logger, graphiques
├── scripts/                             # 01 à 08 : pipeline v2 ; train.py : pipeline historique
├── dvc.yaml                             # pipeline v2 en étapes DVC (dvc repro)
├── Dockerfile, docker-compose.yml       # API conteneurisée (modèle et données montés en volumes)
├── requirements-api.txt, .env.example   # dépendances et réglages de l'API
├── tests/unit/                          # tests pytest (CI : .github/workflows/ci.yml)
├── Makefile                             # make test | pipeline | api | docker | repro | mlflow-ui
├── models/                              # modèle champion (joblib), non versionné
├── mlflow.db, mlruns/                   # suivi des expériences MLflow (non versionnés)
├── reports/                             # rapports HTML des notebooks exécutés (non versionnés)
└── requirements.txt
```

Les fonctions sont écrites une seule fois dans `src/` ; les notebooks les importent.

## Installation

```
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1          (Windows)
python -m pip install -r requirements.txt
```

Placer `FaitOT.xlsx` dans `data/raw/`, puis exécuter les notebooks dans l'ordre (`01_01`, puis `01_02`).

## Règles du projet (validées avec l'encadrant)

- Toutes les interventions `CORR` sont des pannes.
- Une panne est datée par `dateDebutPrevue` (réalisation) ; `dateCreation` est la date de saisie.
- À une date donnée, le modèle ne voit que les OT réalisés **et déjà saisis**.
- Les codes qui ne sont pas des équipements du réseau (localités, unités, groupes d'équipements, véhicules) sont exclus de l'évaluation et de la liste de risque.
- Dates de coupure : dernier jour de chaque mois. Découpage temporel : entraînement (coupures de janvier 2019 à octobre 2024, observé jusqu'au 30/11/2024), validation (novembre 2024 à avril 2025, jusqu'au 31/05/2025), test (août à novembre 2025, jusqu'au 31/12/2025).
- Suivi maximal : 365 jours ; aucun suivi pendant le trou d'extraction de juin-juillet 2025.

## Pipeline v2 (agent « features »)

Chaîne relançable de bout en bout, graine 42 (détails et preuves : `reports/rapport_agent.md`, `reports/audit_apres.md`) :

```
python scripts/01_donnees.py        # types, qualité, anomalies, univarié
python scripts/02_features.py       # 62 variables v2 + cible 30 jours -> data/processed/snapshots_v2.parquet
python scripts/03_selection.py      # stabilité, ablation par groupes, permutation, tests « jamais » et catégories
python scripts/03_selection.py --iteration2 --retraits voisinage_plus,activite
python scripts/03b_choix_variables.py
python scripts/04_modeles.py        # déséquilibre, 8 modèles avec IC, calibration, familles
python scripts/05_optuna.py         # optimisation LightGBM (MLflow)
python scripts/06_final.py          # rétro-test glissant, test personnel, scores d'arbitrage
python scripts/07_combinaison.py   # A/B des apports des autres agents, sur 5 plis
python scripts/08_final_combine.py # modèle final combiné (LightGBM 3 graines) -> models/, reports/
python scripts/09_predire.py --export <export complet> --date AAAA-MM-JJ   # classer les équipements d'un nouvel export
python -m pytest tests -q
```

Synthèse de la comparaison des 4 agents et du modèle final : `reports/rapport_combinaison.md`.

## API de prédiction

Sert le modèle final (`models/modele_final_combine.joblib`) : risque de panne à 30 jours, alerte au seuil de décision et explication en phrases.

| Route | Usage |
|---|---|
| `POST /predict/export` | **Nouvel export GMAO complet** (parquet, csv ou xlsx) : l'API type et contrôle le fichier, calcule les 62 variables à la date de coupure, classe tous les équipements du réseau. Cas d'usage principal. |
| `GET /top`, `POST /predict` | Variables déjà calculées (`data/processed/snapshots_v2.parquet`, coupures depuis `SNAPSHOTS_DEPUIS`) : plus rapide, mais limité aux dates de l'entraînement et du test. |
| `GET /health`, `GET /model/info` | État du service, seuil, dates disponibles. |

```
make api                        # http://127.0.0.1:8000/docs
curl -F "fichier=@export.parquet" -F "date_coupure=2026-01-31" -F "n=20" http://127.0.0.1:8000/predict/export
python scripts/09_predire.py --export export.parquet --date 2026-01-31 --top 50 --sortie reports/alertes.csv   # sans l'API
make docker                     # même API dans Docker (seul le dossier models/ est monté ; les données ne sont pas nécessaires)
```

Le calcul des variables à partir d'un export brut est vérifié par un test : à la date du 31/10/2025, il redonne **exactement** les variables du fichier d'entraînement, colonne par colonne (`tests/unit/test_en_ligne.py`), et l'API donne les mêmes scores par les deux chemins.

À savoir :
- **Export complet** : les variables de voisinage (même poste, même fonction, même famille) utilisent tous les équipements ; il faut tout l'historique, pas les OT d'un seul équipement.
- **Date de coupure** : fin de mois (comme à l'entraînement). L'API avertit si la date est ailleurs, ou si la dernière saisie de l'export est antérieure de plus de 31 jours.
- **Durée** : environ 12 s pour 176 000 OT ; la lecture d'un xlsx prend à elle seule près d'une minute, le parquet et le csv sont instantanés.
- **Colonnes** : les 25 colonnes de l'export GMAO (`src/data/make_dataset.py::SCHEMA`) ; sinon réponse 422 qui nomme la colonne absente.
- Limites d'usage du modèle (familles faibles, scores légèrement sous-estimés) : `notebooks/03_interpretability.ipynb`, section 8.

## Modélisation (pipeline historique)

Question : **cet équipement aura-t-il une panne dans les N prochains jours ?** (N = `HORIZON_MODELE`, 30 par défaut.)

- 12 modèles comparés (référence, régressions linéaire et logistique, arbre, forêt, Extra-Trees, boosting, réseau de neurones, **vote**, **stacking**) ; entraînement équilibré 50/50, validation et test à la vraie distribution ; seuil choisi sur la validation ; choix sur le F1 de validation, test utilisé pour confirmer.
- Optimisation des hyperparamètres avec Optuna ; chaque essai est un run MLflow imbriqué.
- Le champion est enregistré dans `models/modele_champion.joblib` (modèle + seuil + variables) et dans le registre MLflow (`gmao-panne-champion`, alias `champion`).

```
python scripts/train.py        # ou : make train
make mlflow-ui                 # puis http://127.0.0.1:5000
make test                      # tests unitaires
```
