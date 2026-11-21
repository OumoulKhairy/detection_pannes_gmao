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
│   └── 03_interpretability.ipynb        # (à venir)
├── settings/params.py                   # tous les paramètres
├── src/
│   ├── data/                            # chargement (make_dataset.py), nettoyage (preprocess.py)
│   ├── features/build.py                # variables au jour, cible de survie, découpage, Kaplan-Meier
│   ├── models/                          # data, pipelines (catalogue), evaluate, train (MLflow), optimize (Optuna)
│   └── utils/                           # logger, graphiques
├── scripts/train.py                     # pipeline d'entraînement complet en ligne de commande
├── tests/unit/                          # tests pytest (CI : .github/workflows/ci.yml)
├── Makefile                             # make test | train | mlflow-ui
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
python -m pytest tests -q
```

Synthèse de la comparaison des 4 agents et du modèle final : `reports/rapport_combinaison.md`.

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
