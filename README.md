# Détection de pannes avec la GMAO

> Prévoir **quels équipements du réseau électrique vont tomber en panne, et quand**, à partir de l'historique des ordres de travail (OT) de la GMAO.

![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![scikit-survival](https://img.shields.io/badge/scikit--survival-Random%20Survival%20Forest-F7931E)
![MLflow](https://img.shields.io/badge/MLflow-suivi%20des%20expériences-0194E2?logo=mlflow&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-API-009688?logo=fastapi&logoColor=white)
![React](https://img.shields.io/badge/React-front-61DAFB?logo=react&logoColor=black)

Projet de stage (Senelec) — Master 2 Génie Logiciel et Systèmes d'Information, ESP / UCAD.

---

## Sommaire
1. [Le problème](#1-le-problème)
2. [La réponse en une phrase](#2-la-réponse-en-une-phrase)
3. [Résultats](#3-résultats)
4. [Démarche](#4-démarche)
5. [Architecture](#5-architecture)
6. [Organisation du dépôt](#6-organisation-du-dépôt)
7. [Installation](#7-installation)
8. [Utilisation](#8-utilisation)
9. [La plateforme](#9-la-plateforme)
10. [Données et confidentialité](#10-données-et-confidentialité)
11. [Limites et suite](#11-limites-et-suite)

---

## 1. Le problème

Les équipes de maintenance interviennent surtout **après** les pannes (OT correctifs). La GMAO garde pourtant tout l'historique : pannes, préventifs, dates, familles d'équipements, zones.

**Question posée** — pour chaque équipement, à une date donnée :
- quel est son **risque de panne dans les h prochains jours** (h libre, de 1 à 365) ?
- **dans combien de jours** sa prochaine panne est-elle attendue ?
- combien d'équipements tomberont en panne **par zone et par mois** dans l'année qui vient ?

## 2. La réponse en une phrase

Un **modèle de survie** (Random Survival Forest) apprend, à partir du passé de chaque équipement, la courbe de probabilité de sa prochaine panne jour par jour ; une **API FastAPI** sert ces prévisions et une **interface React** les affiche sous forme de classement, de calendrier et de prévisions par zone.

## 3. Résultats

Évaluation sur la période de test (août 2025 → janvier 2026), jamais vue pendant la construction du modèle.

| Mesure | Valeur | Ce que ça veut dire |
|---|---|---|
| **C-index** | **0,783** [0,776 ; 0,790] | sur 100 paires d'équipements, le modèle classe le plus risqué en premier environ 78 fois (0,5 = hasard) |
| **Précision à 30 jours** (top 10 %) | **14,9 %** | parmi les équipements alertés, 1 sur 7 tombe en panne dans les 30 jours (contre 3 % au hasard : ≈ 5 fois mieux) |
| **Rappel à 30 jours** (top 10 %) | **43,8 %** | en surveillant 10 % du parc, on couvre 44 % des pannes |
| **Calibration à 30 jours** | 3,29 % prédits / 3,21 % observés | les probabilités annoncées correspondent à la réalité |
| **Prévision du nombre de pannes** | écart de −5,6 % | nombre d'équipements en panne prévu contre observé, sur 5 mois de test |

Amélioration par rapport à la première version (v1, XGBoost, 12 variables) : C-index 0,757 → **0,783**, rappel 38,0 % → **43,8 %**.

## 4. Démarche

```mermaid
flowchart LR
    A[Export GMAO<br/>FaitOT.xlsx] --> B[01_01 → 01_03<br/>Exploration]
    B --> C[01_04<br/>Feature engineering<br/>25 variables + anti-fuite]
    C --> D[01_05<br/>Découpage<br/>dans le temps]
    D --> E[01_06<br/>Sélection<br/>par ablation]
    E --> F[02<br/>Modélisation<br/>5 modèles comparés]
    F --> G[03<br/>Interprétabilité]
    F --> H[04<br/>Forecasting]
    F --> I[(predicteur_pannes.pkl)]
    I --> J[API FastAPI]
    J --> K[Front React]
```

| Étape | Ce qu'on fait | Point clé |
|---|---|---|
| **Cible** | Délai jusqu'à la prochaine panne + panne observée ou non | Approche de **survie** : gère les équipements encore sans panne à la fin des données (censure) |
| **Dataset** | Une ligne = un équipement à une fin de mois (2019 → 2025) | Le modèle ne voit que les OT **réalisés et déjà saisis** à cette date (pas de fuite du futur) |
| **Variables** | 25 candidates en 13 groupes, chacune avec une hypothèse métier | Historique, récence, décroissance, régularité, préventif, coût, voisinage, famille… |
| **Anti-fuite** | Recalcul à la main, test d'invariance au futur, contrôle de la cible | Prouvé dans `01_04` |
| **Découpage** | Entraînement / validation / test **dans l'ordre du temps** | Le test n'est utilisé qu'une seule fois |
| **Sélection** | Ablation par groupe sur 3 fenêtres glissantes, confirmée par permutation | 22 variables gardées (16 pour Cox) |
| **Modèles** | Kaplan-Meier, règle métier, Cox, XGBoost survie, Random Survival Forest | Réglages par Optuna, suivi dans **MLflow** |
| **Interprétation** | SHAP / occlusion, profils des alertes justes et fausses | Chaque alerte est expliquée en phrases |
| **Forecasting** | Somme des probabilités (survie) et SARIMA (pannes par mois) | Courbe des pannes attendues sur les 12 mois après les données |

Le détail, étape par étape, est dans **[docs/methode.md](docs/methode.md)** ; chaque décision et qui l'a prise est dans **[docs/decisions.md](docs/decisions.md)**.

## 5. Architecture

```mermaid
flowchart LR
    subgraph Entraînement [Entraînement — notebooks]
        N[notebooks 01 → 04] --> P[(models/<br/>predicteur_pannes.pkl)]
        N --> M[(MLflow<br/>expériences)]
    end
    subgraph Service [Service]
        P --> API[API FastAPI<br/>localhost:8000]
        O[(FaitOT.xlsx)] --> API
        API --> FR[Front React<br/>localhost:5173]
    end
```

- **Les notebooks** produisent un seul objet : le prédicteur (`predicteur_pannes.pkl`), qui contient le modèle, la préparation des variables, les seuils d'alerte et les explications.
- **L'API** charge ce prédicteur et les OT au démarrage, calcule les variables de tous les équipements à la date de référence (31/01/2026), puis leurs courbes de survie sur 365 jours.
- **Le front** ne fait aucun calcul : il interroge l'API.

## 6. Organisation du dépôt

```
detection-pannes-gmao/
├── README.md                 ← cette page
├── requirements.txt          ← bibliothèques Python
├── settings/params.py        ← TOUS les paramètres (dates, variables, seuils, chemins)
├── src/                      ← le code réutilisable, importé par les notebooks et l'API
│   ├── data/                 ←   chargement et nettoyage des OT
│   ├── features/             ←   variables, cible, découpage, sélection
│   ├── models/               ←   modèles de survie, métriques, Optuna, MLflow, prédicteur
│   ├── forecasting/          ←   séries mensuelles, SARIMA, courbes de prévision
│   └── utils/                ←   logger, graphiques, statistiques
├── notebooks/                ← les étapes du projet, à exécuter dans l'ordre (01_01 → 04)
├── api/                      ← API FastAPI + tests
├── front/                    ← interface React (Vite, Recharts)
├── docs/                     ← méthode détaillée, fiche des décisions
├── scripts/                  ← vérification avant chaque push
├── data/                     ← (vide sur GitHub) emplacement de FaitOT.xlsx
├── models/                   ← (vide sur GitHub) prédicteur sauvegardé
└── reports/                  ← (vide sur GitHub) rapports HTML des notebooks
```

Chaque dossier a son propre `README.md`. Règle du projet : **aucune fonction n'est écrite dans les notebooks**, tout est dans `src/`.

## 7. Installation

Prérequis : **Python 3.13**, **Node.js 20+** (pour le front), et le fichier `FaitOT.xlsx` (fourni par la Senelec, non versionné).

```bash
git clone https://github.com/<pseudo>/detection-pannes-gmao.git
cd detection-pannes-gmao

python -m venv .venv
# Windows
.\.venv\Scripts\Activate.ps1
# Linux / macOS
source .venv/bin/activate

python -m pip install -r requirements.txt
```

Placer ensuite `FaitOT.xlsx` dans `data/raw/` (voir [data/README.md](data/README.md)).

## 8. Utilisation

### 8.1 Notebooks (entraînement)
Exécuter les notebooks **dans l'ordre** : voir [notebooks/README.md](notebooks/README.md) (durées et fichiers produits).
Le notebook `02_modeling` crée `models/predicteur_pannes.pkl`, nécessaire à l'API.

### 8.2 Suivi des expériences (MLflow)
```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
```
puis ouvrir http://localhost:5000.

### 8.3 API
Depuis la racine du projet :
```bash
uvicorn api.main:app --reload
```
Documentation interactive : **http://localhost:8000/docs** — détail des routes dans [api/README.md](api/README.md).

### 8.4 Front
Dans un deuxième terminal (l'API doit tourner) :
```bash
cd front
npm install
npm run dev
```
puis ouvrir **http://localhost:5173**.

### 8.5 Tests
```bash
pytest api/tests -q
```

## 9. La plateforme

La plateforme est une **prévision dans le temps** : les données s'arrêtent au 31/01/2026, et elle prévoit les pannes des 12 mois suivants (01/02/2026 → 31/01/2027).

| Page | À quoi elle sert |
|---|---|
| **Tableau de bord** | Vue d'ensemble : équipements suivis, pannes attendues à 30 jours et à 1 an, courbe mois par mois |
| **Équipements à risque** | Pour une période choisie (ex. avril 2026), les équipements les plus susceptibles de tomber en panne, avec leur probabilité et leur date de panne attendue ; filtres famille / zone ; export Excel |
| **Calendrier des pannes** | Mois par mois, jour par jour : quels équipements sont attendus en panne ce jour-là |
| **Fiche équipement** | Risque, date de panne attendue, raisons du risque, courbe de risque sur l'année, historique des pannes et préventifs |
| **Prévision** | Pannes attendues par zone et par mois (carte de chaleur), totaux par zone / famille / fonction, et comparaison prévu / réel sur la période de test |

> La **date de panne attendue** est le jour où la probabilité de panne de l'équipement atteint 50 % : c'est une estimation, pas une certitude.

## 10. Données et confidentialité

Les données appartiennent à la **Senelec** et **ne sont jamais versionnées** :
- `data/`, `models/`, `reports/`, `mlruns/`, `mlflow.db` sont exclus par le `.gitignore` ;
- les notebooks sont poussés **sans leurs sorties** (filtre `nbstripout`) ;
- le script `scripts/verifier_avant_push.py` bloque tout fichier de données avant un push ;
- aucune capture d'écran de la plateforme n'est publiée (elles montrent des codes d'équipements réels).

Sans `FaitOT.xlsx`, le code peut être lu mais pas exécuté.

## 11. Limites et suite

**Limites**
- Les données s'arrêtent au 31/01/2026 : la plateforme prévoit à partir de cette date (une nouvelle extraction GMAO suffirait à la mettre à jour, sans réentraîner).
- Le modèle ne connaît que la GMAO : pas de données de charge, de météo ni de topologie réseau (feeders).
- Une panne = un OT correctif ; un OT mal saisi ou saisi en retard brouille l'historique.

**Suite possible**
- Ajouter le référentiel équipements et les feeders si l'encadrant les fournit.
- Conteneuriser l'API et le front (Docker).
- Réentraînement mensuel automatique, suivi dans MLflow (MLOps).

---

**Auteure :** Awa Oumoul Khaïry Sall — M2 GLSI, École Supérieure Polytechnique (UCAD), stage à la Senelec.
