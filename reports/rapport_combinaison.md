# Rapport de combinaison des 4 agents

Quatre agents ont refait le pipeline de bout en bout, chacun dans son worktree, avec un axe prioritaire différent
(`docs/criteres_succes.md`). Ce rapport dit ce qui a été comparé, ce qui a été retenu, et pourquoi.

## 1. Comparaison sur le jeu d'arbitrage

Jeu d'arbitrage : 123 457 lignes (équipements du réseau, coupures du 31/08 au 30/11/2025), étiquettes détenues par l'arbitre,
intervalles de confiance par bootstrap sur les équipements (200 tirages). Valeur [IC 95 %].

| | Référence (vote, avant) | données | modèles | validation | features | **Final combiné** |
|---|---|---|---|---|---|---|
| PR-AUC | 0,162 [0,146 ; 0,176] | 0,170 | 0,174 | 0,176 | 0,180 | **0,180** [0,162 ; 0,196] |
| AUC | 0,777 [0,768 ; 0,785] | 0,780 | 0,781 | 0,798 | 0,800 | **0,799** [0,792 ; 0,807] |
| F1 | 0,230 | 0,242 | 0,238 | 0,241 | 0,244 | **0,241** |
| Rappel top 10 % | 0,414 | 0,398 | 0,423 | 0,433 | 0,438 | **0,437** |
| Brier | 0,153 | 0,031 | 0,031 | 0,031 | 0,031 | **0,031** |

**Lecture honnête :**
- Le gain net par rapport à l'ancien modèle est l'**AUC** (+0,022, intervalles presque disjoints) et la **calibration** (Brier 0,153 → 0,031).
  PR-AUC et F1 progressent peu et restent dans l'incertitude.
- Les quatre agents se classent dans l'ordre features ≈ validation > modèles > données, mais les écarts entre eux
  sont **dans le bruit** (0,004 de PR-AUC pour des intervalles de ±0,016).
- Le modèle combiné **égale le meilleur agent** (features) avec un modèle beaucoup plus simple : LightGBM 3 graines
  (3,6 min de calcul) au lieu d'un stacking (125 min).

## 2. Ce qui a été retenu, par étape

| Étape | Retenu | Venant de |
|---|---|---|
| S1 Chargement | lecture typée (`string`, dates), contrôle de schéma (`SchemaError`), cache Parquet | convergent (les 4 agents) ; version de **features** |
| S2 Étude du dataset | tableau de décisions par colonne ; **saisies en masse de 2024** (50-70 % des OT hors Dakar saisis plus de 90 jours après avant 2024) ; types d'OT autres que `CORR`/`PREV` | **données** (`reports/` de son worktree) |
| S3-S4 Univarié, bivarié | stabilité par période, redondance, V de Cramér | convergent |
| S5 Prétraitement | `Pretraitement` ajusté sur l'entraînement seul, modalités rares regroupées | **features** |
| S6-S7 Variables | **62 variables en 16 groupes** : « jamais » = manquant + indicateur, décroissance, tendance, régularité, voisinage réseau (frères, poste, fonction), taux par catégorie sans fuite | **features** (recoupé par **validation** et **modèles** : +0,012 de PR-AUC sur 5 plis) |
| S6 (essai) | `n_depan_*`, `jours_depuis_depan`, `part_depan_365j`, `avant_rattrapage` (agent données) : **écartées**, PR-AUC −0,0009, meilleures sur 1 pli sur 5 (`reports/tables/combinaison_decision.md`) | **données** (testé ici) |
| S8 Découpage | rétro-test glissant à 5 plis, suivi ≤ 31/05/2025 vérifié par assertion, test intact | convergent (**validation**, **features**) |
| S9 Modèles | **LightGBM** : les boostings, le vote et le stacking sont indiscernables ; entraînement avec un échantillon de lignes sans panne + **correction du prior** (probabilités calibrées) ; **moyenne de 3 graines** (+0,003 de PR-AUC) | **validation** (3 graines), **modèles** et **features** (calibration) |
| S10 Optimisation | gain d'Optuna nul ou minime chez les quatre (au plus +0,003 de PR-AUC) et négatif sur le pli principal chez `modèles` : **réglages par défaut conservés** | convergent |

## 3. Modèle final

`scripts/08_final_combine.py` : LightGBM, 3 graines (42-44), 62 variables, 25 % des lignes sans panne, probabilités ramenées à la
prévalence réelle, seuil de décision fixé sur la validation (F1 maximal), réentraînement sur train + validation (règle fixée à l'avance).
Objet : `src/models/final.py::ModeleFinal` ; fichier `models/modele_final_combine.joblib` (non versionné).

| Ensemble | PR-AUC | AUC | F1 | Rappel top 10 % | Brier |
|---|---|---|---|---|---|
| Validation (5e pli) | 0,166 | 0,805 | 0,222 | 0,416 | 0,029 |
| Test personnel (train seul) | 0,172 | 0,792 | 0,235 | 0,427 | 0,031 |
| Test personnel (train + val) | 0,180 | 0,799 | 0,241 | 0,437 | 0,031 |

## 4. Limites (communes aux quatre agents)

- **Plafond de signal** : avec des données d'ordres de travail seules, PR-AUC ≈ 0,17 pour 3,4 % de pannes.
- **Familles faibles** : `POSTE_HTA/BT`, `TRANSFO_HTA/BT`, `LIGNE_HTA` ont un rappel presque nul (voir `final_par_famille_test.md`).
- **Équipements nouveaux** : AUC ≈ 0,70 contre 0,80 pour les équipements déjà connus.
- **Trou d'extraction (juin-juillet 2025)** : sous-estime les variables d'historique des coupures d'août et septembre ; non corrigé.
- **Un seul pli post-rattrapage** (2024) : l'effet du régime de saisie est mesurable seulement sur le dernier pli.
- **Survie non intégrée** : le modèle répond à « panne dans 30 jours ? », pas à « dans combien de jours ? ». L'agent validation a montré
  qu'un modèle à plusieurs horizons égale le modèle direct : piste pour la suite.
- **Notebooks historiques** (`01_01`, `01_02`, `02_modeling`) et `scripts/train.py` décrivent l'ancien pipeline ; le pipeline v2 est dans
  `scripts/01_donnees.py` à `scripts/08_final_combine.py`.
