# Audit du pipeline actuel (état au commit `ad141ed`)

Parcours audité : chargement → étude du dataset → prétraitement → choix des variables → feature engineering →
découpage → modèles → optimisation. Résultat de référence à battre : **vote (régression logistique + forêt + LightGBM)**,
à 30 jours, équipements du réseau : F1 test 0,230 / AUC test 0,777 / PR-AUC 0,162 / rappel du top 10 % : 41 %.
(La forêt optimisée : F1 test 0,239, AUC 0,786.) Données : 176 047 OT, 25 colonnes, 2019-2025.

## Ce qui est bien fait (à conserver)

| Étape | Point fort |
|---|---|
| Fuite de données | Une panne est datée par sa réalisation, mais n'est « visible » qu'à sa date de saisie (`date_connue`). Cinq contrôles automatiques anti-fuite dans `01_02`. |
| Découpage | Temporel (on prédit l'avenir), fin d'observation propre à chaque ensemble, trou d'extraction juin-juillet 2025 exclu. |
| Périmètre | Les codes qui ne sont pas des équipements (localités, groupes, véhicules) sont identifiés et exclus de l'évaluation. |
| Traçabilité | Paramètres centralisés (`settings/params.py`), graine fixée, fonctions dans `src/`, MLflow, tests, résultats identiques notebook / script. |
| Évaluation | Entraînement seul équilibré, validation et test à la vraie distribution, seuil choisi sur la validation, test jamais utilisé pour choisir. |
| Honnêteté | Variables candidates testées puis rejetées faute de gain net ; faiblesses par famille mesurées et documentées. |

## Failles et pistes, par étape

### 1. Chargement du dataset (`src/data/make_dataset.py`)
- `pd.read_excel` sans `dtype` : `codeEquipement`, `zone` et `intervention` restent de type `object` (types mélangés,
  par exemple la zone `1000` numérique à côté de `DAKAR`) ; les dates arrivent en texte ; `numeroPlan` et `SOURCE` en `float`.
  La conversion est faite plus tard, de façon partielle (`uniformiser`).
- Aucun contrôle de schéma à la lecture (colonnes attendues, types, plages de valeurs). Un export différent passerait sans alerte.
- Lecture Excel lente à chaque exécution ; pas de cache Parquet des données brutes typées.

### 2. Étude du dataset (`01_01_exploration_donnees.ipynb`)
- L'analyse univariée et bivariée a surtout été faite **sur les variables construites**, pas assez sur les colonnes brutes
  (coûts, classes d'intervention, entités, parent).
- Seuls `CORR` et `PREV` sont utilisés ; les 13 autres types d'intervention (`GARAGE`, `TRVX`, `PROJ`, `AMEL`…) sont ignorés sans analyse
  de ce qu'ils signalent.
- `classeIntervention` (7 % manquants) est écartée alors qu'elle décrit peut-être la gravité de la panne.
- Le coût (`coutMaintenance`) est écrêté à 0 sans étude des valeurs négatives ni des valeurs extrêmes.

### 3. Prétraitement (`src/data/preprocess.py`)
- Conversions de types incomplètes et tardives (voir 1) ; `astype(str)` sur `codeEquipement` fait de `"nan"` un code possible.
- `nettoyer_texte` passe par `astype(str)` puis `where` : fonctionnel mais fragile avec les nouveaux types `string` de pandas.
- Les doublons sont traités sur `codeOT` seulement ; pas de recherche de quasi-doublons (même équipement, même jour, même type).
- Pas de contrôle de cohérence des dates (réalisation avant la création, dates aberrantes autres que hors période).
- `date_connue` = max(réalisation, saisie) : bon principe, mais la saisie en masse (juillet et septembre 2024) crée des « vagues »
  de visibilité artificielles dont l'effet sur les variables n'est pas mesuré.

### 4. Choix des variables et feature engineering (`src/features/build.py`)
- Trois familles seulement : comptes de pannes (7/30/90/365 j, total), récence/rythme, coût 365 j, plus 3 catégorielles.
- La valeur sentinelle **3 000** pour « jamais eu de panne » (`jours_depuis_*`, `ecart_moyen_corr`) mélange deux sens
  (« jamais » et « très longtemps ») : mauvaise pour les modèles linéaires et le réseau de neurones ; une valeur manquante
  + un indicateur serait plus propre.
- Pas de variable de **tendance** (pannes qui s'accélèrent), de **décroissance exponentielle** de l'historique, de **régularité**
  (écart-type des écarts), de **saisonnalité propre à l'équipement**, ni de **type de la dernière panne**.
- `familleEquipement` (246 modalités), `fonction` (113) et `zone` (jusqu'à 34) sont codées en entiers pour les arbres : l'ordre n'a
  aucun sens ; pas de regroupement des modalités rares, pas d'encodage par taux de panne passé (à faire sans fuite).
- `parent_corr_90j` : le parent est dans le fichier pour 44 % des OT seulement ; `Alimente_par` (91 % vide) est écartée.
  Aucune variable de voisinage réseau fiable.
- Sélection des variables par corrélation de Spearman sur un échantillon : l'effet des **groupes** de variables n'est pas mesuré
  (ablation), ni leur stabilité entre périodes.
- 4 variables candidates testées une seule fois, sur un seul modèle, avec des gains de sens opposés entre validation et test.

### 5. Découpage (`01_02_splitting.ipynb`, `build.construire_ensembles`)
- Validation : seulement **6 dates de coupure** ; test : **4 dates** (122 jours de suivi maximum). Peu de dates = résultats bruités
  et dépendants de la saison. Aucun intervalle de confiance.
- Un seul découpage (un seul test) : pas de **rétro-test glissant** (plusieurs plis temporels) pour juger la robustesse.
- Dates de coupure mensuelles uniquement ; fenêtres de suivi de 365 jours qui se chevauchent entre lignes d'un même équipement.
- Les lignes dont l'issue à 30 jours est inconnue sont retirées (biais léger en fin de période).
- Dérive entre périodes (zones, familles, 18 % d'équipements nouveaux dans le test) mesurée mais **non traitée**.
- `train_equilibre.parquet` est équilibré sur « panne dans 365 j » alors que la modélisation équilibre sur « panne dans 30 j » :
  fichier devenu incohérent, non utilisé.

### 6. Modèles (`src/models/`)
- Choix « survie » du projet (délai jusqu'à la prochaine panne, censure) **abandonné** en modélisation au profit d'une classification
  à 30 jours : on ne répond plus à « quand ? » ni à un horizon libre. Un seul horizon évalué.
- Sous-échantillonnage de l'entraînement à 60 000 lignes sur 800 000 : on jette 92 % des lignes sans panne. Pondération des classes,
  ou entraînement sur tout avec calibration, non comparés.
- Les probabilités ne sont **pas calibrées** (entraînement 50/50 → seuil de 0,76) : aucune courbe de calibration, aucun Brier.
- Les cinq premiers modèles sont séparés de 0,005 de F1 : **aucune mesure d'incertitude** (bootstrap, répétition sur plusieurs
  graines) ; le « meilleur » est dans le bruit.
- Métrique de choix : F1 au meilleur seuil, optimisé sur la validation elle-même (optimiste). Pas de métrique orientée usage
  (rappel dans les N équipements surveillés, coût d'une fausse alerte).
- Rappel par famille très inégal (`POSTE_HTA/BT` 4 %, `TRANSFO_HTA/BT` 3 %) : aucune action corrective (poids, modèle par famille).
- Pas d'importance des variables ni d'explication (prévu en `03_interpretability`).

### 7. Optimisation
- Optuna sur la **validation** (6 dates) : le meilleur réglage colle à cette période ; pas de validation croisée temporelle.
- Une seule famille réglée (forêt) ; gain nul (0,218 → 0,218). Les espaces de recherche n'incluent ni le déséquilibre ni les
  variables retenues.
- Pas de réglage conjoint (variables + modèle + seuil).

## Hypothèses à tester en priorité (par ordre de gain probable)
1. Meilleur encodage des catégories et des « jamais » ; nouvelles variables de tendance, décroissance et régularité.
2. Entraînement sur toutes les lignes avec pondération + calibration, au lieu du sous-échantillonnage.
3. Rétro-test glissant et intervalles de confiance pour décider entre modèles qui se ressemblent.
4. Retour à la **survie** (ou classification à plusieurs horizons) pour répondre à « dans combien de jours ? ».
5. Traitement des familles où le rappel est quasi nul (poids, modèles dédiés).
