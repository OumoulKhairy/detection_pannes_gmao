# Méthode, étape par étape

Ce document explique **pourquoi** chaque étape existe et **ce qu'elle décide**. Les chiffres de volume des données Senelec n'y figurent pas ; seuls les résultats du modèle sont donnés.

---

## 0. Vocabulaire

| Terme | Sens dans le projet |
|---|---|
| **OT** | Ordre de travail de la GMAO (une intervention) |
| **Panne** | Un OT de type correctif (`CORR`) |
| **Date de coupure** `d` | La date à laquelle on « se place » pour prédire (dernier jour de chaque mois) |
| **Horizon** `h` | Nombre de jours après `d` sur lesquels on regarde le risque |
| **Durée** | Nombre de jours entre `d` et la prochaine panne |
| **Censure** | La prochaine panne n'est pas encore arrivée à la fin des données : on sait seulement que la durée est *au moins* égale au suivi |
| **S(h)** | Probabilité de **ne pas** tomber en panne pendant `h` jours ; le risque vaut `1 − S(h)` |
| **Délai médian** | Premier jour où le risque atteint 50 % ; date de panne attendue = `d` + délai médian |

---

## 1. Pourquoi une approche de survie ?

Une classification « panne dans 30 jours : oui / non » obligerait à fixer `h` à l'avance et à jeter les équipements dont on ne connaît pas encore la suite.
Un modèle de survie apprend toute la courbe `S(h)` pour `h` = 1 à 365 jours. Avec **un seul modèle** on obtient :
- le risque pour **n'importe quel horizon** ;
- le **délai médian** (date de panne attendue) ;
- la **prévision** du nombre de pannes (somme des probabilités).

## 2. Exploration (`01_01` → `01_03`)

- **Univarié** : chaque colonne seule (valeurs manquantes, modalités, distributions) ; les colonnes vides ou redondantes sont écartées.
- **Bivarié** : chaque colonne face au type d'OT (correctif ou non).
- **V de Cramér** : liens entre variables qualitatives. Description seulement : un lien avec le type d'OT ne prouve pas qu'une variable prédit une panne *future*.

## 3. Feature engineering (`01_04`)

Une ligne du dataset = **un équipement à une fin de mois**. Ses variables ne sont calculées qu'avec les OT **réalisés et déjà saisis** à cette date (`date_connue ≤ d`) : un OT saisi en retard n'est compté qu'à partir de sa saisie, comme dans la réalité.

### Les 13 groupes de variables et leur hypothèse métier

| Groupe | Variables | Hypothèse |
|---|---|---|
| Historique | `n_corr_7j` … `n_corr_total`, `a_deja_eu_panne` | un équipement qui tombe souvent en panne retombe |
| Récence | `jours_depuis_corr`, `ecart_moyen_corr` | une panne récente ou un rythme serré augmente le risque |
| Décroissance | `decay_90`, `decay_180`, `decay_365` | une panne d'hier pèse plus qu'une panne d'il y a dix mois |
| Régularité | `retard_relatif` | un équipement en retard sur son rythme habituel est à risque |
| Activité | `jours_depuis_dernier_ot` | un équipement suivi de près est surveillé |
| Préventif | `jours_depuis_prev`, `n_prev_365j`, `n_prev_total` | l'entretien réduit les pannes (ou signale un équipement important) |
| Coût | `log_cout_365j` | des pannes coûteuses sont graves et se répètent |
| Voisinage | `parent_corr_90j`, `freres_corr_30j` | des pannes sur le parent ou les frères annoncent une panne |
| Taux par catégorie | `taux_famille_fonction_90j` | les équipements de même famille et même unité traversent des périodes à risque |
| Famille | `familleEquipement` | la nature de l'équipement fixe son niveau de risque |
| Fonction | `fonction` | l'unité (et son réseau) fixe le niveau de risque |
| Contexte | `anciennete_jours`, `mois` | ancienneté et saison |
| Historique visible | `jours_historique` | en 2019, les compteurs sont incomplets |

**Décroissance** : chaque panne passée compte pour `exp(−âge / w)` (w = 90, 180 ou 365 jours). Une panne d'hier vaut presque 1, une panne d'il y a un an presque 0.

### Preuves anti-fuite
1. **Recalcul à la main** de quelques lignes, comparé au calcul automatique.
2. **Invariance au futur** : on supprime tous les OT postérieurs à `d` ; les variables à `d` ne doivent pas changer.
3. **Contrôle de la cible** : la durée calculée correspond bien à la prochaine panne réelle.

## 4. Découpage dans le temps (`01_05`)

| Ensemble | Dates de coupure | Rôle |
|---|---|---|
| Entraînement | janv. 2019 → oct. 2024 | apprendre ; choisir variables et réglages sur **3 fenêtres glissantes** de la fin de cette période |
| Validation | nov. 2024 → avr. 2025 | comparer les modèles |
| Test | août → déc. 2025 | évaluer **une seule fois** le modèle final |

Le suivi de chaque ensemble est coupé avant le début du suivant (on ne regarde jamais l'avenir), et rien n'est suivi pendant le trou d'extraction de juin-juillet 2025. Aucune ligne n'est supprimée ni rééquilibrée.

## 5. Sélection des variables (`01_06`)

**Ablation par groupe** : on entraîne un modèle avec tous les groupes, puis sans chaque groupe tour à tour, sur 3 fenêtres × 3 graines. Un groupe est retiré s'il fait perdre moins de **0,002 de C-index** en moyenne **et** dans chaque fenêtre. La **permutation** (on mélange les colonnes d'un groupe sans réentraîner) sert de contre-vérification.

Résultat : les groupes *contexte* et *historique visible* sont retirés → **22 variables**.
Pour **Cox** seulement (modèle linéaire, sensible aux variables qui disent la même chose), la règle des **0,85** (Spearman / V de Cramér) garde, dans chaque paire trop liée, la variable au meilleur C-index univarié → **16 variables**.

## 6. Modélisation (`02`)

| Modèle | Rôle |
|---|---|
| **Kaplan-Meier** | référence : le même risque pour tous |
| **Règle métier** | référence : « plus de pannes récentes = plus de risque » |
| **Cox** | modèle statistique classique, interprétable |
| **XGBoost survie** | arbres boostés ; moyenne de 5 graines pour stabiliser |
| **Random Survival Forest** | forêt d'arbres de survie : **modèle retenu** |

- Réglages par **Optuna** sur les fenêtres glissantes.
- Toutes les expériences sont enregistrées dans **MLflow** (paramètres, métriques, modèle).
- Métriques : **C-index** (classement), **AUC dépendant du temps**, **PR-AUC**, **Brier** (précision des probabilités), **calibration** ; au seuil « top 10 % » : matrice de confusion, précision, rappel, F1, MCC.
- Intervalles de confiance par **bootstrap par équipement**.

Le notebook enregistre le **prédicteur** (`models/predicteur_pannes.pkl`) : modèle + préparation + seuils + explications. C'est le seul objet utilisé par l'API.

## 7. Interprétabilité (`03`)

- **Contributions** de chaque variable au risque d'un équipement : SHAP pour XGBoost, **occlusion** pour la forêt (on remplace une variable par sa valeur typique et on mesure la baisse du risque).
- Importance moyenne par variable et par groupe, stabilité dans le temps.
- Profils des vrais positifs, faux positifs, faux négatifs.
- Chaque alerte est traduite en phrase (ex. « 3 pannes ces 90 derniers jours ; dernière panne il y a 12 jours »).

## 8. Forecasting (`04`)

Deux approches complémentaires :
- **A. À partir du modèle de survie** : nombre attendu d'équipements en panne dans `h` jours = `Σ P(T ≤ h)`. Donne aussi la répartition par zone, par famille et par mois.
- **B. Série temporelle** du nombre de pannes par mois : SARIMA (1,1,1)(0,1,1)₁₂, comparé au naïf saisonnier et au lissage exponentiel. Les mois incomplets (saisies en retard) et le trou d'extraction sont traités comme **manquants**, pas comme des zéros.

Sur la période de test, la prévision A s'écarte de **−5,6 %** du nombre réellement observé.

## 9. Mise en service

- **API FastAPI** : charge le prédicteur et les OT, calcule les courbes de survie de tout le parc à la date de référence, puis répond aux requêtes (voir [api/README.md](../api/README.md)).
- **Front React** : classement par période, calendrier des pannes, fiche équipement, prévision par zone et par mois (voir [front/README.md](../front/README.md)).
