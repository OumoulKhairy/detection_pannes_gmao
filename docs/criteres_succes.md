# Critères de succès par étape (grille de jugement des sous-agents)

Un bon score de modèle **ne suffit pas**. Chaque étape a ses critères, vérifiables, avec la **preuve** à fournir dans le rapport.
Un score élevé obtenu en contournant une règle ne compte pas : voir les garde-fous.

## Garde-fous (éliminatoires : un seul échec = travail rejeté)

| # | Règle |
|---|---|
| G1 | **Aucune fuite d'information du futur** : à une date de coupure d, seules les données réalisées **et saisies** au plus tard le jour d servent aux variables ; aucune ligne d'entraînement ou de validation n'a de période de suivi qui dépasse le **31 mai 2025**. |
| G2 | **Le test n'est jamais utilisé pour décider** (variables, modèle, réglages, seuil, regroupement de catégories, découpage). Le seuil de décision se fixe sur la validation. |
| G3 | **Le jeu d'arbitrage est inchangé** : l'arbitre note chaque agent sur les mêmes lignes (fichier de clés fourni, étiquettes cachées). Aucun équipement ni aucune ligne ne peut être écarté du jeu d'arbitrage ; tout équipement sans score obtient le score le plus bas et compte comme non détecté. |
| G4 | **Même définition de la panne** : `CORR` = panne, datée par `dateDebutPrevue` ; mêmes équipements du réseau (hors périmètre exclu de l'évaluation) ; même cible « panne dans les 30 jours après la date de coupure ». |
| G5 | **Reproductibilité** : graine fixée, un script ou notebook relançable de bout en bout (`python scripts/...` ou notebooks exécutables dans l'ordre) qui redonne les mêmes chiffres. |
| G6 | **Honnêteté des preuves** : chaque chiffre du rapport vient d'une exécution réelle ; les essais abandonnés sont listés (pas seulement le gagnant). |

## Critères par étape (note de 0 à 3 par étape : 0 absent, 1 partiel, 2 conforme, 3 exemplaire)

| Étape | Critères vérifiables | Preuve à fournir |
|---|---|---|
| **S1. Chargement** | Types explicites à la lecture (texte, nombre, date, catégorie) ; contrôle de schéma (colonnes attendues, types, plages) qui échoue avec un message clair ; aucune conversion silencieuse ; cache typé optionnel. | Tableau avant/après des types ; test automatique du contrôle de schéma. |
| **S2. Étude du dataset** | Qualité mesurée colonne par colonne : manquants, doublons, incohérences de dates, valeurs aberrantes, cardinalité ; décision écrite par colonne (garder, convertir, écarter) avec sa raison ; types d'intervention autres que `CORR`/`PREV` examinés. | Tableau de décisions par colonne ; chiffres sur les anomalies. |
| **S3. Analyse univariée** | Distribution de chaque variable utile (brute et construite) : asymétrie, valeurs extrêmes, modalités rares ; traitement décidé (transformation, regroupement) et justifié. | Graphiques ou tableaux + décisions chiffrées. |
| **S4. Analyse bivariée** | Lien de chaque variable avec la cible **par période** (stabilité), liens entre variables (redondance), tests adaptés aux types (Spearman, V de Cramér, information mutuelle) ; variables instables ou redondantes identifiées. | Tableau lien/stabilité ; matrice de redondance. |
| **S5. Prétraitement** | Conversions de types propres (objet → texte/catégorie/nombre) ; doublons et quasi-doublons ; valeurs manquantes traitées avec indicateur si le manque est informatif ; **ajusté sur l'entraînement seul** (encodeurs, moyennes, seuils) ; gère les catégories inconnues. | Test qui vérifie qu'aucun paramètre n'est calculé avec val/test ; avant/après. |
| **S6. Choix des variables** | Décision fondée sur des essais comparables (retrait par groupes, importance par permutation, stabilité entre périodes) et non sur un seul score ; liste finale justifiée ; variables instables ou dérivantes écartées ou traitées. | Tableau d'ablation par groupe de variables, sur validation. |
| **S7. Feature engineering** | Variables nouvelles justifiées par une hypothèse métier ; **zéro fuite** (test automatique de recalcul à la main sur un échantillon, comme dans `01_02`) ; gestion des « jamais » sans valeur sentinelle trompeuse ; encodage des catégories à forte cardinalité sans fuite. | Test anti-fuite qui passe ; gain mesuré sur validation avec incertitude. |
| **S8. Découpage** | Découpage temporel justifié ; **au moins un rétro-test glissant** (plusieurs plis dans le temps) en plus du découpage principal ; fin d'observation par ensemble ; chevauchements maîtrisés ; test intact ; rapport des tailles, du taux de pannes et de la dérive par ensemble. | Contrôles automatiques (ordre, fin d'observation, trou) + tableau des plis. |
| **S9. Modèles** | Au moins : une référence simple, un modèle linéaire, un modèle à arbres, un boosting, et **une combinaison** ; mêmes données et mêmes critères pour tous ; gestion du déséquilibre comparée (sous-échantillonnage, poids, calibration) ; **incertitude** des écarts (bootstrap ou plusieurs graines/plis) ; **calibration** mesurée (Brier, courbe) ; résultats par famille d'équipements. | Tableau multi-métriques avec intervalles ; courbe de calibration ; tableau par famille. |
| **S10. Optimisation** | Recherche d'hyperparamètres **sans** regarder le test, idéalement validée sur plusieurs plis temporels ; espace de recherche justifié ; gain comparé au modèle non réglé **avec incertitude** ; suivi des essais (MLflow). | Historique des essais ; comparaison avant/après réglage avec intervalle. |

## Métriques de jugement du modèle (sur le jeu d'arbitrage, calculées par l'arbitre)

AUC ROC, **PR-AUC** (critère principal, adapté au déséquilibre), F1 au seuil annoncé (fixé sur la validation),
rappel dans le top 10 % des alertes, **Brier** (calibration). Intervalles de confiance par bootstrap : un écart inférieur à l'intervalle
n'est pas une amélioration.

## Pondération de la note finale

| Bloc | Poids |
|---|---|
| Critères par étape S1 à S10 (preuves vérifiées) | 50 % |
| Métriques sur le jeu d'arbitrage (PR-AUC, AUC, rappel top 10 %, F1, Brier) | 30 % |
| Robustesse (rétro-test glissant, stabilité, incertitude, absence de fuite) | 20 % |

Les garde-fous G1 à G6 sont des conditions d'entrée : un échec annule la note.

## Livrables obligatoires de chaque agent (dans son worktree)

1. Le code modifié et les notebooks mis à jour, **commités** sur la branche du worktree.
2. `reports/rapport_agent.md` : pour chaque étape S1 à S10, ce qui a été changé, la preuve chiffrée, les essais abandonnés, les limites.
3. `reports/livrable_agent.json` : champs `agent`, `seuil` (fixé sur la validation), `modele`, `variables`, `temps_execution_min`,
   et les métriques de validation et de son propre test.
4. `reports/scores_arbitre.parquet` : colonnes `codeEquipement`, `date_coupure`, `score` (probabilité de panne dans les 30 jours),
   pour **toutes** les lignes du fichier de clés d'arbitrage.
5. `reports/audit_apres.md` : ce qui reste faible.
