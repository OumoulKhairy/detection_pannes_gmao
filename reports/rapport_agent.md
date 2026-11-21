# Rapport de l'agent « features » (feature engineering et choix des variables)

Branche `worktree-agent-a7ca2b67f573009fd`. Tous les chiffres viennent d'exécutions réelles ; les tableaux complets sont dans
`reports/tables/` (fichiers cités entre parenthèses). Pipeline relançable dans l'ordre :
`scripts/01_donnees.py`, `02_features.py`, `03_selection.py` (puis `03_selection.py --iteration2 --retraits voisinage_plus,activite`),
`03b_choix_variables.py`, `04_modeles.py`, `05_optuna.py`, `06_final.py` ; graine 42 partout ; tests : `python -m pytest tests -q` (29 passent).

## Résultat d'ensemble

Modèle final : stacking (forêt + LightGBM + XGBoost, méta-modèle logistique), 62 variables, entraînement sur 25 % des lignes sans panne
avec correction du prior, seuil de décision 0,0709 fixé sur la validation (meilleur F1). Cible inchangée : CORR dans les 30 jours.

| | PR-AUC | AUC | F1 | rappel top 10 % | Brier |
|---|---|---|---|---|---|
| Référence actuelle (test) | 0,162 | 0,777 | 0,230 | 0,41 | n.d. |
| Validation (nov. 2024 - avr. 2025), IC 95 % bootstrap par équipement | 0,1697 [0,159 ; 0,183] | 0,8094 [0,803 ; 0,816] | 0,2222 | 0,4263 | 0,0292 |
| Test personnel (31/08 - 30/11/2025), modèle entraîné sur train seul | 0,1733 [0,160 ; 0,187] | 0,7935 [0,787 ; 0,801] | 0,2366 [0,222 ; 0,249] | 0,4275 | 0,0309 |
| Test personnel, modèle réentraîné sur train + validation (celui des scores d'arbitrage) | 0,1798 [0,166 ; 0,194] | 0,8002 | 0,2435 | 0,4379 | 0,0308 |

Gain honnête : modeste. L'AUC progresse nettement (0,777 -> 0,794-0,800, intervalle qui exclut l'ancienne valeur) ; PR-AUC et F1 progressent de
quelques points, mais l'ancienne référence (0,162 ; 0,230) reste dans les intervalles de confiance du nouveau modèle : le gain en PR-AUC et F1 n'est PAS
démontré. Les jeux de test ne sont pas identiques (la référence venait d'un autre calcul de variables).
Scores d'arbitrage : `C:\Users\BachirTraore\Desktop\detection_pannes_gmao\.claude\worktrees\agent-a7ca2b67f573009fd\reports\scores_arbitre.parquet`
(123 457 lignes = toutes les clés, 0 sans score ; les clés coïncident exactement avec mes lignes du réseau, vérifié).

## S1. Chargement (`src/data/make_dataset.py`, `tests/unit/test_features_v2.py`)
- Types explicites à la lecture : textes en `string`, codes en `category`, dates en `datetime`, nombres en `float`. Avant/après : `s1_types_avant_apres.md`
  (ex. `zone` : 162 558 textes + 13 489 entiers mélangés -> catégorie texte ; `codeEquipement` : 5 entiers -> texte ; 4 colonnes de dates `str` -> `datetime`).
- `verifier_schema` : colonnes absentes, type incompatible, manquants dans les colonnes obligatoires, dates hors 2000-2030 (une date aberrante tolérée et comptée,
  rejet au-delà de 1 % du fichier). `typer` échoue si une conversion perd des valeurs (nombre ou date illisible) : plus de conversion silencieuse.
- Cache Parquet typé (`data/processed/ot_type.parquet`, lecture 62 s -> quelques secondes).
- Preuve : 3 tests (types attendus, échec « colonnes absentes / codeEquipement manquant / coût non numérique / date illisible » avec message clair).
- Limite : le Parquet ne garantit pas le type `string` pandas ; le test de schéma ne couvre pas un changement de sens d'une colonne.

## S2. Étude du dataset (`scripts/01_donnees.py` ; `s2_*.md`)
- Tableau de décision par colonne (garder / convertir / écarter + raison) : `s2_decisions_par_colonne.md`. Anomalies mesurées : 756 `codeOT` dupliqués,
  15 324 lignes quasi-doublons dont 12 501 à coût nul (conservées : plusieurs OT distincts le même jour sont plausibles), 4 dates de fin avant le début,
  9 832 OT saisis plus de 365 jours après la réalisation, 9 234 OT après 2025-12-31 et 2 184 avant 2019 (hors période), coût nul 60 816, 12 coûts > 100 M.
- Saisies en masse repérées (29/07/2024 : 10 898 OT ; septembre 2024 : plusieurs milliers) : l'effet est déjà traité par `date_connue`.
- Autres types d'intervention examinés (`s2_types_intervention.md`) : une panne dans les 30 jours est 9,7 fois plus fréquente si l'équipement a eu un TRVX sur 365 jours
  (22,7 % contre 2,35 %), 12 fois pour MCC, 11 pour RECOND ; mais ces types sont rares (< 1 % des OT). GARAGE (5 % des OT) n'a aucun lien (rapport 1,06). Utilisés comme variables `n_autres_365j`, `jours_depuis_autre`.
- Limite : les rapports ci-dessus sont mesurés sur 6 coupures (mai-oct 2024) seulement.

## S3. Univarié (`s3_univarie_variables.md`)
Pour chaque variable construite : manquants, % de zéros, médiane, p99, max, asymétrie, traitement. Décisions : log1p dans le prétraitement linéaire pour les variables
d'asymétrie > 2 (appris sur le train) ; regroupement des modalités rares (< 300 lignes d'entraînement) des catégories (famille : 220 modalités, fonction : 84) ; manquant = modalité propre.
Limite : pas de graphiques, uniquement des tableaux.

## S4. Bivarié et stabilité (`stabilite_variables.md`, `s4_*.md`)
- AUC univarié de chaque variable par année (2021, 2022, 2023, 2024, validation) + PSI 2021 -> validation. 18 variables sur 46 signalées « instables » à l'itération 1.
  Le critère est grossier : le PSI explose pour `mois` (la validation ne couvre que nov.-avr., artefact), `anciennete_jours` et les taux par catégorie (la base d'équipements a doublé).
  Constat utile : `taux_famille_365` perd de la force avec le temps (AUC 0,73 en 2022 -> 0,63 en validation).
- Redondance (Spearman > 0,9, 18 paires, `s4_redondance_spearman.md`) : surtout `decay_*` entre elles et avec `jours_depuis_corr` (-0,999). Conservées pour les arbres (la redondance ne les gêne pas),
  retirées pour la logistique seulement via la régularisation. V de Cramér famille/fonction 0,58, zone/fonction 0,68 ; information mutuelle avec la cible : famille 0,012, fonction 0,009, zone 0,001.

## S5. Prétraitement (`src/data/preprocess.py`, `src/models/jeux.py::Pretraitement`, `s5_avant_apres.md`)
- `nettoyer_texte` n'utilise plus `astype(str)` (un manquant reste manquant) ; un OT sans équipement est écarté. 176 047 OT -> 164 222 après doublons et période ; 43 840 équipements dont 11 397 hors périmètre.
- Quasi-doublons : mesurés, non supprimés (voir S2).
- `Pretraitement` (modes `gbm`, `ordinal`, `lineaire`) : modalités fréquentes, médianes, moyennes, écarts-types, colonnes asymétriques appris dans `fit` sur l'entraînement seul ; catégories inconnues -> `_rare_`, manquantes -> `_absent_` ; indicateurs de valeur manquante pour le linéaire.
- Preuves : `test_pretraitement_ajuste_sur_le_train_seul` (3 modes : la transformation du train est identique si l'on ajoute un val aberrant ; médiane = médiane du train), `test_modalites_rares_regroupees_et_inconnues_en_autre`.

## S6. Choix des variables (`ablation_groupes*.md`, `importance_permutation_*.md`, `decision_groupes.md`, `confirmation_variables_5plis.md`)
14 groupes à l'itération 1, 2 groupes ajoutés à l'itération 2 (voisinage_plus, activite) après avoir vu que voisinage, catégories et activité récente étaient les plus utiles. LightGBM, plis de validation 3 à 5, 25 % des lignes sans panne.
- Itération 1 (complet = 50 variables, PR-AUC moyenne 0,1501) : base seule (16 variables) 0,1373 (-0,0128). Retrait d'un groupe : tous coûtent 0,0016 à 0,0063 de PR-AUC (voisinage -0,0063, catégories -0,0060, gravité -0,0060) sauf `base_cout` (+0,0004) et `taux_categories` (-0,0004), dans le bruit.
  `base_cout` est gardé quand même (décision de l'encadrant : `log_cout_365j` imposé).
- Itération 2 (complet = 62 variables, 0,1550) : retrait de `voisinage_plus` -0,0081, de `activite` -0,0019 : gardés. Aucun groupe retiré au final.
- Permutation (pli principal) : par groupe, decroissance 0,036, catégories 0,027, voisinage_plus 0,015, activité 0,0095 ; 27 variables individuelles à utilité nulle (≤ 0,00005), p. ex. `n_corr_30j`, `n_corr_90j`, `zone`, `mois` : redondantes avec `decay_*`.
- Jeu parcimonieux (35 variables, retrait des 27 inutiles) : PR-AUC 5 plis 0,1710 contre 0,1718 pour le complet : écart de 0,0008 > tolérance fixée (0,0005) -> jeu complet conservé (règle écrite dans `03b_choix_variables.py` avant le calcul). C'est une décision de prudence, pas une preuve que les 27 variables servent.
- Limite : l'ablation par groupe mesure l'effet marginal, les groupes très redondants (decay / historique) se compensent ; la stabilité ne conduit à aucun retrait automatique.

## S7. Feature engineering (`src/features/variables.py`, `tests/unit/test_features_v2.py`)
62 variables en 16 groupes avec hypothèse métier (`HYPOTHESES`). Nouveautés : tendance (n_corr_180j/730j, accélérations), décroissance exponentielle (30/90/180/365 j), régularité (écart-type et dernier écart, retard relatif),
gravité (coût moyen / dernière panne, classe de la dernière panne), autres types d'OT, saisonnalité par équipement (mêmes 30 jours des années passées), taux de panne passé par famille/fonction/zone (sans fuite, lissés), voisinage (frères du même parent, même poste = code[:6], même fonction, enfants), activité tous OT.
- **Valeur sentinelle 3000 remplacée par manquant + indicateur** (`jamais_corr`, `jamais_prev`). Résultat honnête (`test_jamais_sentinelle.md`, plis 3-5) : LightGBM sentinelle 0,1383 contre manquant 0,1373 (sans effet) ; logistique sentinelle 0,1382 contre manquant+indicateur+log 0,1388 (rappel top10 0,402 -> 0,410) : un gain minime ; l'hypothèse « la sentinelle était trompeuse » n'est pas confirmée pour les arbres.
- **Encodage des catégories** (`test_encodage_categories.md`) : base seule 0,1373 ; + catégories regroupées 0,1452 ; + catégories en entiers (ancien traitement) 0,1450 : le regroupement n'apporte rien de mesurable ; + taux passés sans fuite 0,1389 (AUC +0,012) ; + les deux 0,1431 (moins bon). Le taux par catégorie ne remplace pas la catégorie brute.
- Gain du feature engineering : base seule 0,1373 -> v1 complet 0,1501 -> v2 complet 0,1550 (PR-AUC moyenne des plis 3-5) ; les 3 plis vont dans le même sens (voisinage_plus : +0,0017, +0,0048, +0,0026 par pli).
- Anti-fuite (tests qui passent) : (1) invariance : variables identiques si l'on supprime tous les OT non visibles à D ; (2) un OT réalisé avant D mais saisi après D n'a aucun effet ; (3) recalcul à la main (boucles) de n_corr_30j, n_corr_365j, n_corr_total, jours_depuis_corr, decay_90, écart-type et dernier écart pour 6 équipements ; (4) le taux par catégorie à D ne change pas si l'on ajoute des pannes futures ; (5) pas de sentinelle ; (6) cible 30 jours identique à l'ancienne cible de survie (`ajouter_cible` + `etiquette_horizon`). Notebook `03_features_selection_v2.ipynb` rejoue (2) et (3) sur les vraies données.
- Essais sans effet : accélérations, activité seule à la base (-0,003 isolément mais +0,002 dans le jeu complet), saisonnalité (+0,002).

## S8. Découpage (`src/models/jeux.py`)
Principal : entraînement coupures 2019-01-31 à 2024-10-31 (795 975 lignes, 3,76 % de pannes), validation 2024-11-30 à 2025-04-30 (163 144 lignes, 3,21 %), test personnel 2025-08-31 à 2025-11-30 (123 457 lignes, 3,43 %).
`selection` vérifie par assertion qu'aucune ligne train/val n'a un suivi au-delà du 31/05/2025 (`y_connu` écarte les suivis incomplets et le trou juin-juillet 2025).
**Rétro-test glissant** de 5 plis (validation de 6 mois chacun, entraînement expanding sur le passé, trou ≥ 30 jours) : `retro_test_glissant.md`, `retro_test_resume.md`. Pour limiter le calcul, le modèle LightGBM sert de substitut au stacking :

| (moyenne ± écart-type, 5 plis) | PR-AUC | AUC | rappel top 10 % | Brier |
|---|---|---|---|---|
| Référence taux moyen | 0,037 ± 0,008 | 0,500 | 0,10 | 0,0352 |
| LightGBM, variables de base (≈ ancien pipeline), réglages par défaut | 0,155 ± 0,034 | 0,773 ± 0,008 | 0,422 | 0,0330 |
| LightGBM, 62 variables | 0,172 ± 0,038 | 0,807 ± 0,010 | 0,432 | 0,0326 |

Les nouvelles variables améliorent l'AUC de façon stable (+0,033) et la PR-AUC de +0,017 en moyenne ; la PR-AUC varie fortement d'un pli à l'autre (écart-type 0,035) : une comparaison sur un seul pli est bruitée.
Limites : fenêtres de 365 jours qui se chevauchent entre dates ; les 6 premiers mois de 2019 ont un historique tronqué (non traité) ; les dates de coupure du test voisines du trou d'extraction (30/08 et 30/09/2025 : fenêtres 90 jours qui contiennent juin-juillet) ont des variables sous-estimées, non corrigé.

## S9. Modèles (`strategies_desequilibre.md`, `modeles_comparaison.md`, `modeles_differences_vs_lightgbm.md`, `calibration_meilleur_modele.md`, `resultats_par_famille*.md`)
Même données, mêmes variables, validation principale, bootstrap de 100 tirages par équipement.
- Déséquilibre (LightGBM, PR-AUC [IC]) : 50/50 0,1612 [0,150 ; 0,175] ; **25 % des négatifs 0,1677 [0,157 ; 0,181]** ; poids de classes 0,1624 ; entraînement complet 0,1633 ; complet + calibration isotonique (3 derniers mois du train) 0,1479. Les écarts entre stratégies restent dans les intervalles (sauf la calibration isotonique, moins bonne : elle prive l'entraînement des 3 derniers mois) ; retenue : la moins chère à moins de 0,003 du meilleur. Le Brier est le même (0,029) pour toutes les stratégies corrigées du prior ; sans correction le Brier du 50/50 est 0,131 : la correction est indispensable.
- Modèles : référence 0,032 ; logistique 0,1544 ; forêt 0,1625 ; Extra-Trees 0,1633 ; LightGBM 0,1677 ; XGBoost 0,1683 ; vote 0,1687 ; **stacking 0,1697** (AUC 0,8094). Écarts à LightGBM (bootstrap apparié) : stacking +0,0019 PR-AUC [0,0009 ; 0,0029] et +0,0033 AUC (significatifs mais petits) ; vote et XGBoost non significatifs ; logistique -0,0136 et forêts -0,005 (significatifs). Règle de choix écrite avant le calcul : meilleure PR-AUC de validation ; le stacking coûte 365 s contre 17 s pour LightGBM pour +0,002 : gain réel mais marginal.
- Calibration : Brier 0,0292 (validation) / 0,0309 (test) contre 0,0311 pour la référence ; courbe par décile : bien calibré dans le décile le plus haut (prédit 0,130 / observé 0,137 en validation ; 0,127 / 0,146 en test), sous-estime les déciles 8 (prédit 0,032 / observé 0,071) et surestime le décile le plus bas (0,012 / 0,001) : le modèle discrimine mieux qu'il ne calibre les petits risques (recalibration isotonique possible, non faite).
- Par famille (test) : DEPART_BT AUC 0,811 rappel 0,46 ; CABLE_HTA 0,725 / 0,36 ; IAT 0,747 ; mais **POSTE_HTA/BT : AUC 0,626, rappel 0,07** et LIGNE_HTA rappel 0,03, TABLEAU_DISTRIB 0,02 : points faibles inchangés (poids ou modèles par famille non essayés).
- Limite : seuil et F1 choisis sur la validation elle-même (F1 de validation optimiste).

## S10. Optimisation (`optuna_historique.md`, `optuna_gain_vs_defaut.md`, `meilleurs_hyperparametres.json`, MLflow `gmao-features-optuna`)
Optuna (TPE, 20 essais dont l'essai 0 = réglages par défaut) sur LightGBM ; objectif : PR-AUC moyenne sur 3 plis temporels (3, 4, 5), jamais le test ; espace : nombre d'arbres, taux d'apprentissage, feuilles, `min_child_samples`, sous-échantillonnage, `colsample`, régularisations L1/L2 et part des lignes sans panne gardées (10/25/50 %). Chaque essai est un run MLflow imbriqué (base `mlflow.db`, non versionnée).
Résultat : **aucun gain** : défaut 0,1549 -> meilleur 0,1552 en moyenne des plis ; sur le pli principal le réglage optimisé est même un peu moins bon (PR-AUC -0,0023 [-0,0044 ; -0,0005], AUC -0,0055), donc le modèle final garde les réglages par défaut. 20 essais sont peu pour 9 paramètres, mais le plateau (0,150 à 0,155 pour la plupart des essais) indique que les hyperparamètres comptent peu ici.

## Essais abandonnés ou sans effet
Sentinelle -> manquant (neutre pour les arbres) ; regroupement des modalités rares (neutre) ; taux par catégorie sans fuite (n'ajoute rien à la catégorie brute, instable dans le temps) ; variables de tendance et de gravité isolément (≈ 0) ; calibration isotonique sur 3 mois (dégrade) ; réglage Optuna (aucun gain) ; jeu parcimonieux 35 variables (-0,0008, non retenu) ; stratégies de poids (aucun gain) ; vote (non significatif).

## Garde-fous
G1 : cibles et variables ne voient que réalisé et saisi à D ; assertion sur le 31/05/2025 ; test d'invariance. G2 : le test n'est lu qu'à la fin de `06_final.py` (aucun choix après) ; la règle « réentraîner sur train + validation pour l'arbitrage » a été fixée à l'avance, ses résultats sont indiqués à titre d'information. G3 : 123 457 lignes scorées, 0 manquante. G4 : CORR, même cible (test d'équivalence avec l'ancien code). G5 : graine 42, scripts séquentiels. G6 : essais négatifs listés ci-dessus.
Temps de calcul : environ 140 minutes cumulées (certaines étapes en parallèle sur la machine partagée), au-delà de l'objectif de 90 minutes ; le stacking (365 s par entraînement) et l'ablation (3 plis x 45 configurations) en sont la cause principale.
