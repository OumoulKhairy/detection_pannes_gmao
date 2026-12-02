# `src/` — le code du projet

Tout le code réutilisable est ici ; les notebooks et l'API l'importent. Les paramètres (dates, listes de variables, seuils) sont dans `settings/params.py`.

| Module | Rôle | Fonctions principales |
|---|---|---|
| `data/make_dataset.py` | Lire l'export GMAO avec le bon type pour chaque colonne ; charger train / val / test | `load_data`, `charger_ensemble` |
| `data/preprocess.py` | Nettoyer : doublons, dates, OT réalisés et saisis, codes hors réseau | `prepare`, `est_exclu` |
| `features/build.py` | Variables d'un équipement à une date, cible de survie, dataset, découpage, contrôles anti-fuite | `variables_a_date`, `ajouter_cible`, `construire_dataset`, `decouper`, `fenetres_glissantes`, `recalcul_a_la_main`, `test_invariance_futur`, `controle_cible` |
| `features/selection.py` | Ablation par groupe, permutation, comparaison de variantes | `ablation`, `decision_ablation`, `permutation_groupes` |
| `models/preparation.py` | Préparer les variables pour un modèle (catégories rares, encodage) | `Preparation` |
| `models/survie.py` | Modèles de survie avec la même interface (`fit`, `score`, `survie`) | `ModeleKaplanMeier`, `RegleNombrePannes`, `ModeleCox`, `ModeleXGBSurvie`, `ModeleXGBMoyenne`, `ModeleRSF`, `recalibrer` |
| `models/evaluation.py` | Métriques : C-index, AUC dépendant du temps, PR-AUC, Brier, calibration, matrice de confusion, bootstrap | `c_index`, `evaluer`, `calibration`, `bootstrap_equipements` |
| `models/optimisation.py` | Réglage des hyperparamètres avec Optuna | `objectif_cox`, `objectif_xgb` |
| `models/suivi.py`, `models/modele_mlflow.py` | Enregistrement des expériences et du modèle dans MLflow | `configurer_mlflow`, `entrainer_evaluer`, `enregistrer_run` |
| `models/interpretation.py` | Contributions (SHAP / occlusion), phrases d'explication, importance, profils | `contributions_occlusion`, `expliquer`, `importance`, `profils` |
| `models/predicteur.py` | L'objet sauvegardé et chargé par l'API : variables + modèle + seuils + explications | `PredicteurPannes` |
| `forecasting/series.py` | Série mensuelle, complétude des mois, naïf saisonnier, lissage, SARIMA, courbes de prévision | `serie_mensuelle`, `prevoir`, `attendus_par_mois_calendaire`, `dates_panne_attendues` |
| `utils/` | Logger, graphiques, statistiques | — |
