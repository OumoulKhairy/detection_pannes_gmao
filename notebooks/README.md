# Notebooks

À exécuter **dans l'ordre**, depuis la racine du projet, avec l'environnement Python activé.
Chaque notebook suit le même plan : **Description → code → Analyse**. Aucune fonction n'est écrite ici : tout est importé depuis `src/`.

| # | Notebook | Ce qu'il fait | Produit | Durée |
|---|---|---|---|---|
| 1 | `01_01_univarie` | Chaque colonne seule | — | 1 min |
| 2 | `01_02_bivarie` | Chaque colonne face au type d'OT | — | 1 min |
| 3 | `01_03_liens_variables` | V de Cramér entre variables | — | 1 min |
| 4 | `01_04_feature_engineering` | 25 variables candidates, preuves anti-fuite, Spearman, règle 0,85 | `data/processed/dataset.parquet` | 2 min |
| 5 | `01_05_splitting` | Découpage dans l'ordre du temps, fenêtres glissantes | `train`, `val`, `test` (.parquet) | 2 min |
| 6 | `01_06_feature_selection` | Ablation par groupe, permutation, avec ou sans 2019 | listes de variables (à recopier dans `settings/params.py` si elles changent) | ≈ 1 h 30 |
| 7 | `02_modeling` | 5 modèles, Optuna, métriques, MLflow | `models/predicteur_pannes.pkl` | ≈ 1 h 30 |
| 8 | `03_interpretability` | Calibration, SHAP / occlusion, profils, alertes expliquées | — | 5 min |
| 9 | `04_forecasting` | Pannes attendues, SARIMA, courbe après la période de test | `reports/dates_panne_attendues.csv` | 1 min |

**Conseils**
- Toujours faire *Restart & Run All* (une cellule exécutée seule peut dépendre d'une autre).
- Ne pas lancer deux notebooks lourds en même temps (mémoire).
- Les notebooks sont versionnés **sans leurs sorties** : il faut les exécuter pour voir les résultats.
