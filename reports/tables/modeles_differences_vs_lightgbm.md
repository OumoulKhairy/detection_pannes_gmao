### Écart de chaque modèle à LightGBM (bootstrap apparié : « significatif » si l'IC exclut 0)

| modèle | métrique | diff | ic_bas | ic_haut | significatif |
|---|---|---|---|---|---|
| Référence (taux moyen) | pr_auc | -0.1363 | -0.1481 | -0.1252 | True |
| Référence (taux moyen) | roc_auc | -0.3056 | -0.3129 | -0.2991 | True |
| Référence (taux moyen) | recall_top10 | -0.3219 | -0.3364 | -0.3044 | True |
| Régression logistique | pr_auc | -0.0136 | -0.0190 | -0.0083 | True |
| Régression logistique | roc_auc | -0.0196 | -0.0228 | -0.0159 | True |
| Régression logistique | recall_top10 | -0.0052 | -0.0160 | 0.0062 | False |
| Forêt aléatoire | pr_auc | -0.0053 | -0.0090 | -0.0024 | True |
| Forêt aléatoire | roc_auc | -0.0028 | -0.0053 | -0.0001 | True |
| Forêt aléatoire | recall_top10 | -0.0056 | -0.0144 | 0.0035 | False |
| Extra-Trees | pr_auc | -0.0045 | -0.0078 | -0.0015 | True |
| Extra-Trees | roc_auc | -0.0009 | -0.0035 | 0.0014 | False |
| Extra-Trees | recall_top10 | -0.0094 | -0.0175 | -0.0014 | True |
| XGBoost | pr_auc | 0.0005 | -0.0025 | 0.0034 | False |
| XGBoost | roc_auc | 0.0031 | 0.0007 | 0.0049 | True |
| XGBoost | recall_top10 | 0.0104 | 0.0028 | 0.0183 | True |
| Vote (logistique + forêt + LightGBM) | pr_auc | 0.0008 | -0.0020 | 0.0034 | False |
| Vote (logistique + forêt + LightGBM) | roc_auc | 0.0012 | -0.0003 | 0.0031 | False |
| Vote (logistique + forêt + LightGBM) | recall_top10 | 0.0043 | -0.0033 | 0.0124 | False |
| Stacking (forêt + LightGBM + XGBoost) | pr_auc | 0.0019 | 0.0009 | 0.0029 | True |
| Stacking (forêt + LightGBM + XGBoost) | roc_auc | 0.0033 | 0.0026 | 0.0039 | True |
| Stacking (forêt + LightGBM + XGBoost) | recall_top10 | 0.0042 | -0.0007 | 0.0090 | False |
