### Rétro-test glissant : moyenne et écart-type sur 5 plis

| modèle | pr_auc_mean | pr_auc_std | roc_auc_mean | roc_auc_std | recall_top10_mean | recall_top10_std | brier_mean | brier_std |
|---|---|---|---|---|---|---|---|---|
| LightGBM variables de base, réglages par défaut | 0.1551 | 0.0335 | 0.7731 | 0.0075 | 0.4215 | 0.0122 | 0.0330 | 0.0066 |
| LightGBM, variables retenues (substitut du modèle final) | 0.1718 | 0.0375 | 0.8065 | 0.0095 | 0.4318 | 0.0125 | 0.0326 | 0.0065 |
| référence : taux moyen | 0.0366 | 0.0084 | 0.5000 | 0.0000 | 0.1019 | 0.0223 | 0.0352 | 0.0078 |
