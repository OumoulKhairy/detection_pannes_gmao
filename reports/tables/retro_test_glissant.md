### Rétro-test glissant (5 plis temporels)

| pli | validation | n | taux_pannes | modèle | pr_auc | roc_auc | f1 | recall_top10 | brier |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 2022-11-30 -> 2023-04-30 | 85559 | 0.0373 | LightGBM, variables retenues (substitut du modèle final) | 0.1583 | 0.8072 | 0.2510 | 0.4325 | 0.0337 |
| 1 | 2022-11-30 -> 2023-04-30 | 85559 | 0.0373 | LightGBM variables de base, réglages par défaut | 0.1517 | 0.7757 | 0.2436 | 0.4275 | 0.0338 |
| 1 | 2022-11-30 -> 2023-04-30 | 85559 | 0.0373 | référence : taux moyen | 0.0373 | 0.5000 | 0.0000 | 0.0980 | 0.0359 |
| 2 | 2023-05-31 -> 2023-10-31 | 103129 | 0.0502 | LightGBM, variables retenues (substitut du modèle final) | 0.2357 | 0.8160 | 0.3090 | 0.4517 | 0.0428 |
| 2 | 2023-05-31 -> 2023-10-31 | 103129 | 0.0502 | LightGBM variables de base, réglages par défaut | 0.2116 | 0.7802 | 0.2940 | 0.4365 | 0.0436 |
| 2 | 2023-05-31 -> 2023-10-31 | 103129 | 0.0502 | référence : taux moyen | 0.0502 | 0.5000 | 0.0000 | 0.0774 | 0.0478 |
| 3 | 2023-11-30 -> 2024-04-30 | 117757 | 0.0351 | LightGBM, variables retenues (substitut du modèle final) | 0.1603 | 0.8122 | 0.2270 | 0.4322 | 0.0317 |
| 3 | 2023-11-30 -> 2024-04-30 | 117757 | 0.0351 | LightGBM variables de base, réglages par défaut | 0.1356 | 0.7795 | 0.2215 | 0.4204 | 0.0324 |
| 3 | 2023-11-30 -> 2024-04-30 | 117757 | 0.0351 | référence : taux moyen | 0.0351 | 0.5000 | 0.0000 | 0.1101 | 0.0339 |
| 4 | 2024-05-31 -> 2024-10-31 | 139442 | 0.0280 | LightGBM, variables retenues (substitut du modèle final) | 0.1369 | 0.7912 | 0.2162 | 0.4197 | 0.0257 |
| 4 | 2024-05-31 -> 2024-10-31 | 139442 | 0.0280 | LightGBM variables de base, réglages par défaut | 0.1256 | 0.7643 | 0.2019 | 0.4199 | 0.0262 |
| 4 | 2024-05-31 -> 2024-10-31 | 139442 | 0.0280 | référence : taux moyen | 0.0280 | 0.5000 | 0.0000 | 0.0884 | 0.0273 |
| 5 | 2024-11-30 -> 2025-04-30 | 163144 | 0.0321 | LightGBM, variables retenues (substitut du modèle final) | 0.1677 | 0.8061 | 0.2212 | 0.4230 | 0.0289 |
| 5 | 2024-11-30 -> 2025-04-30 | 163144 | 0.0321 | LightGBM variables de base, réglages par défaut | 0.1506 | 0.7659 | 0.2148 | 0.4034 | 0.0292 |
| 5 | 2024-11-30 -> 2025-04-30 | 163144 | 0.0321 | référence : taux moyen | 0.0321 | 0.5000 | 0.0000 | 0.1355 | 0.0311 |
