### Ablation par groupes de variables (validation, plis 3-5, LightGBM)

| configuration | n_variables | pr_auc | roc_auc | recall_top10 | ecart_pr_auc_vs_complet | plis_ou_mieux | plis_ou_moins_bien |
|---|---|---|---|---|---|---|---|
| complet | 62 | 0.1550 | 0.8032 | 0.4250 | 0.0000 | 0 | 0 |
| retrait : voisinage_plus | 55 | 0.1469 | 0.8001 | 0.4144 | -0.0081 | 0 | 3 |
| retrait : activite | 57 | 0.1531 | 0.8024 | 0.4269 | -0.0018 | 0 | 3 |
