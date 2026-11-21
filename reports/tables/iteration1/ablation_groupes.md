### Ablation par groupes de variables (validation, plis 3-5, LightGBM)

| configuration | n_variables | pr_auc | roc_auc | recall_top10 | ecart_pr_auc_vs_complet | plis_ou_mieux | plis_ou_moins_bien |
|---|---|---|---|---|---|---|---|
| complet | 50 | 0.1501 | 0.7997 | 0.4139 | 0.0000 | 0 | 0 |
| base seule | 16 | 0.1373 | 0.7699 | 0.4146 | -0.0128 | 0 | 3 |
| retrait : base_historique | 45 | 0.1485 | 0.7986 | 0.4072 | -0.0016 | 1 | 2 |
| retrait : base_recence | 47 | 0.1479 | 0.8004 | 0.4139 | -0.0022 | 0 | 3 |
| retrait : base_preventif | 46 | 0.1474 | 0.7988 | 0.4117 | -0.0027 | 1 | 2 |
| retrait : base_cout | 49 | 0.1505 | 0.7995 | 0.4130 | 0.0004 | 2 | 1 |
| retrait : base_contexte | 47 | 0.1476 | 0.7971 | 0.4095 | -0.0025 | 1 | 2 |
| retrait : tendance | 45 | 0.1484 | 0.7990 | 0.4107 | -0.0017 | 0 | 3 |
| retrait : decroissance | 47 | 0.1461 | 0.7981 | 0.4083 | -0.0040 | 1 | 2 |
| retrait : regularite | 45 | 0.1459 | 0.7997 | 0.4107 | -0.0042 | 0 | 3 |
| retrait : gravite | 46 | 0.1442 | 0.7990 | 0.4074 | -0.0060 | 0 | 3 |
| retrait : autres_ot | 47 | 0.1457 | 0.7984 | 0.4136 | -0.0044 | 0 | 3 |
| retrait : saisonnalite | 48 | 0.1480 | 0.7992 | 0.4126 | -0.0021 | 0 | 3 |
| retrait : categories | 47 | 0.1441 | 0.7947 | 0.4112 | -0.0060 | 0 | 3 |
| retrait : taux_categories | 45 | 0.1497 | 0.8018 | 0.4179 | -0.0004 | 1 | 2 |
| retrait : voisinage | 46 | 0.1439 | 0.7942 | 0.4064 | -0.0063 | 0 | 3 |
| ajout à la base : tendance | 21 | 0.1373 | 0.7702 | 0.4132 | -0.0129 | 0 | 3 |
| ajout à la base : decroissance | 19 | 0.1368 | 0.7702 | 0.4150 | -0.0133 | 0 | 3 |
| ajout à la base : regularite | 21 | 0.1344 | 0.7695 | 0.4132 | -0.0158 | 0 | 3 |
| ajout à la base : gravite | 20 | 0.1385 | 0.7711 | 0.4053 | -0.0116 | 0 | 3 |
| ajout à la base : autres_ot | 19 | 0.1381 | 0.7705 | 0.4146 | -0.0121 | 0 | 3 |
| ajout à la base : saisonnalite | 18 | 0.1378 | 0.7694 | 0.4130 | -0.0123 | 0 | 3 |
| ajout à la base : categories | 19 | 0.1452 | 0.7945 | 0.4160 | -0.0049 | 0 | 3 |
| ajout à la base : taux_categories | 21 | 0.1389 | 0.7822 | 0.4004 | -0.0113 | 0 | 3 |
| ajout à la base : voisinage | 20 | 0.1441 | 0.7944 | 0.4275 | -0.0060 | 1 | 2 |
