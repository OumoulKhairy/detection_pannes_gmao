### Modèle final (Stacking (forêt + LightGBM + XGBoost)) ; seuil 0.0709 fixé sur la validation ; valeur [IC 95 %]

| ensemble | pr_auc | roc_auc | f1 | recall_top10 | brier |
|---|---|---|---|---|---|
| validation | 0.1697 [0.1589 ; 0.1831] | 0.8094 [0.8032 ; 0.8162] | 0.2222 [0.2093 ; 0.2328] | 0.4263 [0.4118 ; 0.4411] | 0.0292 [0.0284 ; 0.0300] |
| test personnel | 0.1733 [0.1597 ; 0.1871] | 0.7935 [0.7870 ; 0.8007] | 0.2366 [0.2223 ; 0.2490] | 0.4275 [0.4127 ; 0.4443] | 0.0309 [0.0300 ; 0.0317] |
