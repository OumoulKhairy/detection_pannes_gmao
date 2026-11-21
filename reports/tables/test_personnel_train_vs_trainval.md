### Test personnel : effet du réentraînement sur train + validation (information)

| modèle | pr_auc | roc_auc | f1 | recall_top10 | brier |
|---|---|---|---|---|---|
| entraîné sur train seul | 0.1733 [0.1597 ; 0.1871] | 0.7935 [0.7870 ; 0.8007] | 0.2366 [0.2223 ; 0.2490] | 0.4275 [0.4127 ; 0.4443] | 0.0309 [0.0300 ; 0.0317] |
| entraîné sur train + validation (arbitrage) | 0.1798 [0.1658 ; 0.1940] | 0.8002 [0.7938 ; 0.8074] | 0.2435 [0.2308 ; 0.2548] | 0.4379 [0.4218 ; 0.4530] | 0.0308 [0.0299 ; 0.0316] |
