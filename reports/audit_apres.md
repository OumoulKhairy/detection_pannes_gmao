# Audit après les changements (agent « features »)

Ce qui reste faible, par ordre d'importance.

1. **Gain de performance modeste et peu démontré.** AUC test 0,777 -> 0,794 (0,800 avec réentraînement train + validation) ; PR-AUC 0,173 et F1 0,237 contre 0,162 et 0,230, mais les intervalles de confiance (±0,014 en PR-AUC) contiennent l'ancienne référence. Le plus gros apport vient de l'information de voisinage et des catégories, pas des variables de tendance ou de gravité.
2. **Familles où le rappel reste quasi nul** : POSTE_HTA/BT (AUC 0,63, rappel 0,07 au seuil), LIGNE_HTA (0,03), TABLEAU_DISTRIB (0,02). Aucun poids ni modèle par famille essayé.
3. **Calibration imparfaite aux faibles risques** : le décile le plus bas est surestimé (0,012 prédit / 0,001-0,002 observé), le huitième est sous-estimé. Brier 0,031 contre 0,031 pour la référence en test : le Brier ne distingue presque pas le modèle de la référence car la prévalence est faible ; pas de recalibration.
4. **Trou d'extraction juin-juillet 2025** : les variables d'historique aux coupures du 31/08 et 30/09/2025 (jeu d'arbitrage) sont sous-estimées (OT de juin-juillet saisis en partie seulement). Non corrigé ; effet non mesurable en validation (le trou n'y existe pas).
5. **Stabilité** : la force de `taux_famille_365` et des taux par catégorie baisse avec le temps (AUC 0,73 -> 0,63) ; le critère de stabilité (signe + PSI) est grossier et n'a retiré aucune variable. Le jeu à 62 variables contient 27 variables d'utilité nulle par permutation (redondantes) : conservées par prudence (règle de confirmation).
6. **Seuil et F1** : seuil choisi sur la validation seule (6 dates), F1 de validation optimiste ; le seuil est appliqué à un modèle réentraîné sur train + validation, dont l'échelle de probabilités n'a pas été revalidée.
7. **Rétro-test du modèle final partiel** : le stacking n'a été évalué que sur le pli principal (substitut LightGBM sur les 5 plis) ; la PR-AUC varie de ±0,035 d'un pli à l'autre.
8. **Optimisation** : 20 essais seulement, sans gain ; recherche non faite sur la forêt, XGBoost ni le méta-modèle du stacking.
9. **Données** : historique tronqué avant 2020 (début d'observation), quasi-doublons non traités, pas de graphiques (tableaux seulement), notebooks historiques `01_01`, `01_02`, `02_modeling` non mis à jour (la chaîne v2 est portée par les scripts et le notebook `03_features_selection_v2`).
10. **Temps de calcul** : environ 140 minutes cumulées contre 90 visées.
11. L'ancienne question « dans combien de jours » (survie) reste abandonnée ; seul l'horizon de 30 jours est modélisé.
