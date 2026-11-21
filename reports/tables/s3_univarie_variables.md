### S3 : distribution des variables construites (entraînement)

| variable | groupe | type | manquants_% | zéros_% | médiane | p99 | max | asymétrie | traitement | modalités | modalités_rares_<300_lignes | part_des_5_premières_% |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| n_corr_7j | base_historique | numérique | 0.00 | 98.90 | 0.00 | 1.00 | 6.00 | 12.26 | log1p pour le modèle linéaire (asymétrie > 2) ; arbres : inchangée |  |  |  |
| n_corr_30j | base_historique | numérique | 0.00 | 95.00 | 0.00 | 1.00 | 21.00 | 7.86 | log1p pour le modèle linéaire (asymétrie > 2) ; arbres : inchangée |  |  |  |
| n_corr_90j | base_historique | numérique | 0.00 | 85.90 | 0.00 | 3.00 | 22.00 | 5.77 | log1p pour le modèle linéaire (asymétrie > 2) ; arbres : inchangée |  |  |  |
| n_corr_365j | base_historique | numérique | 0.00 | 58.60 | 0.00 | 7.00 | 94.00 | 5.53 | log1p pour le modèle linéaire (asymétrie > 2) ; arbres : inchangée |  |  |  |
| n_corr_total | base_historique | numérique | 0.00 | 19.20 | 1.00 | 16.00 | 373.00 | 12.67 | log1p pour le modèle linéaire (asymétrie > 2) ; arbres : inchangée |  |  |  |
| jours_depuis_corr | base_recence | numérique | 19.20 | 0.10 | 351.00 | 1853.00 | 2128.00 | 1.15 | inchangée; manquant + indicateur |  |  |  |
| jamais_corr | base_recence | numérique | 0.00 | 80.80 | 0.00 | 1.00 | 1.00 | 1.56 | inchangée |  |  |  |
| ecart_moyen_corr | base_recence | numérique | 64.70 | 0.00 | 151.33 | 1287.00 | 2049.00 | 2.29 | log1p pour le modèle linéaire (asymétrie > 2) ; arbres : inchangée; manquant + indicateur |  |  |  |
| n_prev_365j | base_preventif | numérique | 0.00 | 79.60 | 0.00 | 3.00 | 18.00 | 4.29 | log1p pour le modèle linéaire (asymétrie > 2) ; arbres : inchangée |  |  |  |
| n_prev_total | base_preventif | numérique | 0.00 | 67.90 | 0.00 | 9.00 | 49.00 | 6.02 | log1p pour le modèle linéaire (asymétrie > 2) ; arbres : inchangée |  |  |  |
| jours_depuis_prev | base_preventif | numérique | 67.90 | 0.10 | 251.00 | 1829.00 | 2125.00 | 1.61 | inchangée; manquant + indicateur |  |  |  |
| jamais_prev | base_preventif | numérique | 0.00 | 32.10 | 1.00 | 1.00 | 1.00 | -0.77 | inchangée |  |  |  |
| log_cout_365j | base_cout | numérique | 0.00 | 62.20 | 0.00 | 16.02 | 19.20 | 0.63 | inchangée |  |  |  |
| anciennete_jours | base_contexte | numérique | 0.00 | 0.10 | 622.00 | 1977.00 | 2130.00 | 0.56 | inchangée |  |  |  |
| mois | base_contexte | numérique | 0.00 | 0.00 | 7.00 | 12.00 | 12.00 | -0.07 | inchangée |  |  |  |
| parent_corr_90j | base_contexte | numérique | 0.00 | 91.50 | 0.00 | 3.00 | 22.00 | 8.03 | log1p pour le modèle linéaire (asymétrie > 2) ; arbres : inchangée |  |  |  |
| n_corr_180j | tendance | numérique | 0.00 | 74.90 | 0.00 | 4.00 | 39.00 | 5.21 | log1p pour le modèle linéaire (asymétrie > 2) ; arbres : inchangée |  |  |  |
| n_corr_730j | tendance | numérique | 0.00 | 40.00 | 1.00 | 11.00 | 198.00 | 7.75 | log1p pour le modèle linéaire (asymétrie > 2) ; arbres : inchangée |  |  |  |
| accel_30_90 | tendance | numérique | 0.00 | 0.00 | 1.00 | 3.00 | 43.00 | 7.04 | log1p pour le modèle linéaire (asymétrie > 2) ; arbres : inchangée |  |  |  |
| accel_90_365 | tendance | numérique | 0.00 | 0.00 | 1.00 | 5.00 | 45.00 | 5.13 | log1p pour le modèle linéaire (asymétrie > 2) ; arbres : inchangée |  |  |  |
| delta_90_precedent | tendance | numérique | 0.00 | 76.40 | 0.00 | 2.00 | 22.00 | -0.08 | inchangée |  |  |  |
| decay_30 | decroissance | numérique | 0.00 | 19.20 | 0.00 | 1.00 | 11.41 | 6.93 | log1p pour le modèle linéaire (asymétrie > 2) ; arbres : inchangée |  |  |  |
| decay_90 | decroissance | numérique | 0.00 | 19.20 | 0.00 | 2.10 | 18.27 | 5.50 | log1p pour le modèle linéaire (asymétrie > 2) ; arbres : inchangée |  |  |  |
| decay_365 | decroissance | numérique | 0.00 | 19.20 | 0.31 | 5.49 | 90.03 | 6.81 | log1p pour le modèle linéaire (asymétrie > 2) ; arbres : inchangée |  |  |  |
| ecart_std_corr | regularite | numérique | 79.40 | 0.10 | 130.89 | 799.03 | 1419.16 | 1.92 | inchangée; manquant + indicateur |  |  |  |
| ecart_dernier | regularite | numérique | 64.70 | 0.00 | 115.00 | 1356.06 | 2049.00 | 2.01 | log1p pour le modèle linéaire (asymétrie > 2) ; arbres : inchangée; manquant + indicateur |  |  |  |
| retard_relatif | regularite | numérique | 64.70 | 0.10 | 1.53 | 605.00 | 2099.00 | 8.76 | log1p pour le modèle linéaire (asymétrie > 2) ; arbres : inchangée; manquant + indicateur |  |  |  |
| cv_ecart | regularite | numérique | 79.40 | 0.10 | 1.03 | 2.21 | 3.60 | 0.13 | inchangée; manquant + indicateur |  |  |  |
| n_jours_panne_365 | regularite | numérique | 0.00 | 58.60 | 0.00 | 7.00 | 74.00 | 4.89 | log1p pour le modèle linéaire (asymétrie > 2) ; arbres : inchangée |  |  |  |
| log_cout_moyen_corr | gravite | numérique | 19.20 | 5.20 | 11.80 | 15.85 | 17.94 | -2.11 | inchangée; manquant + indicateur |  |  |  |
| log_cout_derniere_panne | gravite | numérique | 19.20 | 7.60 | 11.36 | 16.00 | 18.86 | -1.80 | inchangée; manquant + indicateur |  |  |  |
| classe_derniere_panne | gravite | catégorie | 20.70 |  |  |  |  |  | regroupement des modalités rares (ajusté sur le train) ; valeur manquante = modalité propre | 10.00 | 0.00 | 96.80 |
| delai_saisie_moyen | gravite | numérique | 58.60 | 23.30 | 0.00 | 95.83 | 362.00 | 8.61 | log1p pour le modèle linéaire (asymétrie > 2) ; arbres : inchangée; manquant + indicateur |  |  |  |
| n_autres_365j | autres_ot | numérique | 0.00 | 98.60 | 0.00 | 1.00 | 16.00 | 22.45 | log1p pour le modèle linéaire (asymétrie > 2) ; arbres : inchangée |  |  |  |
| jours_depuis_autre | autres_ot | numérique | 96.10 | 0.00 | 565.00 | 1980.00 | 2124.00 | 0.66 | inchangée; manquant + indicateur |  |  |  |
| jours_depuis_dernier_ot | autres_ot | numérique | 0.00 | 0.20 | 299.00 | 1842.00 | 2128.00 | 1.29 | inchangée |  |  |  |
| n_corr_meme_periode_an_passe | saisonnalite | numérique | 0.00 | 95.40 | 0.00 | 1.00 | 21.00 | 8.55 | log1p pour le modèle linéaire (asymétrie > 2) ; arbres : inchangée |  |  |  |
| n_corr_saison_hist | saisonnalite | numérique | 0.00 | 89.50 | 0.00 | 2.00 | 38.00 | 7.29 | log1p pour le modèle linéaire (asymétrie > 2) ; arbres : inchangée |  |  |  |
| familleEquipement | categories | catégorie | 1.80 |  |  |  |  |  | regroupement des modalités rares (ajusté sur le train) ; valeur manquante = modalité propre | 239.00 | 154.00 | 64.60 |
| zone | categories | catégorie | 0.00 |  |  |  |  |  | regroupement des modalités rares (ajusté sur le train) ; valeur manquante = modalité propre | 18.00 | 5.00 | 97.30 |
| fonction | categories | catégorie | 0.00 |  |  |  |  |  | regroupement des modalités rares (ajusté sur le train) ; valeur manquante = modalité propre | 89.00 | 43.00 | 39.80 |
| taux_famille_365 | taux_categories | numérique | 0.00 | 0.00 | 0.68 | 2.26 | 3.03 | 2.03 | log1p pour le modèle linéaire (asymétrie > 2) ; arbres : inchangée |  |  |  |
| taux_fonction_365 | taux_categories | numérique | 0.00 | 0.00 | 0.60 | 1.63 | 1.74 | 0.88 | inchangée |  |  |  |
| taux_zone_365 | taux_categories | numérique | 0.00 | 0.00 | 0.56 | 1.01 | 1.59 | 0.23 | inchangée |  |  |  |
| taux_famille_30j | taux_categories | numérique | 0.00 | 15.40 | 0.06 | 0.29 | 2.00 | 4.42 | log1p pour le modèle linéaire (asymétrie > 2) ; arbres : inchangée |  |  |  |
| taux_zone_30j | taux_categories | numérique | 0.00 | 3.00 | 0.06 | 0.22 | 1.67 | 6.53 | log1p pour le modèle linéaire (asymétrie > 2) ; arbres : inchangée |  |  |  |
| enfants_corr_90j | voisinage | numérique | 0.00 | 97.00 | 0.00 | 1.00 | 27.00 | 14.32 | log1p pour le modèle linéaire (asymétrie > 2) ; arbres : inchangée |  |  |  |
| freres_corr_90j | voisinage | numérique | 0.00 | 64.90 | 0.00 | 184.00 | 375.00 | 5.36 | log1p pour le modèle linéaire (asymétrie > 2) ; arbres : inchangée |  |  |  |
| poste_taux_90j | voisinage | numérique | 18.50 | 2.20 | 0.21 | 0.78 | 12.00 | 5.82 | log1p pour le modèle linéaire (asymétrie > 2) ; arbres : inchangée; manquant + indicateur |  |  |  |
| poste_n_equip | voisinage | numérique | 0.00 | 0.00 | 117.00 | 875.00 | 968.00 | 1.47 | inchangée |  |  |  |
| freres_corr_30j | voisinage_plus | numérique | 0.00 | 75.00 | 0.00 | 63.00 | 154.00 | 6.41 | log1p pour le modèle linéaire (asymétrie > 2) ; arbres : inchangée |  |  |  |
| freres_corr_365j | voisinage_plus | numérique | 0.00 | 49.30 | 1.00 | 603.00 | 1061.00 | 4.18 | log1p pour le modèle linéaire (asymétrie > 2) ; arbres : inchangée |  |  |  |
| poste_taux_30j | voisinage_plus | numérique | 18.50 | 9.80 | 0.06 | 0.32 | 7.00 | 8.85 | log1p pour le modèle linéaire (asymétrie > 2) ; arbres : inchangée; manquant + indicateur |  |  |  |
| poste_taux_365j | voisinage_plus | numérique | 18.50 | 0.70 | 0.84 | 1.71 | 16.00 | 5.33 | log1p pour le modèle linéaire (asymétrie > 2) ; arbres : inchangée; manquant + indicateur |  |  |  |
| fonction_taux_30j | voisinage_plus | numérique | 0.00 | 10.30 | 0.06 | 0.32 | 3.50 | 5.18 | log1p pour le modèle linéaire (asymétrie > 2) ; arbres : inchangée; manquant + indicateur |  |  |  |
| fonction_taux_90j | voisinage_plus | numérique | 0.00 | 3.20 | 0.20 | 0.84 | 3.50 | 2.12 | log1p pour le modèle linéaire (asymétrie > 2) ; arbres : inchangée; manquant + indicateur |  |  |  |
| fonction_famille_taux_90j | voisinage_plus | numérique | 2.20 | 10.00 | 0.16 | 1.00 | 8.00 | 2.66 | log1p pour le modèle linéaire (asymétrie > 2) ; arbres : inchangée; manquant + indicateur |  |  |  |
| n_ot_30j | activite | numérique | 0.00 | 92.60 | 0.00 | 2.00 | 21.00 | 6.08 | log1p pour le modèle linéaire (asymétrie > 2) ; arbres : inchangée |  |  |  |
| n_ot_90j | activite | numérique | 0.00 | 79.70 | 0.00 | 3.00 | 22.00 | 4.54 | log1p pour le modèle linéaire (asymétrie > 2) ; arbres : inchangée |  |  |  |
| n_ot_365j | activite | numérique | 0.00 | 43.90 | 1.00 | 8.00 | 102.00 | 4.66 | log1p pour le modèle linéaire (asymétrie > 2) ; arbres : inchangée |  |  |  |
| decay_prev_90 | activite | numérique | 0.00 | 67.90 | 0.00 | 1.11 | 7.63 | 4.98 | log1p pour le modèle linéaire (asymétrie > 2) ; arbres : inchangée |  |  |  |
| decay_180 | activite | numérique | 0.00 | 19.20 | 0.07 | 3.41 | 41.96 | 5.56 | log1p pour le modèle linéaire (asymétrie > 2) ; arbres : inchangée |  |  |  |
