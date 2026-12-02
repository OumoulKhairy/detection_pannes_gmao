# Fiche des décisions — Détection de pannes avec la GMAO

Une ligne par décision. **Qui** : Oumoul (O), encadrant (E), proposition validée par Oumoul (P).
Les paramètres correspondants sont dans `settings/params.py`.

## Question et approche
| Décision | Qui | Paramètre |
|---|---|---|
| Prédire, pour chaque équipement à une date, le risque de panne dans h jours (h libre, 1 à 365) et le délai de la prochaine panne | E | — |
| Approche de survie : cible = `duree` (jours jusqu'à la prochaine panne) + `evenement` (1 = panne observée, 0 = censure) | P | `DUREE`, `EVENEMENT`, `H_MAX = 365` |
| Une panne = un OT de type CORR | E | `TYPE_PANNE` |
| Deuxième tour (v2) : nouvelles variables, sélection par ablation, interprétabilité, forecasting ; ensuite API FastAPI, front React | O | — |
| Forecasting demandé par le maître de stage : équipements en panne attendus (survie) et nombre de pannes par mois (série temporelle) | E/O | `04_forecasting` |

## Données
| Décision | Qui | Paramètre |
|---|---|---|
| `load_data` donne à chaque colonne son type : texte (identifiants, qualitatives), décimal (coûts), date | O | `COLONNES_IDENTIFIANTS`, `COLONNES_QUALITATIVES`, `COLONNES_QUANTITATIVES`, `COLONNES_DATES` |
| On travaille sur une copie : `df = df_brut.copy()` | O | — |
| 14 colonnes écartées (vides, redondantes, décrivant l'intervention) ; `etatOT` et `Alimente_par` écartées | E/P | `COLONNES_ECARTEES` |
| Doublons de `codeOT` supprimés (ligne avec l'unité gardée, pas `DD`) | P | `supprimer_doublons` |
| Codes hors réseau exclus (localités, unités, groupes, véhicules) | E | `EXCLURE_FAMILLES` |
| C4, 401MD, GE401… (zone 1000) sont des équipements du réseau | E | — |
| OT du 01/01/2019 au 31/01/2026 (janvier 2026 complet, février incomplet) ; 2018 non utilisé (trop incomplet) | O/P | `DEBUT`, `FIN` |
| Aucun suivi pendant le trou d'extraction de juin-juillet 2025 | P | `TROU_DEBUT`, `TROU_FIN` |
| Coupures dès le 31/01/2019 (2019 gardée malgré un historique incomplet ; vérifié en `01_06`) | O | `COUPURES_DATASET`, `ENTRAINER_AVEC_2019` |
| À une date, un OT n'est compté que s'il est réalisé et déjà saisi | P | `FILTRE_SAISIE = True` |
| Données réelles : aucune suppression, aucun rééquilibrage (pas de 60/40) | O/P | — |

## Prétraitement (notebooks)
| Décision | Qui |
|---|---|
| Ordre : 01_01 univarié, 01_02 bivarié, 01_03 V de Cramér, 01_04 feature engineering, 01_05 splitting, 01_06 feature selection, 02 modeling, 03 interpretability, 04 forecasting | O |
| Univarié : seulement les colonnes utiles ; les colonnes vides ou répétées sont listées une fois | O |
| Une décision n'est notée que lorsqu'il y en a une | O |
| Bivarié : chaque colonne face au type d'OT (correctif ou non) : moyenne, écart-type, médiane, min, max ; taux de correctifs | O |
| V de Cramér entre variables et avec le type d'OT : description seulement, sans seuil ni décision (un lien avec typeOT ne prouve pas l'utilité pour la panne future) | O |
| Heatmap, Spearman et règle des 0,85 dans le feature engineering | O |
| Les analyses ne regardent que la période d'entraînement ; le choix des variables et des réglages se fait sur 3 fenêtres glissantes de l'entraînement | P |
| Le dataset (équipement × fin de mois) est construit une fois, enregistré, puis découpé au splitting | O |
| Toutes les fonctions dans `src/`, aucune dans les notebooks ; chaque étape : Description / code / Analyse | O |

## Variables
| Décision | Qui | Paramètre |
|---|---|---|
| 25 variables candidates en 13 groupes, une hypothèse métier par groupe (décroissance, régularité, activité, voisinage, taux par famille et fonction : idées reprises du travail d'un camarade) | O/P | `GROUPES`, `HYPOTHESES` |
| Dernière famille / fonction connue prise dans l'ordre des dates | P | `variables_a_date` |
| « Jamais » = pas depuis le 01/01/2019 ; valeur spéciale (3 000 jours, −1 pour le rythme inconnu), jamais zéro, et indicateur `a_deja_eu_panne` | P | `JOURS_JAMAIS`, `RYTHME_INCONNU` |
| La zone n'est pas une variable du modèle (affichage et prévision par zone seulement) | O | `FEATURES_CAT`, `COLONNES_DESCRIPTION` |
| Preuves anti-fuite : recalcul à la main, test d'invariance au futur, contrôle de la cible | P | `01_04` |
| Seuil d'association 0,85 (Spearman, V de Cramér), pour Cox seulement ; on garde la variable au meilleur C-index univarié | O/P | `SEUIL_CORRELATION` |
| `log_cout_365j` gardé même s'il est très lié à `n_corr_365j` | E | `VARIABLES_IMPOSEES` |
| Sélection par ablation de groupes sur 3 fenêtres × 3 graines ; retrait si perte < 0,002 en moyenne et dans chaque fenêtre ; en cas de désaccord avec la permutation, on garde | O/P | `SEUIL_ABLATION` |
| Résultat : contexte et historique visible retirés ; 22 variables (arbres), 16 (Cox) ; 2019 gardée | — | `FEATURES_ARBRES`, `FEATURES_COX`, `ENTRAINER_AVEC_2019` |
| Catégories rares regroupées en « AUTRE » | P | `MIN_EFFECTIF_CATEGORIE` |

## Splitting
| Décision | Qui | Paramètre |
|---|---|---|
| Découpage en **lignes**, dans l'ordre du temps : 71,4 / 14,6 / 14,0 % (le plus proche de 70/15/15 qui garde le test après le trou) | O/P | `COUPURES_TRAIN`, `COUPURES_VAL`, `COUPURES_TEST` |
| Entraînement : coupures 01/2019 → 10/2024, suivi jusqu'au 30/11/2024 | P | `FIN_OBS_TRAIN` |
| Validation : 11/2024 → 04/2025, suivi jusqu'au 31/05/2025 (veille du trou) | P | `FIN_OBS_VAL` |
| Test : 08/2025 → 12/2025, suivi jusqu'au 31/01/2026 | P | `FIN_OBS_TEST` |
| Censure à la fin d'observation de chaque ensemble, pas de purge de 365 jours | P | `recensurer` |
| 3 fenêtres glissantes de 6 mois dans l'entraînement (sélection, Optuna) | P | `FENETRES_GLISSANTES` |
| Proportions réelles partout ; contrôle affiché, sans rien forcer | O/P | — |
| Pas d'ensemble « futur » | O | — |

## Modélisation
| Décision | Qui |
|---|---|
| Structure du notebook de référence, points faibles corrigés | O |
| Modèles : Kaplan-Meier et règle métier (références), Cox, XGBoost survie (Optuna, moyenne de 5 graines), Random Survival Forest | O |
| Optuna sur la moyenne des 3 fenêtres glissantes (pas sur la validation) | P |
| Métrique principale : C-index ; aussi AUC temporelle, PR-AUC, Brier, calibration, MCC | O/P |
| Matrice de confusion (VP, FP, VN, FN), précision, rappel, F1, spécificité, taux de faux positifs, accuracy (affichée seulement), seulement sur les lignes dont l'état à h est connu | O |
| Seuil « à risque » : top 10 % de chaque date, pour chaque horizon (le seuil qui maximise le F1 est écarté : horizon fixe) | P |
| Random Survival Forest : au moins 200 lignes par feuille (fichier 4 fois plus léger, −0,0012 de C-index sur la fenêtre 3) | P |
| Recalibration du niveau de H0 (modèles à risques proportionnels), gardée seulement si elle améliore la validation ; sans objet pour la forêt | P |
| Vérification des risques proportionnels (AUC par horizon, XGBoost contre forêt) | P |
| Risque à 180 et 365 jours évalué sur la fenêtre 1 (suivie 365 jours) | P |
| **Modèle retenu : Random Survival Forest** (meilleur C-index de validation : 0,786) ; test : 0,783 [0,776 ; 0,790] (v1 : 0,757) | — |
| Modèle final réentraîné sur entraînement + validation, test utilisé une seule fois, intervalles de confiance par bootstrap par équipement | P |
| Explications des alertes : SHAP natif pour XGBoost, occlusion pour les autres modèles | P |
| Livrable : `models/predicteur_pannes.pkl` (compressé, 73 Mo), chargé par l'API FastAPI | O |
| MLflow pour le suivi des expériences | P |

## Interprétabilité et forecasting
| Décision | Qui |
|---|---|
| 03 sur le test : constats et limites seulement, aucune décision ne repart en arrière | P |
| Forecasting A : N_h = somme des P(T ≤ h), nombre d'équipements en panne, par famille ou zone | P |
| Forecasting B : pannes par mois, naïf saisonnier / lissage / SARIMA choisi sur la validation (SARIMA) | P |
| Trou d'extraction et mois incomplets (complétude < 95 %) = manquants, exclus de l'évaluation | P |

## Questions ouvertes (encadrant)
| Question |
|---|
| Senelec peut-il fournir le référentiel des équipements (code, famille, fonction, date de mise en service) ? 29 % des pannes d'un mois touchent des équipements encore sans OT |
| Correction de niveau par zone pour la prévision (biais Dakar / régions) ? |

## Sécurité
| Décision | Qui |
|---|---|
| Données Senelec hors de GitHub (`data/`, `reports/*.html`, `models/`, `mlruns/`, `mlflow.db`) | P |
| Dépôt GitHub privé ; demander à l'encadrant avant de le rendre public | P |
| Notebooks poussés sans sorties | P |
