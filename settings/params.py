"""
Paramètres du projet "Détection de pannes avec la GMAO".

C'est le SEUL endroit où l'on règle le projet : les notebooks et les fonctions de src/ lisent leurs
valeurs ici. Pour tester un autre choix, on change la valeur ici et on relance.

Question du projet (validée avec le maître de stage) : pour chaque équipement, à une date donnée,
  - est-il à risque de panne dans les h prochains jours (h choisi librement : 10, 34, 90 jours...) ?
  - dans combien de jours la prochaine panne est-elle attendue ?
On y répond avec une approche de SURVIE : la cible est le délai jusqu'à la prochaine panne.
"""
from pathlib import Path

import pandas as pd

# ----------------------------------------------------------------------------
# Chemins
# ----------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"
FICHIER_OT = DATA_RAW / "FaitOT.xlsx"
FICHIER_DATASET = DATA_PROCESSED / "dataset.parquet"   # une ligne = un équipement à une fin de mois
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"             # rapports et exports (hors Git)
FIGURES_DIR = REPORTS_DIR / "figures"

# ----------------------------------------------------------------------------
# Définition de la panne et des dates (validées avec l'encadrant)
# ----------------------------------------------------------------------------
TYPE_PANNE = "CORR"              # une panne = une intervention corrective
TYPE_PREVENTIF = "PREV"          # maintenance préventive
DATE_COL = "dateDebutPrevue"     # date réelle de l'intervention : date de la panne
SAISIE_COL = "dateCreation"      # date d'enregistrement dans la GMAO : date où l'OT devient connu
FILTRE_SAISIE = True             # True : à une date donnée, on ne voit que les OT déjà saisis

# ----------------------------------------------------------------------------
# Période étudiée (au jour)
# ----------------------------------------------------------------------------
DEBUT = pd.Timestamp("2019-01-01")        # premier jour étudié (les OT commencent en 2019 ; 2018 est trop incomplet)
FIN = pd.Timestamp("2026-01-31")          # dernier jour observé (février 2026 est incomplet dans l'export)
TROU_DEBUT = pd.Timestamp("2025-06-01")   # extraction incomplète : juin et juillet 2025
TROU_FIN = pd.Timestamp("2025-07-31")     # (aucune date de coupure, aucun suivi dans ce trou)

# ----------------------------------------------------------------------------
# Dates de coupure et découpage temporel
# ----------------------------------------------------------------------------
# Une "date de coupure" est le jour où l'on se place pour prédire : on regarde le passé de chaque
# équipement jusqu'à ce jour, et on mesure le délai jusqu'à sa prochaine panne. On prend le dernier jour
# de chaque mois. Chaque ensemble a une "fin d'observation" : au-delà, on ne regarde pas les pannes
# (sinon l'entraînement verrait la période de validation ou de test). La fin d'observation d'un ensemble
# est la première date de l'ensemble suivant (ou la veille du trou d'extraction).
# Toutes les dates de coupure du dataset (01_04_feature_engineering) : la cible y est suivie jusqu'à FIN.
COUPURES_DATASET = ("2019-01-31", "2025-12-31")
# Découpage en LIGNES, dans l'ordre du temps (01_05_splitting) : 71,4 / 14,6 / 14,0 %, le plus proche de
# 70 / 15 / 15 qui garde le test entièrement après le trou d'extraction.
COUPURES_TRAIN = ("2019-01-31", "2024-10-31")
FIN_OBS_TRAIN = "2024-11-30"
COUPURES_VAL = ("2024-11-30", "2025-04-30")
FIN_OBS_VAL = "2025-05-31"                       # veille du trou d'extraction
COUPURES_TEST = ("2025-08-31", "2025-12-31")
FIN_OBS_TEST = "2026-01-31"

# Validation glissante (01_06 et Optuna) : 3 fenêtres de 6 mois à la fin de l'entraînement.
# Pour chaque fenêtre (début, fin, fin d'observation) : apprentissage sur les coupures avant "début",
# avec un suivi arrêté à "début" ; évaluation sur les coupures de "début" à "fin", suivies jusqu'à
# "fin d'observation". Ni la validation ni le test ne servent à choisir.
FENETRES_GLISSANTES = [
    ("2023-05-31", "2023-10-31", "2023-11-30"),
    ("2023-11-30", "2024-04-30", "2024-05-31"),
    ("2024-05-31", "2024-10-31", "2024-11-30"),
]

H_MAX = 365                      # on suit chaque date de coupure au plus 365 jours
HORIZONS = [7, 30, 90]           # horizons (en jours) évalués sur la validation et le test
HORIZONS_API = [7, 30, 90, 180, 365]   # horizons renvoyés par l'API (180 et 365 évalués sur la fenêtre 1)
HORIZON_REFERENCE = 30           # horizon des graphiques "panne dans les 30 jours"

# ----------------------------------------------------------------------------
# Périmètre : codes qui ne sont pas des équipements du réseau
# (exclus de l'analyse des variables, de l'évaluation et de la liste de risque)
# ----------------------------------------------------------------------------
EXCLURE_FAMILLES = [
    "LOCALITE",                  # zones géographiques
    "FAMDEF",                    # "famille par défaut" : unités
    "GRPMT",                     # groupes d'équipements
    "V-EXPLO", "V-CADRE",        # véhicules (zone GARAGE)
    "VEH_LEGER", "VEH_LOURD",    # véhicules
]
# Codes C4, 401MD, GE401 (zone 1000) : confirmés comme équipements du réseau par l'encadrant

# ----------------------------------------------------------------------------
# Colonnes du fichier FaitOT
# ----------------------------------------------------------------------------
# Type de chaque colonne, appliqué dès le chargement (load_data).
# Les identifiants sont en texte même s'ils contiennent des chiffres : un code ne se calcule pas
# (on ne fait pas la moyenne de deux numéros d'OT).
COLONNES_IDENTIFIANTS = ["codeOT", "codeEquipement", "Equipement_Parent", "Alimente_par", "numeroPlan"]
COLONNES_QUALITATIVES = ["etatOT", "intervention", "typeIntervention", "classeIntervention", "zone", "fonction",
                         "familleEquipement", "entiteIntervention", "entiteAction", "entiteEquipement", "SOURCE"]
COLONNES_QUANTITATIVES = ["coutMaintenance", "CoutMainDoeuvre", "CoutMateriel", "CoutService", "CoutMoyen"]
COLONNES_DATES = ["dateCreation", "dateDebutPrevue", "dateFinPrevue", "DatePlanifiee"]

COLONNES_GARDEES = [
    "codeOT", "codeEquipement", "typeIntervention", "dateDebutPrevue", "dateCreation",
    "familleEquipement", "fonction", "zone", "coutMaintenance", "Equipement_Parent",
    "entiteIntervention",
]
COLONNES_ECARTEES = {
    "SOURCE": "vide à 100 %",
    "Alimente_par": "décision de l'encadrant, vide à 91 %",
    "etatOT": "décision de l'encadrant : état administratif de l'OT",
    "numeroPlan": "vide à 78 %, ne concerne que les préventifs",
    "entiteEquipement": "vide à 72 %",
    "CoutMainDoeuvre": "détail de coutMaintenance",
    "CoutMateriel": "détail de coutMaintenance",
    "CoutService": "détail de coutMaintenance",
    "CoutMoyen": "détail de coutMaintenance",
    "intervention": "répète typeIntervention",
    "entiteAction": "répète en partie fonction et zone",
    "classeIntervention": "décrit l'intervention",
    "dateFinPrevue": "décrit l'intervention",
    "DatePlanifiee": "décrit l'intervention",
}

# ----------------------------------------------------------------------------
# Variables candidates (créées au feature engineering, au jour près, sans fuite)
# ----------------------------------------------------------------------------
FENETRES = [7, 30, 90, 365]      # fenêtres (en jours) pour compter les pannes passées
JOURS_JAMAIS = 3000              # "jours depuis" quand l'intervention n'a jamais eu lieu DEPUIS LE 01/01/2019
                                 # (plus long que toute la période étudiée : 2 587 jours)
RYTHME_INCONNU = -1              # retard_relatif quand l'équipement a moins de deux pannes (rythme inconnu)

# Chaque groupe a une hypothèse métier ; l'ablation (01_06) retire ou garde un groupe entier.
GROUPES = {
    "historique": ["n_corr_7j", "n_corr_30j", "n_corr_90j", "n_corr_365j", "n_corr_total", "a_deja_eu_panne"],
    "recence": ["jours_depuis_corr", "ecart_moyen_corr"],
    "decroissance": ["decay_90", "decay_180", "decay_365"],
    "regularite": ["retard_relatif"],
    "activite": ["jours_depuis_dernier_ot"],
    "preventif": ["jours_depuis_prev", "n_prev_365j", "n_prev_total"],
    "cout": ["log_cout_365j"],
    "voisinage": ["parent_corr_90j", "freres_corr_30j"],
    "taux_categorie": ["taux_famille_fonction_90j"],
    "famille": ["familleEquipement"],
    "fonction": ["fonction"],
    "contexte": ["anciennete_jours", "mois"],
    "historique_visible": ["jours_historique"],
}
HYPOTHESES = {
    "historique": "un équipement qui tombe souvent en panne retombe",
    "recence": "une panne récente, ou un rythme de pannes serré, augmente le risque",
    "decroissance": "une panne d'hier pèse plus qu'une panne d'il y a dix mois",
    "regularite": "un équipement en retard sur son rythme habituel de pannes est à risque",
    "activite": "un équipement sur lequel on intervient souvent est suivi de près",
    "preventif": "l'entretien préventif réduit les pannes (ou signale un équipement important)",
    "cout": "des pannes coûteuses sont des pannes graves, qui se répètent",
    "voisinage": "des pannes sur le parent ou les équipements frères annoncent une panne",
    "taux_categorie": "les équipements de même famille et de même unité traversent des périodes à risque",
    "famille": "la nature de l'équipement fixe son niveau de risque",
    "fonction": "l'unité (et son réseau) fixe le niveau de risque",
    "contexte": "l'ancienneté dans la GMAO et la saison changent le risque",
    "historique_visible": "en 2019, les compteurs sont incomplets (moins d'un an de passé visible)",
}
FEATURES_CAT = ["familleEquipement", "fonction"]               # catégories utilisables par le modèle
COLONNES_DESCRIPTION = ["familleEquipement", "fonction", "zone"]   # gardées dans le dataset (zone : affichage
                                                                    # et prévision par zone, pas une variable)
FEATURES_NUM = [v for g in GROUPES.values() for v in g if v not in FEATURES_CAT]
FEATURES_CANDIDATES = FEATURES_NUM + FEATURES_CAT
VARIABLES_IMPOSEES = ["log_cout_365j"]       # décision de l'encadrant : gardée même si redondante
GROUPES_IMPOSES = ["cout"]
DUREE, EVENEMENT = "duree", "evenement"      # cible de survie : délai (jours) et panne observée (1) ou non (0)

# Listes décidées dans 01_06_feature_selection (ablation sur la validation glissante)
# Groupes retirés : contexte (anciennete_jours, mois) et historique_visible (jours_historique) : retirés à
# l'itération 1, confirmés par la permutation ; la liste sans eux est même meilleure (0,7796 contre 0,7781).
FEATURES_ARBRES = [                          # XGBoost, Random Survival Forest (22 variables)
    "n_corr_7j", "n_corr_30j", "n_corr_90j", "n_corr_365j", "n_corr_total", "a_deja_eu_panne",
    "jours_depuis_corr", "ecart_moyen_corr", "decay_90", "decay_180", "decay_365", "retard_relatif",
    "jours_depuis_dernier_ot", "jours_depuis_prev", "n_prev_365j", "n_prev_total", "log_cout_365j",
    "parent_corr_90j", "freres_corr_30j", "taux_famille_fonction_90j", "familleEquipement", "fonction",
]
FEATURES_COX = [                             # Cox (16) : règle des 0,85 appliquée aux variables gardées
    "n_corr_7j", "n_corr_30j", "n_corr_90j", "n_corr_total", "a_deja_eu_panne", "decay_365", "retard_relatif",
    "jours_depuis_dernier_ot", "jours_depuis_prev", "n_prev_365j", "log_cout_365j", "parent_corr_90j",
    "freres_corr_30j", "taux_famille_fonction_90j", "familleEquipement", "fonction",
]
ENTRAINER_AVEC_2019 = True                   # test "avec ou sans 2019" : 0,7796 avec, 0,7791 sans -> on garde 2019

# ----------------------------------------------------------------------------
# Analyse et sélection
# ----------------------------------------------------------------------------
SEUIL_CORRELATION = 0.85         # deux variables plus associées que ça (Spearman ou V de Cramér, en valeur
                                 # absolue) : pour Cox, on garde celle qui a le meilleur C-index univarié
SEUIL_ABLATION = 0.002           # un groupe est retiré si le retirer fait perdre moins que ça de C-index,
                                 # en moyenne ET dans chacune des 3 fenêtres
N_GRAINES_ABLATION = 3           # graines par fenêtre (échantillon d'apprentissage et sous-échantillonnage différents)
ECHANTILLON_ABLATION = 300_000   # lignes d'apprentissage tirées au hasard par graine (ablation, Optuna)
TAILLE_ECHANTILLON_GRAPHIQUES = 200_000   # lignes utilisées pour les calculs lourds de l'exploration
TOP_FRAC = 0.10                  # part des équipements alertés à chaque date ("à risque")
RANDOM_STATE = 42                # graine : mêmes résultats à chaque exécution

# ----------------------------------------------------------------------------
# Modélisation (02_modeling)
# ----------------------------------------------------------------------------
TAU_CINDEX = 90                  # C-index calculé sur les 90 premiers jours
MIN_EFFECTIF_CATEGORIE = 1000    # catégorie gardée si au moins 1 000 lignes en entraînement, sinon "AUTRE"
ECHANTILLON_RSF = 100_000        # Random Survival Forest apprise sur 100 000 lignes (elle garde ses données en mémoire)
MIN_FEUILLE_RSF = 200            # au moins 200 lignes par feuille : fichier 4 fois plus léger (235 Mo au lieu de 888)
                                 # pour une perte de 0,0012 de C-index sur la fenêtre 3 (choisi dans l'entraînement)
ECHANTILLON_COX = 300_000        # Cox appris sur 300 000 lignes tirées au hasard
ECHANTILLON_COX_OPTUNA = 100_000 # Cox : lignes par fenêtre pendant le réglage
N_ESSAIS_COX = 10                # essais Optuna (Cox : un seul hyperparamètre)
N_ESSAIS_XGB = 20                # essais Optuna (XGBoost : plusieurs hyperparamètres), chacun sur les 3 fenêtres
N_GRAINES_FINAL = 5              # XGBoost final : moyenne de 5 modèles appris avec des graines différentes
N_BOOTSTRAP = 200                # tirages (par équipement) pour les intervalles de confiance du test
MOIS_RECALIBRATION = 6           # niveau du risque de base ajusté sur les 6 derniers mois de coupures

FICHIER_PREDICTEUR = MODELS_DIR / "predicteur_pannes.pkl"   # fichier chargé par l'API FastAPI
MLFLOW_DB = PROJECT_ROOT / "mlflow.db"                      # suivi des expériences (hors Git)
MLFLOW_ARTEFACTS = PROJECT_ROOT / "mlruns"
EXPERIENCE_MLFLOW = "detection-pannes-gmao"

# ----------------------------------------------------------------------------
# Forecasting (04_forecasting)
# ----------------------------------------------------------------------------
SEUIL_COMPLETUDE = 0.95          # un mois dont moins de 95 % des pannes sont déjà saisies à l'extraction est
                                 # "incomplet" : exclu de l'évaluation des prévisions
METHODES_SERIE = ["naif_saisonnier", "lissage", "sarima"]
MOIS_PREVISION = 12              # prévision des 12 mois qui suivent la fin des données

# Résultats de référence du premier tour (v1), pour la comparaison
RESULTATS_V1 = {"c_index_test": 0.757, "precision_30j": 0.129, "rappel_30j": 0.380}
