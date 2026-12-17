# =============================================================================
# api/etat.py — Ce que l'API garde en mémoire pendant qu'elle tourne
# =============================================================================
import joblib                      # pour relire le modèle sauvegardé (notebook 02)
import numpy as np                 # pour np.select (choisir l'état selon des conditions)
import pandas as pd                # pour les tableaux de données

from settings.params import FICHIER_PREDICTEUR, FICHIER_OT   # chemins des fichiers
from src.data.make_dataset import load_data                  # lecture du fichier des OT
from src.data.preprocess import prepare                      # nettoyage des OT

# --- Variables globales (vides au départ, remplies au démarrage) ------------
modele = None                          # le prédicteur complet (RSF + seuils…)
ot = None                              # les ordres de travail nettoyés
variables = None                       # une ligne par équipement, ses variables
predictions = None                     # risque, état et date attendue de chaque équipement
parents = None                         # parent le plus récent de chaque équipement
date_ref = pd.Timestamp("2026-01-31")  # date de référence des données

# --- Réglages de la liste des équipements -----------------------------------
HORIZON_LISTE = 30                     # horizon utilisé pour la liste et les états (30 jours)
PART_A_SURVEILLER = 0.25               # top 25 % = "à surveiller" (dont le top 10 % = "à risque")


def charger():
    """Exécutée UNE SEULE FOIS, au démarrage de l'API."""
    global modele, ot, variables       # on remplit les variables du haut du fichier

    modele = joblib.load(FICHIER_PREDICTEUR)        # le prédicteur
    ot = prepare(load_data(FICHIER_OT))             # les OT nettoyés
    variables = modele._variables(ot, date_ref)     # variables de chaque équipement au 31/01/2026
    calculer_predictions()                          # prédit tous les équipements une fois pour toutes
    calculer_parents()                              # parent de chaque équipement (pour les voisins)

    print("Prêt :", modele.nom_modele, "-", len(variables), "équipements")


def calculer_predictions():
    """Risque à 30 jours, état et date attendue de TOUS les équipements.
    Fait une seule fois au démarrage : ensuite, filtrer et trier est instantané."""
    global predictions

    # Pour chaque équipement : codeEquipement, famille, fonction, zone,
    # risque, a_risque (>= seuil top 10 %) et delai_median_jours
    p = modele.predire_variables(variables, HORIZON_LISTE)

    # Seuil "à surveiller" : risque au-dessus duquel on est dans le top 25 %
    seuil_surveiller = p["risque"].quantile(1 - PART_A_SURVEILLER)

    # np.select teste les conditions DANS L'ORDRE et prend la 1re vraie
    p["etat"] = np.select(
        [p["a_risque"], p["risque"] >= seuil_surveiller],
        ["a_risque", "a_surveiller"],
        default="normal",
    )

    # Date attendue = date de référence + délai médian (NaT = pas de date si délai inconnu)
    p["date_attendue"] = date_ref + pd.to_timedelta(p["delai_median_jours"].astype(float), unit="D")

    # Tri une fois pour toutes : du plus risqué au moins risqué
    predictions = p.sort_values("risque", ascending=False).reset_index(drop=True)


def calculer_parents():
    """Parent le plus récent de chaque équipement (sert à trouver ses voisins)."""
    global parents
    # 1) tri des OT du plus ancien au plus récent
    # 2) groupby : regroupe par équipement
    # 3) last() : garde le DERNIER parent connu (last ignore les valeurs vides)
    parents = (ot.sort_values("date_connue")
                 .groupby("codeEquipement")["Equipement_Parent"]
                 .last()
                 .dropna())                         # retire les équipements sans parent


def trouver(code):
    """Renvoie la ligne (tableau d'1 ligne) de l'équipement, ou None s'il n'existe pas."""
    ligne = variables[variables["codeEquipement"] == code]
    return None if ligne.empty else ligne