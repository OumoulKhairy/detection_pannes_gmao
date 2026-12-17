# =============================================================================
# api/main.py — Point d'entrée : crée l'API et branche les routers
# =============================================================================

# asynccontextmanager : permet d'écrire une fonction "au démarrage / à l'arrêt".
from contextlib import asynccontextmanager

# FastAPI : la bibliothèque qui crée l'API (routes, page /docs…).
from fastapi import FastAPI

# etat : le fichier qui charge et garde en mémoire le modèle, les OT et les variables.
from api import etat

# Les routers : chaque fichier contient un groupe de routes.
#   sante       -> /health
#   equipements -> /equipements/{code}
#   predictions -> /predictions/{code}
from api.routers import sante, equipements, predictions


# --- Démarrage de l'API (lifespan) ------------------------------------------
# Exécuté UNE SEULE FOIS, quand on lance l'API.
@asynccontextmanager
async def lifespan(app):
    etat.charger()      # au démarrage : charge le modèle, les OT et calcule les variables
    yield               # à partir d'ici, l'API est prête et répond aux requêtes
                        # (ce qu'on écrirait en dessous s'exécuterait à l'arrêt)


# --- Création de l'API ------------------------------------------------------
# title : le nom affiché en haut de la page /docs.
# lifespan : on dit à FastAPI d'exécuter la fonction ci-dessus au démarrage.
app = FastAPI(title="Détection de pannes GMAO", lifespan=lifespan)


# --- Branchement des routers -------------------------------------------------
# include_router : ajoute à l'API toutes les routes d'un router.
app.include_router(sante.router)          # GET /health
app.include_router(equipements.router)    # GET /equipements/{code}
app.include_router(predictions.router)    # GET /predictions/{code}?horizon=30