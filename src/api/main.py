"""Point d'entrée : `uvicorn src.api.main:app --port 8000` (documentation interactive sur /docs)."""
from contextlib import asynccontextmanager

from fastapi import FastAPI

from src.api import model_loader
from src.api.routes import health, predict


@asynccontextmanager
async def lifespan(app):
    if not hasattr(app.state, "service"):          # les tests injectent leur propre service
        app.state.service = model_loader.charger()
    yield


app = FastAPI(title="GMAO : risque de panne à 30 jours", version="2.0", lifespan=lifespan)
app.include_router(health.router)
app.include_router(predict.router)
