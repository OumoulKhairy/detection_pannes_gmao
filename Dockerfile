# Image de l'API de prédiction. Le modèle et les données (non versionnés) sont montés en volumes :
# voir docker-compose.yml. Python 3.13 comme l'environnement d'entraînement (le modèle est un fichier joblib).
FROM python:3.13-slim AS api
WORKDIR /app

# LightGBM a besoin de la bibliothèque OpenMP
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*

COPY requirements-api.txt ./
RUN pip install --no-cache-dir -r requirements-api.txt

COPY src/ ./src/
COPY settings/ ./settings/

ENV MODEL_PATH=/app/models/modele_final_combine.joblib \
    SNAPSHOTS_PATH=/app/data/processed/snapshots_v2.parquet \
    PYTHONUNBUFFERED=1

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=10s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"

CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
