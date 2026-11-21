# Commandes du projet : `make <cible>` (sous Windows : Git Bash ou `python -m ...` équivalent)
.PHONY: install test test-cov train pipeline predire api docker repro mlflow-ui clean

install:            ## installe les dépendances
	pip install -r requirements.txt -r requirements-api.txt -r requirements-dev.txt

test:               ## tests unitaires
	pytest tests -v

test-cov:           ## tests + couverture du code de src/
	pytest tests -v --cov=src --cov-report=term-missing

train:              ## pipeline complet : comparaison, optimisation, champion (suivi MLflow)
	python scripts/train.py

pipeline:           ## pipeline v2 complet (scripts 01 a 08)
	python scripts/01_donnees.py && python scripts/02_features.py && python scripts/03_selection.py && python scripts/03b_choix_variables.py && python scripts/04_modeles.py && python scripts/05_optuna.py && python scripts/07_combinaison.py && python scripts/08_final_combine.py

repro:              ## idem avec DVC (relance seulement ce qui a change) ; necessite : pip install dvc && dvc init
	dvc repro

predire:            ## classer un nouvel export : make predire EXPORT=export.parquet DATE=2026-01-31
	python scripts/09_predire.py --export $(EXPORT) --date $(DATE) --sortie reports/alertes.csv

api:                ## API de prediction : http://127.0.0.1:8000/docs
	uvicorn src.api.main:app --reload --port 8000

docker:             ## construit et lance l'API dans Docker (modele et donnees montes en volumes)
	docker compose up --build

mlflow-ui:          ## interface de suivi des expériences : http://127.0.0.1:5000
	mlflow ui --backend-store-uri sqlite:///mlflow.db --default-artifact-root ./mlruns

clean:
	find . -type d -name "__pycache__" -not -path "./aoks_env/*" -exec rm -rf {} +
	rm -rf .pytest_cache htmlcov
