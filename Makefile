# Commandes du projet : `make <cible>` (sous Windows : Git Bash ou `python -m ...` équivalent)
.PHONY: install test test-cov train mlflow-ui clean

install:            ## installe les dépendances
	pip install -r requirements.txt -r requirements-dev.txt

test:               ## tests unitaires
	pytest tests -v

test-cov:           ## tests + couverture du code de src/
	pytest tests -v --cov=src --cov-report=term-missing

train:              ## pipeline complet : comparaison, optimisation, champion (suivi MLflow)
	python scripts/train.py

mlflow-ui:          ## interface de suivi des expériences : http://127.0.0.1:5000
	mlflow ui --backend-store-uri sqlite:///mlflow.db --default-artifact-root ./mlruns

clean:
	find . -type d -name "__pycache__" -not -path "./aoks_env/*" -exec rm -rf {} +
	rm -rf .pytest_cache htmlcov
