"""Point d'entrée MLflow ("models from code") : MLflow enregistre ce fichier plutôt qu'un objet sérialisé."""
import mlflow

from src.models.suivi import PredicteurMLflow

mlflow.models.set_model(PredicteurMLflow())
