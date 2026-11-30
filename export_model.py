import os
import joblib # écrire un objet Python dans un fichier
import mlflow
import mlflow.sklearn
mlflow.set_tracking_uri("sqlite:///mlflow.db") # la base du TP2
# 1. Charger le champion depuis le Registry
model = mlflow.sklearn.load_model("models:/churn-model@champion")
# 2. L'écrire dans un simple fichier : l'image Docker n'aura besoin ni de
# MLflow ni de mlflow.db, seulement de ce fichier
os.makedirs("model", exist_ok=True)
joblib.dump(model, "model/churn_model.joblib")
print("Champion exporté dans model/churn_model.joblib")