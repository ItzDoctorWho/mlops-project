import mlflow
from mlflow import MlflowClient  # le « client » : gère le Registry

# Configuration MLflow : la même base que train_mlflow.py
mlflow.set_tracking_uri("sqlite:///mlflow.db")

# 1. Trouver le meilleur run : tri par f1 décroissant
runs = mlflow.search_runs(
    experiment_names=["churn-prediction"],
    order_by=["metrics.f1 DESC"]
)

best = runs.iloc[0]  # première ligne = meilleur run
run_id = best["run_id"]

print(
    "Meilleur run :",
    best["tags.mlflow.runName"],
    "| f1 :",
    best["metrics.f1"]
)

# 2. L'enregistrer dans le Registry sous le nom churn-model
result = mlflow.register_model(
    f"runs:/{run_id}/model",
    "churn-model"
)

# 3. Poser l'alias « champion » sur cette version
MlflowClient().set_registered_model_alias(
    "churn-model",
    "champion",
    result.version
)

print("Alias champion -> version", result.version)