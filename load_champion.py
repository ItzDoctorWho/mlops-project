import mlflow
import mlflow.sklearn
import pandas as pd

mlflow.set_tracking_uri("sqlite:///mlflow.db")

# 1. Charger le champion par son alias : ni version ni run à connaître
model = mlflow.sklearn.load_model("models:/churn-model@champion")

print("Variables attendues :", list(model.feature_names_in_))

# 2. Un nouveau client (abonnement déjà codé : 1 = Standard)
client = pd.DataFrame([
    {
        "age": 35,
        "salaire": 2500,
        "abonnement": 1,
        "anciennete": 1,
        "consommation": 10
    }
])

# Colonnes du modèle, dans le bon ordre
client = client[list(model.feature_names_in_)]

# 3. Prédire : 1 = le client part, 0 = il reste
prediction = model.predict(client)[0]

print(
    "Le client va-t-il partir ? ->",
    "OUI" if prediction == 1 else "NON"
)