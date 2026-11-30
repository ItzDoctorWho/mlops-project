
# ===== 1. Importer les bibliothèques =====
from typing import Literal  # limiter les valeurs possibles d'un champ
import joblib  # recharger le modèle exporté
import pandas as pd  # le tableau attendu par le modèle

from fastapi import FastAPI  # le cadre de travail de l'API
from pydantic import BaseModel  # décrire et valider les données reçues


# ===== 2. Créer l'API et charger le modèle UNE SEULE FOIS =====
app = FastAPI(title="API Churn")  # le titre s'affiche dans la page /docs

model = joblib.load("model/churn_model.joblib")

CODES = {
    "Basique": 0,
    "Standard": 1,
    "Premium": 2
}  # même codage qu'au TP1


# ===== 3. Décrire un client : FastAPI refuse les données invalides =====
class Client(BaseModel):
    age: int
    salaire: float
    abonnement: Literal["Basique", "Standard", "Premium"]
    anciennete: float
    consommation: float


# ===== 4. Route /health : l'API est-elle en vie ? =====
@app.get("/health")
def health():
    return {"status": "ok"}


# ===== 5. Route /predict : un client en entrée, la prédiction en sortie =====
@app.post("/predict")
def predict(client: Client):
    ligne = pd.DataFrame([client.model_dump()])  # une ligne de tableau

    ligne["abonnement"] = ligne["abonnement"].map(CODES)  # texte -> 0/1/2

    ligne = ligne[list(model.feature_names_in_)]  # colonnes du modèle

    churn = int(model.predict(ligne)[0])  # 1 = part, 0 = reste

    message = (
        "Le client va partir"
        if churn == 1
        else "Le client reste"
    )

    return {
        "churn": churn,
        "message": message
    }
