# ===== 1. Importer les bibliothèques =====
import os
import joblib # écrire le modèle dans un fichier
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
# ===== 2. Préparer les données, comme au TP1 =====
df = pd.read_csv("churn_data.csv")
df["abonnement"] = df["abonnement"].map({"Basique": 0, "Standard": 1, "Premium": 2})
colonnes = ["age", "abonnement", "anciennete", "consommation"] # champion : essai 3
X, y = df[colonnes], df["churn"]
# ===== 3. Entraîner avec les réglages du champion =====
# random_state=42 : même modèle à chaque exécution (indispensable en CI)
model = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42)
model.fit(X, y)
# ===== 4. Écrire le modèle là où app.py l'attend =====
# Pas de mlflow.db sur le serveur de GitHub : on entraîne directement
os.makedirs("model", exist_ok=True)
joblib.dump(model, "model/churn_model.joblib")
print("Modèle entraîné et écrit dans model/churn_model.joblib")