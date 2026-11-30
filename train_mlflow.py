# ===== 1. Importer les bibliothèques =====
import pandas as pd  # lire le fichier CSV
import mlflow  # le module principal de MLflow
import mlflow.sklearn  # la partie de MLflow dédiée à scikit-learn

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

# ===== 2. Où et sous quel nom ranger les essais =====
mlflow.set_tracking_uri("sqlite:///mlflow.db")  # base locale mlflow.db
mlflow.set_experiment("churn-prediction")  # créée si elle n'existe pas

# ===== 3. Préparer les données, comme au TP1 =====
df = pd.read_csv("churn_data.csv")

df["abonnement"] = df["abonnement"].map({
    "Basique": 0,
    "Standard": 1,
    "Premium": 2
})

y = df["churn"]  # la réponse : 1 = part, 0 = reste


# ===== 4. Un essai = un run MLflow =====
def lancer_essai(nom, n_estimators, max_depth, colonnes):

    X_train, X_test, y_train, y_test = train_test_split(
        df[colonnes],
        y,
        test_size=0.2,
        random_state=42
    )

    with mlflow.start_run(run_name=nom):

        model = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            random_state=42
        )

        model.fit(X_train, y_train)

        pred = model.predict(X_test)

        # Paramètres : les réglages de l'essai
        mlflow.log_param("n_estimators", n_estimators)
        mlflow.log_param("max_depth", max_depth)
        mlflow.log_param("features", ",".join(colonnes))

        # Métriques : les résultats de l'essai
        acc = accuracy_score(y_test, pred)
        f1 = f1_score(y_test, pred, zero_division=0)

        mlflow.log_metric("accuracy", acc)
        mlflow.log_metric(
            "precision",
            precision_score(y_test, pred, zero_division=0)
        )
        mlflow.log_metric(
            "recall",
            recall_score(y_test, pred, zero_division=0)
        )
        mlflow.log_metric("f1", f1)

        # Artifact : le modèle, conservé dans le run (plus d'écrasement)
        mlflow.sklearn.log_model(
            model,
            name="model",
            serialization_format="cloudpickle"
        )

        print(
            nom,
            "-> accuracy :", round(acc, 3),
            "| f1 :", round(f1, 3)
        )


# ===== 5. Les 3 essais du TP1 =====
toutes = [
    "age",
    "salaire",
    "abonnement",
    "anciennete",
    "consommation"
]

sans_salaire = [
    "age",
    "abonnement",
    "anciennete",
    "consommation"
]

lancer_essai("essai-1", 100, 5, toutes)
lancer_essai("essai-2", 50, 3, toutes)
lancer_essai("essai-3", 100, 5, sans_salaire)