# 1. Image de base : un Linux minimal avec Python 3.11
FROM python:3.11-slim
# 2. Dossier de travail dans l'image
WORKDIR /app
# 3. D'abord les bibliothèques (couche mise en cache tant que
# requirements.txt ne change pas)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
# 4. Ensuite le code et le modèle (ils changent plus souvent)
COPY app.py .
COPY model/ model/
# 5. Port utilisé par l'API (documentation)
EXPOSE 8000
# 6. Commande de démarrage. --host 0.0.0.0 : joignable depuis l'extérieur
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]