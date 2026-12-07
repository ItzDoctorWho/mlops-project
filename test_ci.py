from fastapi.testclient import TestClient # faux client HTTP, sans serveur ni port
from app import app
client = TestClient(app)
# Un client type, réutilisé par plusieurs tests
CLIENT = {"age": 35, "salaire": 2500, "abonnement": "Standard",
"anciennete": 1, "consommation": 10}
# Chaque fonction test_... est lancée par pytest.
# assert : si la condition est fausse, le test échoue et le pipeline devient rouge.
def test_health():
    reponse = client.get("/health")
    assert reponse.status_code == 200
    assert reponse.json() == {"status": "ok"}
def test_client_a_risque_part():
    reponse = client.post("/predict", json=CLIENT)
    assert reponse.status_code == 200
    assert reponse.json()["churn"] == 1
def test_client_fidele_reste():
    fidele = dict(CLIENT, abonnement="Premium", anciennete=10, consommation=80)
    reponse = client.post("/predict", json=fidele)
    assert reponse.json()["churn"] == 0
def test_donnee_invalide_refusee():
    reponse = client.post("/predict", json=dict(CLIENT, age="abc"))
    assert reponse.status_code == 422 # 422 : données invalides