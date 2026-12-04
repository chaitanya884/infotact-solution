from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)


def test_health():
    res = client.get("/health")
    assert res.status_code == 200
    assert res.json()["status"] == "ok"


def test_episodes_list():
    res = client.get("/episodes")
    assert res.status_code == 200
    assert isinstance(res.json(), list)
