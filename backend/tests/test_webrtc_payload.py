from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)

def test_webrtc_offer_rejects_incomplete_payload():
    res = client.post("/webrtc/offer", json={"type": "offer"})
    assert res.status_code == 422
