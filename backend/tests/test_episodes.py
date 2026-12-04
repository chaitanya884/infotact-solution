import numpy as np
from fastapi.testclient import TestClient
from app.main import app
from app.routes import episodes

client = TestClient(app)


def test_get_episodes_with_sample_npz(tmp_path, monkeypatch):
    sample_file = tmp_path / "ep_test.npz"
    latents = np.zeros((10, 4, 8, 8), dtype=np.float32)
    actions = np.array([0, 1, 2, 0, 1, 2, 0, 1, 2], dtype=np.int64)
    np.savez(sample_file, latents=latents, actions=actions)

    monkeypatch.setattr(episodes, "DATA_DIR", str(tmp_path))

    res = client.get("/episodes")
    assert res.status_code == 200
    data = res.json()
    assert len(data) == 1
    assert data[0]["episode_id"] == "ep_test"
    assert data[0]["latent_shape"] == [10, 4, 8, 8]
    assert data[0]["actions_shape"] == [9]
    assert data[0]["num_frames"] == 10
